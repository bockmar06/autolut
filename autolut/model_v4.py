"""AlphaSemanticColorLUTNet (AutoLUT v4): DINOv2-Base + 24 Alpha-Aware Region Probes.

License: 100% commercially clean!
  - DINOv2-Base (`vit_base_patch14_dinov2.lvd142m`): Apache-2.0 (Meta AI)
  - All probes, geometry embeddings, heads & training data: proprietary code + CC0 1.0 photos

Key capabilities vs v2/v3:
  1. Stronger world understanding via DINOv2-Base (embed_dim=768, blocks 6-11 fine-tuned).
  2. K=24 Alpha-Aware Semantic Region Color Probes with explicit spatial geometry
     (area_frac, cx, cy) so "large sea reflecting sky" vs "small forest lake reflecting trees"
     are explicitly separated in feature space.
  3. Continuous RGBA alpha-weighting with STRICT alpha==0 zero-leakage invariance:
     - DINOv2 receives rgb * a + 0.5 * (1 - a) (neutral mid-gray outside mask)
     - 16-dim raw patch color statistics are weighted strictly by alpha
     - Probe softmax attention receives log(alpha) bias and zeroes fully transparent patches
     - Full-resolution 762-dim color stats are weighted strictly by alpha
  4. Upgraded LUT heads (latent=640, 32x17^3 + 16x33^3 basis + deeper Conv3d residual),
     initialized to EXACT Identity and using only standard ONNX/CoreML-safe ops.
"""

from __future__ import annotations

from typing import Dict, List, Tuple

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from autolut.color_math import srgb_to_oklab_torch
from autolut.lut_ops import compose_1d_3d_to_lut3d_torch, identity_lut_3d_torch
from autolut.model import COLOR_STATS_DIM, _Conv3dBlock, compute_color_stats_weighted_np

PATCH_COLOR_DIM_V4 = 16  # 15 raw color stats + alpha_mean


class AlphaSemanticColorLUTNet(nn.Module):
    """AutoLUT v4: DINOv2-Base + K=24 alpha/geometry probes + weighted 762-dim stats."""

    def __init__(
        self,
        backbone_name: str = "vit_base_patch14_dinov2.lvd142m",
        pretrained: bool = True,
        num_probes: int = 24,
        lut_1d_size: int = 256,
        lut_3d_size: int = 33,
        n_basis_17: int = 32,
        n_basis_33: int = 16,
        latent_dim: int = 640,
        stats_dim: int = COLOR_STATS_DIM,
        freeze_blocks_until: int = 6,
        feat_dropout: float = 0.0,
        compact: bool = False,
    ) -> None:
        super().__init__()
        import timm

        self.backbone_name = backbone_name
        self.num_probes = int(num_probes)
        self.lut_1d_size = int(lut_1d_size)
        self.lut_3d_size = int(lut_3d_size)
        self.n_basis_17 = int(n_basis_17)
        self.n_basis_33 = int(n_basis_33)
        self.latent_dim = int(latent_dim)
        self.feat_dropout = float(feat_dropout)
        self.compact = bool(compact)
        self.encoder_size = 224

        probe_key_dim = 128 if self.compact else 192
        presence_hid = 128 if self.compact else 192
        probe_out = 384 if self.compact else 512
        stats_hid = 256 if self.compact else 384
        fusion_hid = 512 if self.compact else 768
        self.dec_c0, self.dec_c1, self.dec_c2 = (28, 24, 16) if self.compact else (36, 28, 20)

        self.backbone = timm.create_model(
            backbone_name,
            pretrained=pretrained,
            img_size=224,
            num_classes=0,
        )
        self.embed_dim = int(self.backbone.embed_dim)  # 768 for ViT-Base
        self.num_prefix_tokens = int(getattr(self.backbone, "num_prefix_tokens", 1))
        self._apply_backbone_freeze(freeze_blocks_until)

        self.register_buffer(
            "img_mean",
            torch.tensor([0.485, 0.456, 0.406], dtype=torch.float32).view(1, 3, 1, 1),
            persistent=True,
        )
        self.register_buffer(
            "img_std",
            torch.tensor([0.229, 0.224, 0.225], dtype=torch.float32).view(1, 3, 1, 1),
            persistent=True,
        )

        # Normalized 16x16 patch center coordinates in [-1, 1]
        coords = torch.linspace(-1.0, 1.0, 16, dtype=torch.float32)
        gy, gx = torch.meshgrid(coords, coords, indexing="ij")
        self.register_buffer("grid_x", gx.reshape(1, 256, 1), persistent=True)
        self.register_buffer("grid_y", gy.reshape(1, 256, 1), persistent=True)

        # Alpha-Aware Semantic Region Color Probes with spatial geometry
        self.probe_scale = float(probe_key_dim) ** -0.5
        self.key_proj = nn.Linear(self.embed_dim, probe_key_dim)
        self.region_queries = nn.Parameter(torch.randn(self.num_probes, probe_key_dim) * 0.02)
        self.presence_head = nn.Sequential(
            nn.Linear(self.embed_dim * 2, presence_hid),
            nn.SiLU(inplace=True),
            nn.Linear(presence_hid, self.num_probes),
        )
        self.patch_ctx_proj = nn.Sequential(
            nn.Linear(self.embed_dim + PATCH_COLOR_DIM_V4, 64),
            nn.LayerNorm(64),
            nn.SiLU(inplace=True),
        )
        # Per-probe: [reg_colors(16), reg_ctx(64), reg_area(1), reg_cx(1), reg_cy(1), presence(1)] = 84
        self.probe_mlp = nn.Sequential(
            nn.Linear(self.num_probes * (PATCH_COLOR_DIM_V4 + 64 + 4), probe_out),
            nn.LayerNorm(probe_out),
            nn.SiLU(inplace=True),
        )

        # Branch B: Alpha-weighted full-resolution color distribution encoder
        self.stats_mlp = nn.Sequential(
            nn.Linear(stats_dim, stats_hid),
            nn.LayerNorm(stats_hid),
            nn.SiLU(inplace=True),
            nn.Linear(stats_hid, stats_hid),
            nn.LayerNorm(stats_hid),
            nn.SiLU(inplace=True),
        )

        # Fusion MLP: cls_tok + probe_emb + stats_emb -> fusion_hid -> latent_dim
        self.fusion = nn.Sequential(
            nn.Linear(self.embed_dim + probe_out + stats_hid, fusion_hid),
            nn.LayerNorm(fusion_hid),
            nn.SiLU(inplace=True),
            nn.Linear(fusion_hid, latent_dim),
            nn.LayerNorm(latent_dim),
            nn.SiLU(inplace=True),
        )

        # Head 1: Strictly monotonic 1D LUT (3 x 256), EXACT Identity init
        n_steps = self.lut_1d_size - 1
        self.head_1d = nn.Sequential(
            nn.Linear(latent_dim, 256),
            nn.SiLU(inplace=True),
            nn.Linear(256, 3 * n_steps),
        )
        nn.init.zeros_(self.head_1d[-1].weight)
        nn.init.zeros_(self.head_1d[-1].bias)

        # Head 2a: Upgraded Basis 3D LUTs (32 at 17^3 + 16 at 33^3, zero-init predictor)
        self.basis_17 = nn.Parameter(torch.randn(self.n_basis_17, 3, 17, 17, 17) * 0.02)
        self.basis_33 = nn.Parameter(
            torch.randn(self.n_basis_33, 3, self.lut_3d_size, self.lut_3d_size, self.lut_3d_size) * 0.01
        )
        self.basis_weights = nn.Linear(latent_dim, self.n_basis_17 + self.n_basis_33)
        nn.init.zeros_(self.basis_weights.weight)
        nn.init.zeros_(self.basis_weights.bias)

        # Head 2b: 3D Conv upsampling residual decoder (zero-init output -> Identity)
        self.dec_fc = nn.Sequential(
            nn.Linear(latent_dim, self.dec_c0 * 4 * 4 * 4),
            nn.SiLU(inplace=True),
        )
        self.dec_9 = _Conv3dBlock(self.dec_c0, self.dec_c1)
        self.dec_17 = _Conv3dBlock(self.dec_c1, self.dec_c2)
        self.dec_out = nn.Conv3d(self.dec_c2, 3, kernel_size=3, padding=1)
        nn.init.zeros_(self.dec_out.weight)
        nn.init.zeros_(self.dec_out.bias)

        self.register_buffer("id_lut_3d", identity_lut_3d_torch(self.lut_3d_size), persistent=True)

    def _apply_backbone_freeze(self, freeze_blocks_until: int) -> None:
        for p in self.backbone.parameters():
            p.requires_grad_(False)
        if hasattr(self.backbone, "blocks"):
            for i, blk in enumerate(self.backbone.blocks):
                if i >= freeze_blocks_until:
                    for p in blk.parameters():
                        p.requires_grad_(True)
        if hasattr(self.backbone, "norm"):
            for p in self.backbone.norm.parameters():
                p.requires_grad_(True)

    def get_param_groups(self, lr_head: float, lr_backbone: float, weight_decay: float = 1e-4) -> List[Dict]:
        backbone_ids = {id(p) for p in self.backbone.parameters()}
        bb_params = [p for p in self.backbone.parameters() if p.requires_grad]
        head_params = [p for p in self.parameters() if p.requires_grad and id(p) not in backbone_ids]
        return [
            {"params": head_params, "lr": lr_head, "weight_decay": weight_decay},
            {"params": bb_params, "lr": lr_backbone, "weight_decay": weight_decay},
        ]

    @staticmethod
    def _extract_patch_color_grid_alpha(
        raw_rgb: torch.Tensor, raw_a: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Compute alpha-weighted 16-dim color stats per 14x14 patch + mean patch alpha.

        Returns:
            patch_colors: (B, 256, 16) float32 (zero on transparent patches)
            patch_a_mean: (B, 256, 1) float32 in [0, 1]
        """
        B = raw_rgb.shape[0]
        # Zero RGB strictly where alpha == 0 BEFORE srgb->oklab!
        safe_rgb = raw_rgb.float().clamp(0.0, 1.0) * raw_a.float().clamp(0.0, 1.0)
        xp = safe_rgb.view(B, 3, 16, 14, 16, 14).permute(0, 2, 4, 3, 5, 1).reshape(B, 256, 196, 3)
        wp = raw_a.float().clamp(0.0, 1.0).view(B, 1, 16, 14, 16, 14).permute(0, 2, 4, 3, 5, 1).reshape(B, 256, 196, 1)
        wp_s = wp.squeeze(-1)  # (B, 256, 196)
        w_sum = wp_s.sum(dim=2, keepdim=True).clamp(min=1e-4)  # (B, 256, 1)
        a_mean = wp_s.mean(dim=2, keepdim=True)  # (B, 256, 1)
        patch_valid = (a_mean > 1e-3).float()

        # Recover true un-premultiplied RGB safely only for active pixels
        safe_wp = torch.where(wp > 1e-4, wp, torch.ones_like(wp))
        true_xp = torch.where(wp > 1e-4, xp / safe_wp, torch.zeros_like(xp))
        true_lp = srgb_to_oklab_torch(true_xp.permute(0, 3, 1, 2).contiguous()).permute(0, 2, 3, 1)

        mean_rgb = (true_xp * wp).sum(dim=2) / w_sum  # (B, 256, 3)
        var_rgb = (((true_xp - mean_rgb.unsqueeze(2)) ** 2) * wp).sum(dim=2) / w_sum
        std_rgb = torch.sqrt(var_rgb.clamp(min=0.0) + 1e-6)
        mean_lab = (true_lp * wp).sum(dim=2) / w_sum

        chroma = torch.sqrt(true_lp[..., 1] ** 2 + true_lp[..., 2] ** 2 + 1e-8)  # (B, 256, 196)
        chroma_mean = (chroma * wp_s).sum(dim=2, keepdim=True) / w_sum
        luma = 0.2126 * true_xp[..., 0] + 0.7152 * true_xp[..., 1] + 0.0722 * true_xp[..., 2]
        opp_rg = ((true_xp[..., 0] - true_xp[..., 1]) * wp_s).sum(dim=2, keepdim=True) / w_sum
        opp_by = ((true_xp[..., 2] - 0.5 * (true_xp[..., 0] + true_xp[..., 1])) * wp_s).sum(dim=2, keepdim=True) / w_sum

        act_hi = (wp_s > 0.05).float()
        has_hi = (act_hi.sum(dim=2, keepdim=True) > 0.5).float()
        act = torch.where(has_hi > 0.5, act_hi, (wp_s > 1e-4).float())
        has_act = (act.sum(dim=2, keepdim=True) > 0.5).float()
        chroma_max = (chroma * act).amax(dim=2, keepdim=True) * has_act
        luma_min = torch.where(act > 0.5, luma, torch.ones_like(luma)).amin(dim=2, keepdim=True) * has_act
        luma_max = (luma * act).amax(dim=2, keepdim=True) * has_act

        col15 = torch.cat(
            [mean_rgb, std_rgb, mean_lab, chroma_mean, chroma_max, luma_min, luma_max, opp_rg, opp_by],
            dim=-1,
        ) * patch_valid
        feats16 = torch.cat([col15, a_mean * patch_valid], dim=-1)  # (B, 256, 16)
        return feats16, a_mean * patch_valid

    def forward(
        self, rgba_224: torch.Tensor, stats_762: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        B = rgba_224.shape[0]
        if rgba_224.shape[1] == 3:
            raw_rgb = rgba_224.float().clamp(0.0, 1.0)
            raw_a = torch.ones((B, 1, rgba_224.shape[2], rgba_224.shape[3]), device=rgba_224.device, dtype=torch.float32)
        else:
            raw_rgb = rgba_224[:, :3].float().clamp(0.0, 1.0)
            raw_a = rgba_224[:, 3:4].float().clamp(0.0, 1.0)

        # 1. Alpha-weighted unnormalized raw patch color grid aligned with DINOv2's 16x16 grid
        raw_patch_colors, patch_a_mean = self._extract_patch_color_grid_alpha(raw_rgb, raw_a)
        patch_active = (patch_a_mean > 1e-3).float()  # (B, 256, 1)

        # 2. Alpha-safe DINOv2 composite (neutral gray outside alpha -> ZERO alpha==0 leakage!)
        vis_rgb = raw_rgb * raw_a + 0.5 * (1.0 - raw_a)
        norm_x = (vis_rgb - self.img_mean) / self.img_std
        feats = self.backbone.forward_features(norm_x.to(rgba_224.dtype))
        cls_tok = feats[:, 0, :].float()  # (B, 768)
        patch_toks = feats[:, self.num_prefix_tokens :, :].float()  # (B, 256, 768)

        # 3. K=24 Alpha-Aware Semantic Region Color Probes + Spatial Geometry
        keys = self.key_proj(patch_toks.to(rgba_224.dtype)).float()  # (B, 256, 192)
        logits = torch.einsum("kd,bnd->bkn", self.region_queries.float(), keys) * self.probe_scale  # (B, 24, 256)

        # Continuous log-alpha attention bias + hard zero-out on fully transparent patches
        pa_flat = patch_a_mean.squeeze(-1).unsqueeze(1)  # (B, 1, 256)
        pm_flat = patch_active.squeeze(-1).unsqueeze(1)  # (B, 1, 256)
        log_a = torch.log(pa_flat.clamp(min=1e-4))
        masked_logits = logits + log_a + (1.0 - pm_flat) * (-30.0)
        attn_raw = F.softmax(masked_logits, dim=-1) * pm_flat
        attn = attn_raw / attn_raw.sum(dim=-1, keepdim=True).clamp(min=1e-6)  # (B, 24, 256)

        reg_cx = torch.bmm(attn, self.grid_x.expand(B, -1, -1))  # (B, 24, 1)
        reg_cy = torch.bmm(attn, self.grid_y.expand(B, -1, -1))  # (B, 24, 1)
        reg_area = (torch.sigmoid(logits) * pa_flat).mean(dim=-1, keepdim=True)  # (B, 24, 1)

        w_tok = patch_a_mean / patch_a_mean.sum(dim=1, keepdim=True).clamp(min=1e-4)
        pooled_tok = (patch_toks * w_tok).sum(dim=1)  # (B, 768)
        presence_in = torch.cat([cls_tok, pooled_tok], dim=1).to(rgba_224.dtype)
        presence = torch.sigmoid(self.presence_head(presence_in).float()).unsqueeze(-1)  # (B, 24, 1)

        reg_colors = torch.bmm(attn, raw_patch_colors)  # (B, 24, 16)
        patch_ctx_in = torch.cat([patch_toks, raw_patch_colors], dim=-1).to(rgba_224.dtype)
        patch_ctx = self.patch_ctx_proj(patch_ctx_in).float()  # (B, 256, 64)
        reg_ctx = torch.bmm(attn, patch_ctx)  # (B, 24, 64)

        probe_vec = torch.cat([reg_colors, reg_ctx, reg_area, reg_cx, reg_cy, presence], dim=-1) * presence
        probe_emb = self.probe_mlp(probe_vec.reshape(B, -1).to(rgba_224.dtype)).float()  # (B, 512)
        if self.feat_dropout > 0.0:
            probe_emb = F.dropout(probe_emb, p=self.feat_dropout, training=self.training)

        # 4. Global alpha-weighted color stats branch
        stats_emb = self.stats_mlp(stats_762.to(rgba_224.dtype)).float()  # (B, 384)
        if self.feat_dropout > 0.0:
            stats_emb = F.dropout(stats_emb, p=self.feat_dropout, training=self.training)

        # 5. Fusion
        z = self.fusion(torch.cat([cls_tok, probe_emb, stats_emb], dim=1).to(rgba_224.dtype))  # (B, 640)
        if self.feat_dropout > 0.0:
            z = F.dropout(z, p=self.feat_dropout, training=self.training)

        # 6. Head 1: Strictly monotonic 1D LUT (3 x 256)
        n_steps = self.lut_1d_size - 1
        raw_logits = self.head_1d(z).view(B, 3, n_steps)
        floor = 0.005 / float(n_steps)
        steps = floor + (1.0 - 0.005) * F.softmax(raw_logits.float(), dim=-1)
        zeros = torch.zeros(B, 3, 1, device=steps.device, dtype=torch.float32)
        lut_1d = torch.cat([zeros, torch.cumsum(steps, dim=-1)], dim=-1).clamp(0.0, 1.0)

        # 7. Head 2a: Basis 3D LUT residual
        w = self.basis_weights(z).float()
        w17 = w[:, : self.n_basis_17]
        w33 = w[:, self.n_basis_17 :]
        b17 = F.interpolate(
            self.basis_17.float(),
            size=(self.lut_3d_size, self.lut_3d_size, self.lut_3d_size),
            mode="trilinear",
            align_corners=True,
        )
        res_17 = torch.einsum("bn,nckji->bckji", w17, b17)
        res_33 = torch.einsum("bn,nckji->bckji", w33, self.basis_33.float())

        # 8. Head 2b: Conv3D upsampling residual
        d = self.dec_fc(z).view(B, self.dec_c0, 4, 4, 4)
        d = F.interpolate(d, size=(9, 9, 9), mode="trilinear", align_corners=True)
        d = self.dec_9(d)
        d = F.interpolate(d, size=(17, 17, 17), mode="trilinear", align_corners=True)
        d = self.dec_17(d)
        d = F.interpolate(
            d,
            size=(self.lut_3d_size, self.lut_3d_size, self.lut_3d_size),
            mode="trilinear",
            align_corners=True,
        )
        res_conv = self.dec_out(d).float()

        lut_3d = torch.clamp(self.id_lut_3d.float() + res_17 + res_33 + res_conv, 0.0, 1.0)
        return lut_1d, lut_3d

    @torch.no_grad()
    def predict_combined_lut(
        self,
        img_rgb_f32: np.ndarray,
        out_size: int = 65,
        device: torch.device | str = "cpu",
        alpha_f32: np.ndarray | None = None,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Predict (lut_1d_np, lut_3d_np, composed_out_size_np) from RGB or RGBA image."""
        rgb = np.clip(np.asarray(img_rgb_f32, dtype=np.float32), 0.0, 1.0)
        h, w = rgb.shape[:2]
        if alpha_f32 is None:
            alp = np.ones((h, w), dtype=np.float32)
        else:
            alp = np.clip(np.asarray(alpha_f32, dtype=np.float32), 0.0, 1.0)
            if alp.ndim == 3:
                alp = alp[..., 0]
            if alp.shape[:2] != (h, w):
                alp = cv2.resize(alp, (w, h), interpolation=cv2.INTER_AREA)

        stats = compute_color_stats_weighted_np(rgb, None if alpha_f32 is None else alp)
        interp = cv2.INTER_AREA if max(h, w) > 224 else cv2.INTER_LINEAR
        if alpha_f32 is not None:
            premul = rgb * alp[..., None]
            premul_224 = cv2.resize(premul, (224, 224), interpolation=interp)
            alp_224 = np.clip(cv2.resize(alp, (224, 224), interpolation=interp), 0.0, 1.0)
            rgb_224 = np.where(alp_224[..., None] > 1e-5, premul_224 / np.maximum(alp_224[..., None], 1e-5), 0.0)
            rgb_224 = np.clip(rgb_224, 0.0, 1.0).astype(np.float32)
        else:
            rgb_224 = cv2.resize(rgb, (224, 224), interpolation=interp)
            alp_224 = np.ones((224, 224), dtype=np.float32)
        rgba_224 = np.concatenate([rgb_224, alp_224[..., None]], axis=-1)

        t_rgba = torch.from_numpy(rgba_224).permute(2, 0, 1).unsqueeze(0).float().to(device)
        t_stats = torch.from_numpy(stats).unsqueeze(0).float().to(device)
        lut_1d, lut_3d = self.forward(t_rgba, t_stats)
        comp = compose_1d_3d_to_lut3d_torch(lut_1d, lut_3d, out_size=out_size)

        return (
            lut_1d[0].float().cpu().numpy(),
            lut_3d[0].float().cpu().permute(1, 2, 3, 0).contiguous().numpy(),
            comp[0].float().cpu().permute(1, 2, 3, 0).contiguous().numpy(),
        )


def load_v2_weights_into_v4_compact(
    model_v4: AlphaSemanticColorLUTNet, v2_sd: Dict[str, torch.Tensor]
) -> None:
    """Exact function-preserving Net2Wider transfer from v2/v3 SemanticColorLUTNet to compact v4.

    For opaque RGB inputs (alpha == 1), the resulting v4 model produces bit-close identical
    (max_diff < 1e-5) LUT predictions at step 0 while adding exact alpha==0 zero-leakage invariance.
    """
    if not model_v4.compact:
        raise ValueError("load_v2_weights_into_v4_compact requires model_v4.compact=True")

    target_sd = {k: v.clone() for k, v in model_v4.state_dict().items()}
    skip_keys = {"grid_x", "grid_y", "patch_ctx_proj.0.weight", "probe_mlp.0.weight"}
    expected_v2 = set(target_sd.keys()) - {"grid_x", "grid_y"}
    missing = expected_v2 - set(v2_sd.keys())
    if missing:
        raise KeyError(f"Missing keys in v2/v3 state_dict for transfer: {sorted(missing)}")

    for k, v in v2_sd.items():
        if k in skip_keys:
            continue
        if k not in target_sd:
            raise KeyError(f"Unexpected key in v2/v3 state_dict: {k}")
        if tuple(v.shape) != tuple(target_sd[k].shape):
            raise ValueError(f"Shape mismatch for {k}: v2={tuple(v.shape)} vs v4={tuple(target_sd[k].shape)}")
        target_sd[k] = v.to(dtype=target_sd[k].dtype, device=target_sd[k].device)

    # Zero-pad extra alpha_mean column in patch_ctx_proj.0.weight
    w_ctx_v2 = v2_sd["patch_ctx_proj.0.weight"]
    w_ctx_v4 = torch.zeros_like(target_sd["patch_ctx_proj.0.weight"])
    in_v2 = model_v4.embed_dim + 15
    assert w_ctx_v2.shape == (w_ctx_v4.shape[0], in_v2), f"Unexpected patch_ctx_proj.0.weight shape: {w_ctx_v2.shape}"
    w_ctx_v4[:, :in_v2] = w_ctx_v2.to(dtype=w_ctx_v4.dtype, device=w_ctx_v4.device)
    target_sd["patch_ctx_proj.0.weight"] = w_ctx_v4

    # Zero-pad alpha_mean (15), reg_area (80), reg_cx (81), reg_cy (82) per probe in probe_mlp.0.weight
    w_pr_v2 = v2_sd["probe_mlp.0.weight"]
    w_pr_v4_ref = target_sd["probe_mlp.0.weight"]
    k_probes = model_v4.num_probes
    p_out = w_pr_v4_ref.shape[0]
    assert w_pr_v2.shape == (p_out, k_probes * 80), f"Unexpected probe_mlp.0.weight shape: {w_pr_v2.shape}"
    v2_view = w_pr_v2.to(dtype=w_pr_v4_ref.dtype, device=w_pr_v4_ref.device).view(p_out, k_probes, 80)
    v4_view = torch.zeros((p_out, k_probes, 84), dtype=w_pr_v4_ref.dtype, device=w_pr_v4_ref.device)
    v4_view[:, :, 0:15] = v2_view[:, :, 0:15]   # reg_colors (15)
    v4_view[:, :, 16:80] = v2_view[:, :, 15:79] # reg_ctx (64)
    v4_view[:, :, 83:84] = v2_view[:, :, 79:80] # presence (1)
    target_sd["probe_mlp.0.weight"] = v4_view.reshape(p_out, k_probes * 84)

    model_v4.load_state_dict(target_sd, strict=True)


class DualScaleAutoLUTv4:
    """Convex 3D-LUT ensemble combining AutoLUT v4-Base (DINOv2-Base) & v4-Small (DINOv2-Small).

    Outputs ONE standard cubic LUT (e.g. 65^3 Adobe .cube) preserving exact 0.000e+00
    alpha==0 zero-leakage invariance (convex blend of two zero-leakage LUTs).
    """

    def __init__(
        self,
        model_base: AlphaSemanticColorLUTNet,
        model_small: AlphaSemanticColorLUTNet,
        w_rgb: float = 0.50,
        w_alpha: float = 0.75,
    ) -> None:
        self.model_base = model_base.eval()
        self.model_small = model_small.eval()
        self.w_rgb = float(w_rgb)
        self.w_alpha = float(w_alpha)

    @torch.no_grad()
    def predict_combined_lut(
        self,
        img_rgb_f32: np.ndarray,
        out_size: int = 65,
        device: torch.device | str = "cpu",
        alpha_f32: np.ndarray | None = None,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        has_partial_alpha = (
            alpha_f32 is not None and float(np.min(np.asarray(alpha_f32, dtype=np.float32))) < 0.999
        )
        w = self.w_alpha if has_partial_alpha else self.w_rgb
        b1, b3, bc = self.model_base.predict_combined_lut(
            img_rgb_f32, out_size=out_size, device=device, alpha_f32=alpha_f32
        )
        s1, s3, sc = self.model_small.predict_combined_lut(
            img_rgb_f32, out_size=out_size, device=device, alpha_f32=alpha_f32
        )
        out_1d = np.clip(w * b1 + (1.0 - w) * s1, 0.0, 1.0).astype(np.float32)
        out_3d = np.clip(w * b3 + (1.0 - w) * s3, 0.0, 1.0).astype(np.float32)
        out_comp = np.clip(w * bc + (1.0 - w) * sc, 0.0, 1.0).astype(np.float32)
        return out_1d, out_3d, out_comp
