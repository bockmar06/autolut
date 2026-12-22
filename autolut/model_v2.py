"""SemanticColorLUTNet (AutoLUT v2): DINOv2-Small + 16 Semantic Region Color Probes.

License: 100% commercially clean!
  - DINOv2-Small (`vit_small_patch14_dinov2.lvd142m`): Apache-2.0 (Meta AI)
  - All heads, probes, and training data: proprietary code + CC0 1.0 photography

Architecture rationale:
  - DINOv2-Small understands *what* is in each 14x14 patch (skin/face, grass/trees,
    sky/clouds, snow/white, asphalt/gray, sunflowers, etc.) while remaining strongly
    invariant to color jitter.
  - K=16 learned Semantic Region Color Probes attend over DINOv2 patch tokens and
    read the *exact unnormalized RGB/OKLab color statistics* inside each semantic region!
  - Combined with the global 762-dim full-resolution color distribution descriptor,
    this gives the model true world-understanding + exact absolute color measurement.
  - Output head predicts a strictly monotonic 1D(256) shaper + 33^3 residual 3D LUT
    (Identity + 24x17^3 basis + 12x33^3 basis + compact Conv3d residual).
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
from autolut.model import COLOR_STATS_DIM, _Conv3dBlock, compute_color_stats_np

PATCH_COLOR_DIM = 15  # mean_rgb(3)+std_rgb(3)+mean_oklab(3)+chroma_mean+chroma_max+luma_min+luma_max+rg+by


class SemanticColorLUTNet(nn.Module):
    """AutoLUT v2: DINOv2-Small semantic probes + full-res color stats -> 1D(256)+3D(33^3) LUT."""

    def __init__(
        self,
        backbone_name: str = "vit_small_patch14_dinov2.lvd142m",
        pretrained: bool = True,
        num_probes: int = 16,
        lut_1d_size: int = 256,
        lut_3d_size: int = 33,
        n_basis_17: int = 24,
        n_basis_33: int = 12,
        latent_dim: int = 512,
        stats_dim: int = COLOR_STATS_DIM,
        freeze_blocks_until: int = 8,
    ) -> None:
        super().__init__()
        import timm

        self.backbone_name = backbone_name
        self.num_probes = int(num_probes)
        self.lut_1d_size = int(lut_1d_size)
        self.lut_3d_size = int(lut_3d_size)
        self.n_basis_17 = int(n_basis_17)
        self.n_basis_33 = int(n_basis_33)
        self.encoder_size = 224

        # Apache-2.0 DINOv2-Small semantic backbone (224x224 -> 16x16=256 patch tokens, dim=384)
        self.backbone = timm.create_model(
            backbone_name,
            pretrained=pretrained,
            img_size=224,
            num_classes=0,
        )
        self.embed_dim = int(self.backbone.embed_dim)  # 384 for ViT-Small
        self.num_prefix_tokens = int(getattr(self.backbone, "num_prefix_tokens", 1))

        # Freeze early layers; fine-tune last 4 transformer blocks + norm with lower LR
        self._apply_backbone_freeze(freeze_blocks_until)

        # ImageNet normalization ONLY for DINOv2 input (raw patch colors stay unnormalized!)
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

        # K=16 Learned Semantic Region Color Probes
        probe_key_dim = 128
        self.key_proj = nn.Linear(self.embed_dim, probe_key_dim)
        self.region_queries = nn.Parameter(torch.randn(self.num_probes, probe_key_dim) * 0.02)
        self.presence_head = nn.Sequential(
            nn.Linear(self.embed_dim * 2, 128),
            nn.SiLU(inplace=True),
            nn.Linear(128, self.num_probes),
        )
        self.patch_ctx_proj = nn.Sequential(
            nn.Linear(self.embed_dim + PATCH_COLOR_DIM, 64),
            nn.LayerNorm(64),
            nn.SiLU(inplace=True),
        )
        # Per-probe vector: [reg_colors(15), reg_ctx(64), presence(1)] = 80
        self.probe_mlp = nn.Sequential(
            nn.Linear(self.num_probes * (PATCH_COLOR_DIM + 64 + 1), 384),
            nn.LayerNorm(384),
            nn.SiLU(inplace=True),
        )

        # Branch B: Full-resolution global color distribution encoder (762 -> 256)
        self.stats_mlp = nn.Sequential(
            nn.Linear(stats_dim, 256),
            nn.LayerNorm(256),
            nn.SiLU(inplace=True),
            nn.Linear(256, 256),
            nn.LayerNorm(256),
            nn.SiLU(inplace=True),
        )

        # Fusion MLP: cls_tok(384) + probe_emb(384) + stats_emb(256) = 1024 -> 512
        self.fusion = nn.Sequential(
            nn.Linear(self.embed_dim + 384 + 256, latent_dim),
            nn.LayerNorm(latent_dim),
            nn.SiLU(inplace=True),
            nn.Linear(latent_dim, latent_dim),
            nn.LayerNorm(latent_dim),
            nn.SiLU(inplace=True),
        )

        # Head 1: Strictly monotonic 1D LUT (3 x 256) initialized to EXACT Identity
        n_steps = self.lut_1d_size - 1
        self.head_1d = nn.Sequential(
            nn.Linear(latent_dim, 256),
            nn.SiLU(inplace=True),
            nn.Linear(256, 3 * n_steps),
        )
        nn.init.zeros_(self.head_1d[-1].weight)
        nn.init.zeros_(self.head_1d[-1].bias)

        # Head 2a: Upgraded Basis 3D LUTs (24 at 17^3 + 12 at 33^3, zero-init predictor -> Identity)
        self.basis_17 = nn.Parameter(torch.randn(self.n_basis_17, 3, 17, 17, 17) * 0.02)
        self.basis_33 = nn.Parameter(
            torch.randn(self.n_basis_33, 3, self.lut_3d_size, self.lut_3d_size, self.lut_3d_size) * 0.01
        )
        self.basis_weights = nn.Linear(latent_dim, self.n_basis_17 + self.n_basis_33)
        nn.init.zeros_(self.basis_weights.weight)
        nn.init.zeros_(self.basis_weights.bias)

        # Head 2b: Compact 3D Conv Upsampling Residual Decoder (zero-init output -> Identity)
        self.dec_fc = nn.Sequential(
            nn.Linear(latent_dim, 28 * 4 * 4 * 4),
            nn.SiLU(inplace=True),
        )
        self.dec_9 = _Conv3dBlock(28, 24)
        self.dec_17 = _Conv3dBlock(24, 16)
        self.dec_out = nn.Conv3d(16, 3, kernel_size=3, padding=1)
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
    def _extract_patch_color_grid(img_224: torch.Tensor) -> torch.Tensor:
        """Compute exact 15 unnormalized color features per 14x14 patch on the 16x16 grid.

        Returns (B, 256, 15) float32 tensor aligned 1:1 with DINOv2 patch tokens.
        """
        x = img_224.float().clamp(0.0, 1.0)
        B = x.shape[0]
        lab = srgb_to_oklab_torch(x)  # (B, 3, 224, 224)

        # Reshape (B, 3, 16, 14, 16, 14) -> (B, 256, 196, 3)
        xp = x.view(B, 3, 16, 14, 16, 14).permute(0, 2, 4, 3, 5, 1).reshape(B, 256, 196, 3)
        lp = lab.view(B, 3, 16, 14, 16, 14).permute(0, 2, 4, 3, 5, 1).reshape(B, 256, 196, 3)

        mean_rgb = xp.mean(dim=2)  # (B, 256, 3)
        std_rgb = torch.sqrt(xp.var(dim=2, unbiased=False) + 1e-6)  # (B, 256, 3)
        mean_lab = lp.mean(dim=2)  # (B, 256, 3)
        chroma = torch.sqrt(lp[..., 1] ** 2 + lp[..., 2] ** 2 + 1e-8)  # (B, 256, 196)
        chroma_mean = chroma.mean(dim=2, keepdim=True)
        chroma_max = chroma.amax(dim=2, keepdim=True)
        luma = 0.2126 * xp[..., 0] + 0.7152 * xp[..., 1] + 0.0722 * xp[..., 2]
        luma_min = luma.amin(dim=2, keepdim=True)
        luma_max = luma.amax(dim=2, keepdim=True)
        opp_rg = (xp[..., 0] - xp[..., 1]).mean(dim=2, keepdim=True)
        opp_by = (xp[..., 2] - 0.5 * (xp[..., 0] + xp[..., 1])).mean(dim=2, keepdim=True)

        return torch.cat(
            [mean_rgb, std_rgb, mean_lab, chroma_mean, chroma_max, luma_min, luma_max, opp_rg, opp_by],
            dim=-1,
        )  # (B, 256, 15)

    def forward(
        self, img_224: torch.Tensor, stats_762: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        B = img_224.shape[0]
        raw_x = img_224.float().clamp(0.0, 1.0)

        # 1. Exact unnormalized raw patch color grid aligned 1:1 with DINOv2's 16x16 grid
        raw_patch_colors = self._extract_patch_color_grid(raw_x).to(img_224.dtype)  # (B, 256, 15)

        # 2. DINOv2 semantic tokens (ImageNet-normalized input)
        norm_x = (raw_x - self.img_mean) / self.img_std
        feats = self.backbone.forward_features(norm_x.to(img_224.dtype))
        cls_tok = feats[:, 0, :]  # (B, 384)
        patch_toks = feats[:, self.num_prefix_tokens :, :]  # (B, 256, 384)

        # 3. K=16 Semantic Region Color Probes
        keys = self.key_proj(patch_toks)  # (B, 256, 128)
        scale = float(keys.shape[-1]) ** -0.5
        logits = torch.einsum("kd,bnd->bkn", self.region_queries, keys) * scale  # (B, 16, 256)
        attn = F.softmax(logits.float(), dim=-1).to(patch_toks.dtype)  # (B, 16, 256)

        presence_in = torch.cat([cls_tok, patch_toks.mean(dim=1)], dim=1)
        presence = torch.sigmoid(self.presence_head(presence_in)).unsqueeze(-1)  # (B, 16, 1)

        reg_colors = torch.bmm(attn, raw_patch_colors)  # (B, 16, 15)
        patch_ctx = self.patch_ctx_proj(torch.cat([patch_toks, raw_patch_colors], dim=-1))  # (B, 256, 64)
        reg_ctx = torch.bmm(attn, patch_ctx)  # (B, 16, 64)

        probe_vec = torch.cat([reg_colors, reg_ctx, presence], dim=-1) * presence  # (B, 16, 80)
        probe_emb = self.probe_mlp(probe_vec.reshape(B, -1))  # (B, 384)

        # 4. Global full-resolution color distribution branch
        stats_emb = self.stats_mlp(stats_762.to(img_224.dtype))  # (B, 256)

        # 5. Fusion
        z = self.fusion(torch.cat([cls_tok, probe_emb, stats_emb], dim=1))  # (B, 512)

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
        d = self.dec_fc(z).view(B, 28, 4, 4, 4)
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
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Predict (lut_1d_np, lut_3d_np, composed_out_size_np) from any RGB image."""
        stats = compute_color_stats_np(img_rgb_f32)
        h, w = img_rgb_f32.shape[:2]
        interp = cv2.INTER_AREA if max(h, w) > 224 else cv2.INTER_LINEAR
        img_224 = cv2.resize(np.clip(img_rgb_f32, 0.0, 1.0), (224, 224), interpolation=interp)

        t_img = torch.from_numpy(img_224).permute(2, 0, 1).unsqueeze(0).float().to(device)
        t_stats = torch.from_numpy(stats).unsqueeze(0).float().to(device)
        lut_1d, lut_3d = self.forward(t_img, t_stats)
        comp = compose_1d_3d_to_lut3d_torch(lut_1d, lut_3d, out_size=out_size)

        return (
            lut_1d[0].float().cpu().numpy(),
            lut_3d[0].float().cpu().permute(1, 2, 3, 0).contiguous().numpy(),
            comp[0].float().cpu().permute(1, 2, 3, 0).contiguous().numpy(),
        )
