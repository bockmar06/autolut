# AutoLUT v4 — Open Machine-Learning Model for Automatic Color Correction

<p align="center">
  <strong>Neutral, balanced, natural colors from a single 1000 px preview — exported as a standard 65³ 3D LUT (<code>.cube</code>).</strong><br>
  No redrawing. No pixel-level artifacts. Full 16-bit sharpness preserved. Creative looks stay a separate step.
</p>

<p align="center">
  <a href="https://github.com/bockmar06/autolut/releases/tag/v4.0.0"><img alt="Release v4.0.0" src="https://img.shields.io/badge/Release-v4.0.0-2563eb"></a>
  <a href="WHITEPAPER.md"><img alt="Whitepaper" src="https://img.shields.io/badge/Docs-Whitepaper-0f172a"></a>
  <a href="https://github.com/bockmar06/nuthead-ai-for-pictures"><img alt="Production App" src="https://img.shields.io/badge/App-Nuthead%20AI%20for%20Pictures-0ea5e9"></a>
  <a href="LICENSE"><img alt="License" src="https://img.shields.io/badge/License-Visible%20Attribution%20v1.0-16a34a"></a>
</p>

<p align="center">
  <a href="#visual-results">Results</a> ·
  <a href="#how-it-works-plain-language">Plain-Language Guide</a> ·
  <a href="#technical-architecture">Technical Details</a> ·
  <a href="#quick-start-apple-silicon-mac">Quick Start</a> ·
  <a href="KURZANLEITUNG_MAC.md">Deutsch (Kurzanleitung)</a> ·
  <a href="WHITEPAPER.md">Whitepaper</a>
</p>

---

> **Part of a complete Color Correction ecosystem by Mario Bock:**
> - **This repository (`autolut`)** provides the standalone ML **Color Correction model** (`DINOv2 Base + Small` ensemble predicting `1D + 3D` `65³` `.cube` LUTs for neutral, balanced colors).
> - **[Nuthead AI for Pictures](https://github.com/bockmar06/nuthead-ai-for-pictures)** ([Product Page](https://bewegtbild-bock.de/nuthead-ai-pictures/)) is the complete macOS RAW desktop workflow using AutoLUT v4 as its final color correction layer — adding 2-stage culling, horizon leveling, RAW basis preparation, Apple Vision soft layer matting, sensor-aware pre-LUT denoising, and real monochrome luminance grain return.
> - **[Nuthead AI](https://github.com/bockmar06/nuthead-ai)** ([Product Page](https://bewegtbild-bock.de/nuthead-ai/)) integrates the same Photo Color Correction engine alongside video rough cuts, B-roll sync, a Final Cut Pro Color Correction Beta, and a local 61-tool MCP server.

---

## Visual Results

**AutoLUT v4 targets strictly neutral, balanced Color Correction** — fixing severe color casts, muddy shadows, and exposure imbalance while leaving creative film looks as a separate optional step afterwards.

![AutoLUT v4 Automatic Neutral Color Correction Before and After](assets/fig_autolut_hero.jpg)

---

## How It Works (Plain-Language)

Traditional automatic photo tools either apply crude global stretches or rewrite every pixel with a large image network — risking lost sharpness, invented texture, or soft faces. **AutoLUT v4 takes a fundamentally different approach:**

1. **It looks at a fast 1000 px preview.** That is all the model needs to judge white balance, color casts, exposure balance, and natural skin tones.
2. **It outputs a smooth color recipe (`65³ .cube` LUT), never new pixels.** That recipe maps every input color to a corrected output color across the full `16-bit` original image — keeping 100% of real lens sharpness, hair detail, and texture intact.
3. **It understands transparency (`RGBA`).** On cutouts or masked objects, fully transparent background pixels (`alpha = 0`) have **strictly zero influence** on the color correction, even if the hidden background carries an extreme color cast.
4. **It supports Dual-Pass Layer Grading.** Given a foreground mask, AutoLUT v4 computes two harmonized LUTs — one focused on the subject (`FG 100% / BG 20%`) and one on the background (`BG 100% / FG 45%` or `60%`) — so both layers look balanced together without harsh cut edges.

![AutoLUT v4 RGBA Transparency and Dual-Pass Layer Grading](assets/fig_autolut_alpha_dualpass.jpg)

### Why a 1000 px Preview Is Enough

Because AutoLUT v4 applies a continuous color mapping rather than regenerating pixels, every single detail of a 24 MP, 33 MP, or 61 MP RAW image remains untouched. Even better: the predicted `.cube` file is portable across DaVinci Resolve, Final Cut Pro, Lightroom, Photoshop, and FFmpeg.

![Why a 1000 px Preview Preserves 100% of Full-Res Detail](assets/fig_autolut_preview_1000px.jpg)

> **Best results on RAW photos:** When working with camera RAW files, prepare the linear basis, soft foreground/background mattes, and sensor-aware pre-LUT denoising first so color noise is never amplified by a LUT. See **[Nuthead AI for Pictures](https://github.com/bockmar06/nuthead-ai-for-pictures)** for the complete production pipeline.

---

## Technical Architecture

![AutoLUT v4 Dual-Scale 1D + 3D Color Correction Architecture](assets/fig_autolut_architecture.svg)

- **Dual-Scale Vision Backbone:** Two lightweight checkpoints trained with **CC0 1.0** public-domain data on top of Apache-2.0 `DINOv2` backbones (`autolut_v4_base` + `autolut_v4_small`).
- **Inputs:**
  - `rgba_224`: `224 × 224` 4-channel RGBA visual tensor (`alpha` carries active-layer weighting).
  - `stats_762`: `762`-dimensional alpha-masked color statistics vector (histograms, quantiles, and moments computed strictly over active pixels).
- **Output Head & LUT Composition:** Predicts a per-channel `1D` tone curve and a residual `3D` lattice, composed analytically into a standard `33³` or `65³` Adobe `.cube` LUT (`274,625` grid nodes at `65³`).
- **Default Ensemble Weights:**
  - Opaque RGB images: `50% Base + 50% Small` (`w_rgb = 0.50`)
  - Alpha / Dual-Pass images: `75% Base + 25% Small` (`w_alpha = 0.75`)
- **Measured Inference Latency (Apple Silicon CPU, ONNX Runtime, FP16):**
  - `ensemble` (Base + Small, `65³`): **~424–450 ms** per LUT
  - `fast` (Small only, `51 MB` FP16): **~215–227 ms** per LUT

For full mathematical formulation, training-data provenance, ablation notes, and failure-case analysis, read the complete **[Technical Whitepaper (`WHITEPAPER.md`)](WHITEPAPER.md)**.

### Model Weights (GitHub Release `v4.0.0`)

| File | Size | Format | Role |
| :--- | ---: | :--- | :--- |
| `autolut_v4_base_fp16.onnx` | ~179 MB | ONNX FP16 | Default Base model (best on backlit, alpha & dual-pass) |
| `autolut_v4_small_fp16.onnx` | ~51 MB | ONNX FP16 | Default Small model (fast & low-power) |
| `autolut_v4_base_fp32.onnx` | ~359 MB | ONNX FP32 | Full-precision ONNX Base |
| `autolut_v4_small_fp32.onnx` | ~102 MB | ONNX FP32 | Full-precision ONNX Small |
| `autolut_v4_base_best.pt` | ~358 MB | PyTorch | Base checkpoint (for CoreML export / research) |
| `autolut_v4_small_best.pt` | ~101 MB | PyTorch | Small checkpoint (for CoreML export / research) |

All checksums are published in `SHA256SUMS.txt` on the [v4.0.0 release page](https://github.com/bockmar06/autolut/releases/tag/v4.0.0).

---

## Quick Start (Apple Silicon Mac)

```bash
git clone https://github.com/bockmar06/autolut.git
cd autolut
chmod +x download_models.sh
./download_models.sh          # Downloads FP16 ONNX (~230 MB) & verifies SHA-256
bash run_mac.sh test_samples/
```

Download all 6 checkpoints (FP16 + FP32 + PyTorch `.pt`):

```bash
./download_models.sh --all
```

### Common Modes

```bash
# Default Dual-Scale Ensemble (65^3 .cube + 16-bit PNG)
bash run_mac.sh path/to/photo.jpg

# Fast Small-only mode, .cube only
bash run_mac.sh path/to/folder/ --mode fast --cube-only --out-dir ./luts

# Dual-Pass layer grading using a foreground mask
bash run_mac.sh test_samples/04_dualpass_portrait.png \
  --dual-pass --mask test_samples/04_dualpass_portrait_mask.png \
  --bg-weight 0.20 --fg-weight 0.45 --out-dir ./output_dualpass

# Export optional native CoreML .mlpackage models
bash convert_coreml.sh
```

See **[KURZANLEITUNG_MAC.md](KURZANLEITUNG_MAC.md)** for the full German macOS guide.

---

## License & Mandatory Visible Attribution

AutoLUT v4 is released under the **[AutoLUT Visible Attribution License v1.0 (`LICENSE`, Share-Alike)](LICENSE)**.

- **Private & commercial use allowed** — including embedding in commercial desktop apps, plugins, web tools, and production pipelines. Generated `.cube` LUTs and corrected images belong 100% to the user.
- **Derivatives allowed (Share-Alike)** — modifications and derivative models must carry the same license and preserve attribution.
- **Mandatory visible attribution at the execution point:** Any UI, plugin, web service, or CLI running AutoLUT must visibly display where the user triggers color correction:

  > `Color correction with AutoLUT by Mario Bock (https://bewegtbild-bock.de)`  
  > *(German: `Farbkorrektur mit AutoLUT von Mario Bock (https://bewegtbild-bock.de)`)*

Third-party notices (Apache-2.0 for `DINOv2` and `timm`) are documented in **[THIRD_PARTY_NOTICES.txt](THIRD_PARTY_NOTICES.txt)**.

---

## Ecosystem & Research Links

- **Complete RAW Desktop App:** [Nuthead AI for Pictures (GitHub)](https://github.com/bockmar06/nuthead-ai-for-pictures) · [Product Page (DE/EN)](https://bewegtbild-bock.de/nuthead-ai-pictures/)
- **Full Video & Photo Suite:** [Nuthead AI (GitHub)](https://github.com/bockmar06/nuthead-ai) · [Product Page (DE/EN)](https://bewegtbild-bock.de/nuthead-ai/)
- **Research & Publications:** [bewegtbild-bock.de/buch.html#autolut](https://bewegtbild-bock.de/buch.html#autolut)
- **Author & Contact:** [Mario Bock — bewegtbild-bock.de](https://bewegtbild-bock.de/)
