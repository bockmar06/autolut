# AutoLUT v4 — Kurzanleitung für Apple Silicon Mac (M1 / M2 / M3 / M4)

Dieses Paket führt **AutoLUT v4** lokal und ARM-beschleunigt auf dem Mac aus (ONNX Runtime mit **CoreML / Apple Neural Engine + GPU** und automatischem CPU-Fallback). Es wird **kein PyTorch** für die Inferenz benötigt.

---

## 1. Modelle laden & Schnellstart

```bash
git clone https://github.com/bockmar06/autolut.git
cd autolut
chmod +x download_models.sh
./download_models.sh          # lädt FP16 ONNX (~230 MB) aus GitHub Release v4.0.0
bash run_mac.sh test_samples/
```

Für zusätzlich FP32-ONNX und die PyTorch-Checkpoints (`--all`, ~1,15 GB):

```bash
./download_models.sh --all
```

Beim ersten Start erstellt `run_mac.sh` automatisch eine lokale Python-Umgebung (`.venv_mac`), installiert die drei minimalen Pakete (`requirements_mac.txt`: `onnxruntime`, `numpy`, `opencv-python-headless`) und verarbeitet alle Testbilder in `test_samples/`.

Ergebnisse landen standardmäßig in `./output/`:
- `<name>_65.cube` — hochauflösende **65³-Adobe-3D-LUT** für neutrale, ausgeglichene Color Correction
- `<name>_fixed.png` — korrigiertes **16-Bit-PNG** (bei RGBA-Eingaben inkl. exakt erhaltenem Alpha-Kanal)
- `*_mask.*`-Dateien im Batch-Ordner werden automatisch übersprungen.

---

## 2. Modi (`--mode`)

| Modus | Modelle | Größe (FP16) | Einsatz |
| :--- | :--- | ---: | :--- |
| `--mode ensemble` *(Standard)* | `v4_base` + `v4_small` (3D-LUT-Blend `w_rgb=0.50`, `w_alpha=0.75`) | ~231 MB | **Beste Gesamtqualität** über Porträts, Hauttöne, Gegenlicht, Nacht, extreme Farbstiche, Alpha & Dual-Pass |
| `--mode fast` | `v4_small` (`DINOv2-Small`) | **51,1 MB** | **Turbo / minimaler Energieverbrauch** auf der Apple Neural Engine (ANE) |
| `--mode base` | `v4_base` (`DINOv2-Base`) | 179,4 MB | Einzelmodell mit Stärken bei starkem Gegenlicht, Bokeh, Nachtszenen und Dual-Pass |

Beispiele:

```bash
# Einzelbild (Standard: ensemble, 65^3 .cube + 16-Bit PNG)
bash run_mac.sh pfad/zum/foto.jpg

# Batch-Ordner im Turbo-Modus (51 MB ANE-Modell), nur .cube exportieren
bash run_mac.sh pfad/zum/ordner/ --mode fast --cube-only --out-dir ./meine_luts

# 33^3 statt 65^3 (kleinere .cube-Datei) oder FP32 erzwingen
bash run_mac.sh foto.png --lut-size 33 --fp32

# Nur CPU (falls gewünscht, um CoreML zu vergleichen)
bash run_mac.sh foto.png --cpu-only
```

---

## 3. Teiltransparenz (RGBA) als Wichtigkeits-Regler & Dual-Pass

Der Alpha-Kanal dient in AutoLUT v4 nicht nur für Freisteller, sondern als **stufenloser Wichtigkeits-Regler (`0.0` bis `1.0`)** für die Color Correction:
- **`alpha = 1.0`:** volle Priorität für Weißabgleich, Belichtung und Hauttöne.
- **`0.0 < alpha < 1.0` (halbtransparent):** geringere Gewichtung — der Vordergrund führt die Korrektur, der Hintergrund bleibt aber leicht im Blick, sodass das Gesamtbild **stimmig zusammenhält** und nicht auseinanderdriftet.
- **`alpha = 0.0`:** strikt **0,0 Einfluss** auf die LUT (egal wie stark eingefärbt).

**Empfohlene Workflows:**
- **Single-Pass mit Motiv-Fokus (`FG = 1.0`, `BG = 0.25–0.50`):** Hintergrund halbtransparent machen, damit eine einzelne globale LUT primär auf das Hauptmotiv abgestimmt wird.
- **Mixed-Lighting Dual-Pass (`FG 1.0 / BG 0.20` + `BG 1.0 / FG 0.45–0.60`):** unterschiedliche Lichtquellen und Farbstiche getrennt korrigieren, aber über die halbtransparente Kopplung harmonisch im selben Bild halten.
- **Freisteller & Störbereiche (`alpha = 0.0`):** transparente Hintergründe, LED-Wände, Bildschirme oder schwarze Ränder komplett aus der Berechnung ausblenden.

### A) Einzelbild mit Alpha-Kanal (RGBA)
PNG/TIFF/WebP mit Alpha-Kanal wird automatisch erkannt:
- **`alpha == 0`:** strikt **0,0 Einfluss** auf die LUT (egal wie extrem die Umgebung eingefärbt ist).
- **`0 < alpha < 1`:** gewichtete Orientierung am halbtransparenten Kontext.
- Der originale Alpha-Kanal bleibt im erzeugten `*_fixed.png` (16-Bit RGBA) erhalten.

```bash
bash run_mac.sh test_samples/03_partial_rgba.png --out-dir ./output_rgba
```

### B) Dual-Pass mit einer Vordergrund-Maske (`--dual-pass --mask`)
Berechnet **zwei harmonisierte 3D-LUTs** mit derselben Graustufen-Maske und kombiniert beide Ergebnisse:
- **Pass 1 (Vordergrund-Fokus):** `FG 100 % / BG 20 %` → `<name>_fg_65.cube`
- **Pass 2 (Hintergrund mit FG-Orientierung):** `BG 100 % / FG 60 %` → `<name>_bg_65.cube`
- Rekombinierte Vorschau → `<name>_dualpass.png` (16-Bit)

```bash
bash run_mac.sh test_samples/04_dualpass_portrait.png \
  --dual-pass --mask test_samples/04_dualpass_portrait_mask.png \
  --out-dir ./output_dualpass
```

Optionale Feinsteuerung: `--bg-weight 0.20` (Hintergrund-Kontext in Pass 1) und `--fg-weight 0.60` (Vordergrund-Kopplung in Pass 2).

---

## 4. `.cube`-LUTs direkt verwenden

AutoLUT v4 liefert **neutrale, ausgeglichene Color Correction** — einschließlich flacher **Log-Kurven** wie **S-Log3**, **C-Log**, **V-Log**, **D-Log** oder **Apple Log** (über die kombinierte `1D`-Tonkurve + `65³`-`3D`-LUT). Kreative Filmlooks sind ein separater optionaler Schritt danach.

- **DaVinci Resolve:** Project Settings → Color Management → Open LUT Folder → `*.cube` hineinkopieren → auf Node ziehen.
- **Final Cut Pro:** Effekt *„Benutzerdefinierte LUT“* (Custom LUT) auf Clip ziehen → `*.cube` auswählen.
- **Adobe Lightroom / Camera Raw / Photoshop:** Color Lookup / Profil-Import als `*.cube`.
- **FFmpeg (Foto oder Video):**
  ```bash
  ffmpeg -i input.mp4 -vf "lut3d='output/01_landscape_cast_65.cube':interp=trilinear" output.mp4
  ```

---

## 5. Optional: Native CoreML-`.mlpackage`-Konvertierung

```bash
./download_models.sh --all
bash convert_coreml.sh
```

```bash
.venv_mac/bin/python run_autolut_mac.py test_samples/ \
  --coreml-small models/autolut_v4_small_fp16.mlpackage \
  --coreml-base models/autolut_v4_base_fp16.mlpackage
```

---

## 6. Komplett-Workflow für RAW-Fotos

Für den vollständigen lokalen RAW-Workflow (Aussortierung, Horizont-Ausrichtung, RAW-Basisvorbereitung, Apple-Vision-Maskierung, sensorbasierte Vor-Entrauschung und Rückführung echten Helligkeitskorns) mit AutoLUT v4 als finaler Farbkorrektur-Ebene siehe **[Nuthead AI for Pictures](https://github.com/bockmar06/nuthead-ai-for-pictures)** ([Produktseite](https://bewegtbild-bock.de/nuthead-ai-pictures/)).

---

## 7. Lizenz & kommerzielle Nutzung

- **Trainingsdaten:** Ausschließlich **CC0 1.0 Universal** (Public Domain).
- **Lizenz:** **Apache License 2.0** (`LICENSE`) mit sichtbarem Namensnennungs-Zusatz nach Abschnitt 4(d) (`NOTICE`) — private & kommerzielle Nutzung sowie Weiterentwicklung erlaubt; sichtbare Nennung direkt am Ausführungsort erforderlich: `AI Color Correction by Mario Bock`.
- **Drittanbieter-Hinweise:** `THIRD_PARTY_NOTICES.txt` (Apache-2.0 für `DINOv2` und `timm`).
- **Technisches Whitepaper:** `WHITEPAPER.md`.
