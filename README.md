<div align="center">

# 🌌 Latent Diffusion Models

### High-Resolution Image Synthesis with Latent Diffusion

*The research codebase behind **Stable Diffusion** — diffusion, but smarter: generate in latent space, not pixel space.*

[![arXiv](https://img.shields.io/badge/arXiv-2112.10752-b31b1b?style=for-the-badge&logo=arxiv&logoColor=white)](https://arxiv.org/abs/2112.10752)
[![CVPR 2022](https://img.shields.io/badge/CVPR-2022-1f6feb?style=for-the-badge)](https://openaccess.thecvf.com/content/CVPR2022/html/Rombach_High-Resolution_Image_Synthesis_With_Latent_Diffusion_Models_CVPR_2022_paper.html)
[![Python](https://img.shields.io/badge/Python-3.8-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-1.7-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)](https://pytorch.org/)
[![License](https://img.shields.io/badge/License-MIT-green?style=for-the-badge)](LICENSE)

<br/>

<img src="assets/results.gif" alt="Latent Diffusion demo animation" width="720" />

<br/>

<sub>✨ Text-to-image synthesis with a 1.45B Latent Diffusion Model (BERT + KL-autoencoder). See more in the <a href="#-demo-gallery">Demo Gallery</a>.</sub>

</div>

---

## 📖 Overview

This repository contains the official **Latent Diffusion Models (LDM)** implementation from the CVPR 2022 paper by *Robin Rombach, Andreas Blattmann, Dominik Lorenz, Patrick Esser, and Björn Ommer* — the work that directly paved the way for **Stable Diffusion**.

Instead of running diffusion on raw pixels (expensive), LDMs **compress images into a compact latent space** with a pretrained autoencoder and run the diffusion process there. The result: high-quality, high-resolution image synthesis at a fraction of the compute.

> **Original project:** [CompVis/latent-diffusion](https://github.com/CompVis/latent-diffusion) · **Paper:** [arXiv:2112.10752](https://arxiv.org/abs/2112.10752)  
> This repo includes the model code plus structured documentation explaining the theory, architecture, and how to run it.

---

## 🎬 Demo Gallery

<div align="center">

### Text-to-Image Synthesis
<img src="assets/txt2img-preview.png" alt="Text-to-image preview samples" width="820" />

<br/>

### Convolutional Sampling (High Resolution)
<img src="assets/txt2img-convsample.png" alt="Convolutional text-to-image sampling" width="820" />

<br/>

### Text-Conditional Samples
<table>
  <tr>
    <td align="center"><img src="assets/a-painting-of-a-fire.png" width="180" alt="A painting of a fire"/><br/><sub><i>"A painting of a fire"</i></sub></td>
    <td align="center"><img src="assets/a-photograph-of-a-fire.png" width="180" alt="A photograph of a fire"/><br/><sub><i>"A photograph of a fire"</i></sub></td>
    <td align="center"><img src="assets/a-watercolor-painting-of-a-fire.png" width="180" alt="A watercolor painting of a fire"/><br/><sub><i>"A watercolor painting of a fire"</i></sub></td>
  </tr>
  <tr>
    <td align="center"><img src="assets/the-earth-is-on-fire,-oil-on-canvas.png" width="180" alt="The earth is on fire, oil on canvas"/><br/><sub><i>"The earth is on fire, oil on canvas"</i></sub></td>
    <td align="center"><img src="assets/a-shirt-with-a-fire-printed-on-it.png" width="180" alt="A shirt with a fire printed on it"/><br/><sub><i>"A shirt with a fire printed on it"</i></sub></td>
    <td align="center"><img src="assets/a-shirt-with-the-inscription-'fire'.png" width="180" alt="A shirt with the inscription fire"/><br/><sub><i>"A shirt with the inscription 'fire'"</i></sub></td>
  </tr>
</table>

### Inpainting
<img src="assets/inpainting.png" alt="Inpainting results" width="820" />

<br/>

### More Samples
<table>
  <tr>
    <td align="center"><img src="assets/birdhouse.png" width="260" alt="Birdhouse sample"/><br/><sub>Class-conditional / scene synthesis</sub></td>
    <td align="center"><img src="assets/modelfigure.png" width="260" alt="Model figure sample"/><br/><sub>High-resolution generation</sub></td>
    <td align="center"><img src="assets/reconstruction1.png" width="260" alt="Autoencoder reconstruction"/><br/><sub>Autoencoder reconstruction</sub></td>
  </tr>
</table>

</div>

---

## ✨ Key Features

- 🧠 **Latent-space diffusion** — denoise in a compact latent (`H/8 × W/8 × 4`) instead of pixel space (~48–64× fewer values).
- 🎨 **Flexible conditioning** — text, class labels, layouts, segmentation maps, and more via cross-attention.
- 🖼️ **Multiple tasks, one framework** — unconditional generation, class-conditional, text-to-image, inpainting, super-resolution, and layout-to-image.
- ⚡ **Efficient sampling** — DDIM and PLMS samplers for fast, high-quality generation.
- 🏗️ **Two-stage design** — a perceptual autoencoder (VAE/VQ) + a denoising U-Net with transformer attention.

---

## 🧩 How It Works

LDM splits image synthesis into two stages:

1. **Perceptual compression** — a pretrained autoencoder encodes an image into a small latent `z` and decodes it back faithfully.
2. **Semantic generation** — a diffusion U-Net learns to denoise in that latent space, guided by conditions (like text) through cross-attention.

```text
┌──────────────────────────── Stage 1: Autoencoder (train once, freeze) ───────────────────────────┐
│                                                                                                  │
│   x (H×W×3) ──► Encoder E ──► z (H/8 × W/8 × 4) ──► Decoder D ──► x̂                            │
│                  perceptual + adversarial + KL / VQ regularization                               │
└──────────────────────────────────────────────────────────────────────────────────────────────────┘

┌──────────────────────────── Stage 2: Latent Diffusion (LDM) ────────────────────────────────────┐
│                                                                                                  │
│   z  ──► add noise ε at step t ──► z_t                                                           │
│   y (text / class / layout) ──► τ(y) ──► condition c                                             │
│   U-Net(z_t, t, c) ──► predicts noise ε̂          loss = || ε − ε̂ ||²                            │
└──────────────────────────────────────────────────────────────────────────────────────────────────┘

Sampling:
   c = τ(prompt)  →  z_T ~ N(0, I)  →  iterative denoise (DDIM/PLMS)  →  x̂ = D(z_0 / scale)
```

> **Mental model:** Autoencoder = *what to keep*. Diffusion = *what to generate*. Cross-attention = *what to follow*.

---

## 🚀 Quick Start

> ⚠️ This codebase pins older dependencies (**Python 3.8**, **PyTorch 1.7**, **PyTorch Lightning 1.4.2**) and is Linux-oriented. On Windows, **WSL2** is recommended. See [`docs/HOW_TO_RUN.md`](docs/HOW_TO_RUN.md) for full setup and troubleshooting.

### 1) Create the environment

```bash
conda env create -f environment.yaml
conda activate ldm
```

### 2) Download pretrained weights

```bash
bash scripts/download_models.sh
```

### 3) Generate images

**Text-to-image**
```bash
python scripts/txt2img.py \
  --prompt "a virus monster is playing guitar, oil on canvas" \
  --ddim_eta 0.0 --n_samples 4 --n_iter 4 --scale 5.0 --ddim_steps 50
```

**Inpainting**
```bash
python scripts/inpaint.py --indir data/inpainting_examples/ --outdir outputs/inpainting_results
```

**Unconditional sampling (e.g. FFHQ / LSUN / CelebA-HQ)**
```bash
CUDA_VISIBLE_DEVICES=0 python scripts/sample_diffusion.py \
  -r models/ldm/<model_spec>/model.ckpt -l outputs -n 8 --batch_size 4 -c 200 -e 1.0
```

### 4) Train

```bash
# Stage 1: autoencoder
CUDA_VISIBLE_DEVICES=0 python main.py --base configs/autoencoder/autoencoder_kl_8x8x64.yaml -t --gpus 0,

# Stage 2: latent diffusion model
CUDA_VISIBLE_DEVICES=0 python main.py --base configs/latent-diffusion/lsun_bedrooms-ldm-vq-4.yaml -t --gpus 0,
```

---

## 🗂️ Repository Structure

```text
latent-diffusion/
├── main.py                      # PyTorch Lightning training / testing entry point
├── configs/                     # Autoencoder & LDM YAML configs
├── ldm/
│   ├── models/                  # Autoencoder (KL/VQ) + DDPM/LatentDiffusion
│   ├── modules/                 # U-Net, attention, encoders, losses
│   └── data/                    # Dataset loaders
├── scripts/                     # txt2img, inpaint, sampling, model download scripts
├── docs/                        # Theory, architecture, run guide, code map
├── Paper/                       # Paper PDF + full explainer
├── assets/                      # Demo images and animation
└── models/                      # Model configs / downloaded checkpoints
```

---

## 🛠️ Step-by-Step Changes (This Repository)

1. **Added the LDM codebase** — imported the Latent Diffusion Models source (`ldm/`, `configs/`, `scripts/`) and project files.
2. **Wrote theory & architecture docs** — added `docs/THEORY.md`, `docs/ARCHITECTURE.md`, `docs/CODE_MAP.md`, and `docs/HOW_TO_RUN.md` explaining how the model works and how to run it.
3. **Added paper materials** — included the paper PDF and a full paper-style explainer in `Paper/README.md` with modern context (2022 → 2026).
4. **Modernized the README** — redesigned the root README with a modern layout, demo animation, and a demo photo gallery.
5. **Polished documentation** — refreshed all Markdown docs with consistent navigation, file-structure overviews, and step-by-step "how it works" sections.

---

## 📚 Documentation

| Document | Description |
|----------|-------------|
| [Paper/README.md](Paper/README.md) | Full paper-style explainer — theory, code flow, and modern context (2022 → 2026) |
| [docs/THEORY.md](docs/THEORY.md) | The math: DDPM, score matching, latent objective, VAE/VQ, attention, guidance |
| [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) | How the components fit together (autoencoder, U-Net, conditioning, samplers) |
| [docs/HOW_TO_RUN.md](docs/HOW_TO_RUN.md) | Full setup, inference/training commands, Windows/WSL notes, troubleshooting |
| [docs/CODE_MAP.md](docs/CODE_MAP.md) | File-by-file and function-by-function walkthrough |
| [docs/ORIGINAL_README.md](docs/ORIGINAL_README.md) | Original upstream README (model zoo, FID tables, download links) |

**Suggested reading order:** `README → THEORY → ARCHITECTURE → CODE_MAP → HOW_TO_RUN`

---

## 📝 Citation

```bibtex
@misc{rombach2021highresolution,
      title={High-Resolution Image Synthesis with Latent Diffusion Models},
      author={Robin Rombach and Andreas Blattmann and Dominik Lorenz and Patrick Esser and Björn Ommer},
      year={2021},
      eprint={2112.10752},
      archivePrefix={arXiv},
      primaryClass={cs.CV}
}
```

---

## 📄 License

Model code and weights follow the original project's license — see [LICENSE](LICENSE).  
Documentation added in this repository summarizes and explains the original work.

---

## 🙌 Credits

- **Original research, code & models:** [Robin Rombach, Andreas Blattmann, Dominik Lorenz, Patrick Esser, Björn Ommer](https://github.com/CompVis/latent-diffusion)
- **Foundations:** [OpenAI guided-diffusion](https://github.com/openai/guided-diffusion), [denoising-diffusion-pytorch](https://github.com/lucidrains/denoising-diffusion-pytorch), [taming-transformers](https://github.com/CompVis/taming-transformers), [x-transformers](https://github.com/lucidrains/x-transformers)

<div align="center">
  <br/>
  <sub>Built on the work that made Stable Diffusion possible.</sub>
</div>
