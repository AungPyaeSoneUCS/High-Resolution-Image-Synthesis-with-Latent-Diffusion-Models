# High-Resolution Image Synthesis with Latent Diffusion Models

A hands-on guide to the **Latent Diffusion Models (LDM)** codebase from the CVPR 2022 paper by
Robin Rombach, Andreas Blattmann, Dominik Lorenz, Patrick Esser, and Björn Ommer — the research
that led to **Stable Diffusion**.

This repository contains the official model/training code plus a documentation set that explains
**how it works**, the **theory** behind it, and **how to run it**.

> - **Original project:** <https://github.com/CompVis/latent-diffusion>
> - **Paper:** [High-Resolution Image Synthesis with Latent Diffusion Models (arXiv:2112.10752)](https://arxiv.org/abs/2112.10752)
> - All model code belongs to the original authors. See [Credits](#credits).

---

## Table of contents

- [What is a Latent Diffusion Model?](#what-is-a-latent-diffusion-model)
- [How it works](#how-it-works)
- [The three ideas that make it work](#the-three-ideas-that-make-it-work)
- [Quick start](#quick-start)
- [Repository layout](#repository-layout)
- [Documentation](#documentation)
- [Citation](#citation)
- [License](#license)
- [Credits](#credits)

---

## What is a Latent Diffusion Model?

A diffusion model learns to generate data by reversing a gradual noising process. Classic
diffusion models operate directly on **pixels** (`H × W × 3`), which is expensive: a single
256×256 image is 196,608 values, and most of that capacity is spent on imperceptible
high-frequency detail.

An **LDM** splits the problem in two:

1. A pretrained **autoencoder** compresses the image into a small **latent** representation
   (for the common `f=8` model: `H/8 × W/8 × 4`, i.e. **64× fewer values**).
2. The **diffusion model (a U-Net)** is trained to denoise in that latent space.

Because the expensive iterative part now runs on a much smaller tensor, LDMs are dramatically
cheaper to train and sample, while staying perceptually faithful. **Cross-attention** layers let the
U-Net follow arbitrary conditions — text, class labels, segmentation maps, bounding boxes — which
turns the model into a flexible, controllable image generator.

The same architecture handles **unconditional generation, class-conditional generation,
text-to-image, inpainting, super-resolution, and semantic/layout synthesis**.

---

## How it works

```
┌──────────────────────────── Stage 1: Autoencoder (train once, then freeze) ────────────────────────────┐
│                                                                                                        │
│   x (H×W×3) ──► Encoder E ──► posterior q(z|x) ──► z (H/8 × W/8 × 4) ──► Decoder D ──► x̂             │
│                                                                                                        │
│   Loss = reconstruction (L1) + perceptual (LPIPS) + adversarial (GAN) + KL / codebook regularization  │
└────────────────────────────────────────────────────────────────────────────────────────────────────────┘

┌──────────────────────────── Stage 2: Latent diffusion (the LDM) ───────────────────────────────────────┐
│                                                                                                        │
│   z ──► add noise ε at random step t ──► z_t                                                            │
│                                                                                                        │
│   condition y (text / class / layout) ──► encoder τ(y) ──► c                                            │
│                                                                                                        │
│   U-Net θ(z_t, t, c) ──► predicts the noise ε̂                                                          │
│                                                                                                        │
│   Loss = ‖ ε − ε̂ ‖²          (simplified DDPM objective / denoising score matching)                    │
└────────────────────────────────────────────────────────────────────────────────────────────────────────┘

Sampling:
   c = τ(prompt)
   z_T ~ N(0, I)
   for t = T … 1:  z_{t-1} = DDIM/PLMS step( U-Net(z_t, t, c) )
   image = D(z_0 / scale_factor)
```

In words:

1. **Compress** an image to a latent `z` with the frozen encoder.
2. **Noise** `z` to a random timestep `t`.
3. **Predict** that noise with a U-Net that is told `t` and the condition `c`.
4. **Backpropagate** the MSE between the true noise and the predicted noise.
5. At inference, start from pure noise and iteratively denoise in latent space, then decode.

---

## The three ideas that make it work

| # | Idea | Purpose | Code |
|---|------|---------|------|
| 1 | **Perceptual compression** | Move diffusion out of pixel space into a compact, perceptually meaningful latent | `ldm/models/autoencoder.py`, `ldm/modules/losses/contperceptual.py` |
| 2 | **Semantic compression** | Learn the data distribution by denoising in the latent space with a U-Net | `ldm/models/diffusion/ddpm.py`, `ldm/modules/diffusionmodules/openaimodel.py` |
| 3 | **Cross-attention conditioning** | Let the generator follow text, classes, layouts, etc. without retraining per task | `ldm/modules/attention.py` |

> Mental model: **Autoencoder = what to keep. Diffusion = what to generate. Cross-attention = what to follow.**

---

## Quick start

> The code is Linux-oriented and pins old versions (`Python 3.8`, `PyTorch 1.7`, `PyTorch-Lightning 1.4.2`).
> On Windows, use **WSL2** (recommended) or Git Bash where noted. See [docs/HOW_TO_RUN.md](docs/HOW_TO_RUN.md)
> for full setup, Windows caveats, and troubleshooting.

```bash
# 1) Create the conda environment
conda env create -f environment.yaml
conda activate ldm

# 2) Download pretrained weights (several GB)
bash scripts/download_models.sh

# 3) Text-to-image
python scripts/txt2img.py \
  --prompt "a virus monster is playing guitar, oil on canvas" \
  --ddim_eta 0.0 --n_samples 4 --n_iter 4 --scale 5.0 --ddim_steps 50

# 4) Inpainting
python scripts/inpaint.py --indir data/inpainting_examples/ --outdir outputs/inpainting_results

# 5) Unconditional (LSUN / FFHQ / CelebA-HQ)
CUDA_VISIBLE_DEVICES=0 python scripts/sample_diffusion.py \
  -r models/ldm/<model_spec>/model.ckpt -l outputs -n 8 --batch_size 4 -c 200 -e 1.0
```

Train your own:

```bash
# Stage 1: autoencoder
CUDA_VISIBLE_DEVICES=0 python main.py \
  --base configs/autoencoder/autoencoder_kl_8x8x64.yaml -t --gpus 0,

# Stage 2: latent diffusion model
CUDA_VISIBLE_DEVICES=0 python main.py \
  --base configs/latent-diffusion/lsun_bedrooms-ldm-vq-4.yaml -t --gpus 0,
```

---

## Repository layout

```
latent-diffusion/
├── main.py                      # PyTorch-Lightning training / testing entry point
├── environment.yaml             # conda environment (Python 3.8, torch 1.7, PL 1.4.2)
├── setup.py
├── configs/
│   ├── autoencoder/             # stage-1 autoencoder configs (f = 4/8/16/32)
│   └── latent-diffusion/        # stage-2 LDM configs (LSUN, FFHQ, CelebA-HQ, ...)
├── ldm/
│   ├── models/
│   │   ├── autoencoder.py       # VQModel / AutoencoderKL
│   │   └── diffusion/
│   │       ├── ddpm.py          # DDPM + LatentDiffusion (core)
│   │       ├── ddim.py          # DDIM sampler
│   │       ├── plms.py          # PLMS sampler
│   │       └── classifier.py
│   ├── modules/
│   │   ├── attention.py         # self-attention, CrossAttention, SpatialTransformer
│   │   ├── diffusionmodules/
│   │   │   ├── openaimodel.py   # U-Net backbone
│   │   │   └── model.py         # encoder/decoder
│   │   ├── encoders/modules.py  # text/class/condition encoders
│   │   ├── losses/              # perceptual + adversarial losses
│   │   └── distributions/       # diagonal Gaussian posterior
│   └── data/                    # dataset loaders
├── scripts/                     # inference + helper scripts
│   ├── txt2img.py
│   ├── inpaint.py
│   ├── sample_diffusion.py
│   ├── knn2img.py
│   ├── download_models.sh
│   └── download_first_stages.sh
├── docs/                        # documentation written for this repo
├── Paper/                       # paper PDF, abstract, and the full explainer (README.md)
└── assets/, data/, models/      # example images, test data, model configs
```

---

## Documentation

| Document | What it covers |
|----------|----------------|
| [Paper/README.md](Paper/README.md) | **Full paper-style explainer**: project overview, theory, code flow, how to run, and modern context (2022 → 2026) |
| [docs/THEORY.md](docs/THEORY.md) | The math: DDPM, score matching, the latent objective, VAE/VQ, attention, guidance, DDIM/PLMS |
| [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) | How the components fit together: autoencoder, U-Net, conditioning, samplers, tensor shapes |
| [docs/HOW_TO_RUN.md](docs/HOW_TO_RUN.md) | Full setup, inference and training commands, Windows/WSL notes, troubleshooting |
| [docs/CODE_MAP.md](docs/CODE_MAP.md) | File-by-file and function-by-function walkthrough of the codebase |
| [docs/ORIGINAL_README.md](docs/ORIGINAL_README.md) | The original upstream README (model zoo, FID tables, download links) |

Suggested reading order: **README → THEORY → ARCHITECTURE → CODE_MAP → HOW_TO_RUN**, then reproduce a
small experiment (e.g. text-to-image with different `--scale` / `--ddim_steps`).

---

## Citation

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

## License

The model code and weights follow the original project's license; see [LICENSE](LICENSE). The
documentation files under `docs/` and this README were written for this repository and summarize the
original work.

---

## Credits

- **Original code and models:** Robin Rombach, Andreas Blattmann, Dominik Lorenz, Patrick Esser,
  Björn Ommer — <https://github.com/CompVis/latent-diffusion>
- **U-Net / diffusion foundations:** OpenAI ADM (<https://github.com/openai/guided-diffusion>),
  lucidrains' denoising-diffusion-pytorch, and the `taming-transformers` VQGAN code.
- **Transformer encoder:** `x-transformers` by lucidrains.
