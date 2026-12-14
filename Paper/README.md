<div align="center">

# ?? Latent Diffusion Models ? Paper Guide

### High-Resolution Image Synthesis with Latent Diffusion

*A complete, modern-style guide to the code, the theory, and how to run it.*

[![arXiv](https://img.shields.io/badge/arXiv-2112.10752-b31b1b?style=for-the-badge&logo=arxiv&logoColor=white)](https://arxiv.org/abs/2112.10752)
[![CVPR 2022](https://img.shields.io/badge/CVPR-2022-1f6feb?style=for-the-badge)](https://openaccess.thecvf.com/content/CVPR2022/html/Rombach_High-Resolution_Image_Synthesis_With_Latent_Diffusion_Models_CVPR_2022_paper.html)
[![Python](https://img.shields.io/badge/Python-3.8-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-1.7-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)](https://pytorch.org/)
[![License](https://img.shields.io/badge/License-MIT-green?style=for-the-badge)](../LICENSE)

<br/>

<img src="../assets/results.gif" alt="Latent Diffusion demo animation" width="760" />

<br/>
<sub>Demo animation ? text-to-image synthesis with Latent Diffusion (BERT + KL-autoencoder).</sub>

</div>

---

> **Paper:** *High-Resolution Image Synthesis with Latent Diffusion Models*  
> Robin Rombach, Andreas Blattmann, Dominik Lorenz, Patrick Esser, Bj?rn Ommer ? **CVPR 2022**  
> arXiv: [2112.10752](https://arxiv.org/abs/2112.10752) ? Code: [CompVis/latent-diffusion](https://github.com/CompVis/latent-diffusion)
>
> This document explains the project, the theory, the code flow, how to run it, and how it fits into the modern (2026) generative-AI landscape.

---

## Demo

<div align="center">
  <img src="../assets/txt2img-preview.png" alt="Text-to-image demo samples" width="820" />
  <br/>
  <sub>Text-to-image samples generated with the Latent Diffusion text model.</sub>
</div>

---

## Table of contents

1. [What this project is](#1-what-this-project-is)
   - [The one-sentence idea](#the-one-sentence-idea)
   - [Perceptual vs semantic compression](#perceptual-vs-semantic-compression-the-key-insight)
   - [What it can do](#what-it-can-do)
2. [The theory used ? and where it lives](#2-the-theory-used--and-where-it-lives)
   - [2.1 Diffusion probabilistic models (DDPM)](#21-diffusion-probabilistic-models-ddpm)
   - [2.2 Latent diffusion (the LDM objective)](#22-latent-diffusion-the-ldm-objective)
   - [2.3 The autoencoder (stage 1)](#23-the-autoencoder-stage-1)
   - [2.4 The U-Net backbone](#24-the-u-net-backbone)
   - [2.5 Conditioning via cross-attention](#25-conditioning-via-cross-attention-the-general-mechanism)
   - [2.6 Classifier-free guidance (CFG)](#26-classifier-free-guidance-cfg)
   - [2.7 Sampling algorithms](#27-sampling-algorithms)
   - [2.8 Evaluation metrics](#28-evaluation-metrics)
3. [How the code flows](#3-how-the-code-flows)
4. [How to run it](#4-how-to-run-it)
5. [How to understand it ? a study order](#5-how-to-understand-it--a-study-order)
6. [Modern context: from LDM (2022) to 2026](#6-modern-context-from-ldm-2022-to-2026)
7. [Engineering: this repo vs modern stacks](#7-engineering-this-repo-vs-modern-stacks)
8. [Glossary](#8-glossary)
9. [References](#9-references)

---

## At a glance

| Question | Answer |
|---|---|
| **What is it?** | The official latent-diffusion codebase ? the direct ancestor of Stable Diffusion |
| **Core trick** | Run diffusion in a compressed latent space, not pixel space |
| **Compression** | `H?W?3 ? (H/8)?(W/8)?4` (? 48?64? fewer values) |
| **Backbone** | U-Net (ADM-style) with self- and cross-attention |
| **Conditioning** | Cross-attention on text / class / layout embeddings |
| **Tasks** | Unconditional, class-conditional, text-to-image, inpainting, super-resolution, semantic/layout synthesis |
| **Why it matters** | Made high-resolution diffusion practical; foundation of Stable Diffusion |

```mermaid
flowchart LR
    X["Image x<br/>H?W?3"] --> E["Encoder E"]
    E --> Z["Latent z<br/>H/8 ? W/8 ? 4"]
    Z --> D["Decoder D"]
    D --> XHAT["Reconstruction x?"]

    Z --> N["Add noise ? at step t"]
    N --> ZT["Noisy latent z_t"]

    Y["Condition y<br/>text / class / layout"] --> TAU["Condition encoder ?(y)"]
    TAU --> C["c"]

    ZT --> U["U-Net ??(z_t, t, c)"]
    C --> U
    U --> LOSS["Loss = ?? ? ????"]

    style Z fill:#e8f0ff,stroke:#3b6fd4
    style U fill:#fff1e6,stroke:#e07a1f
    style E fill:#eaf7ea,stroke:#2e8b57
    style D fill:#eaf7ea,stroke:#2e8b57
```

---

## 1. What this project is

`CV/latent-diffusion` is the **official codebase** for the CVPR 2022 paper:

> **High-Resolution Image Synthesis with Latent Diffusion Models**
> Rombach, Blattmann, Lorenz, Esser, Ommer — [arXiv 2112.10752](https://arxiv.org/abs/2112.10752)

It is the **direct ancestor of Stable Diffusion**. The repo trains and samples *Latent Diffusion Models* (LDMs) — diffusion models that operate inside a **compressed latent space** instead of raw pixels.

### The one-sentence idea

> **Don't waste a diffusion model's capacity on imperceptible pixel-level high-frequency detail. First compress the image with a pretrained autoencoder into a small latent, then run diffusion there. Add cross-attention so the model can be conditioned on text, class labels, segmentation maps, bounding boxes, and more.**

### Perceptual vs semantic compression (the key insight)

| Stage | What it does | Model | File |
|---|---|---|---|
| **Perceptual compression** | Removes high-frequency, imperceptible detail; compresses `H×W×3 → (H/8)×(W/8)×4` | Autoencoder (KL or VQ) | `ldm/models/autoencoder.py` |
| **Semantic compression** | Learns the actual data distribution / semantics by denoising in that latent space | U-Net diffusion model | `ldm/models/diffusion/ddpm.py` (`LatentDiffusion`) |
| **Conditioning** | Injects text/class/layout into the U-Net via cross-attention | Transformer blocks | `ldm/modules/attention.py` |

This split is why an LDM is cheap: with `f=8` downsampling you get **64× fewer tokens** than pixel space (and ≈48× fewer scalar values for RGB), so both training and sampling are dramatically cheaper while quality stays high. The paper's central claim is that this is a **near-optimal tradeoff between complexity reduction and detail preservation**.

```mermaid
flowchart TB
    subgraph S1["Stage 1 · Perceptual compression (frozen)"]
        direction LR
        I["image"] --> ENC["Encoder E"]
        ENC --> LAT["latent z"]
        LAT --> DEC["Decoder D"]
        DEC --> REC["reconstruction"]
    end
    subgraph S2["Stage 2 · Semantic compression (trained)"]
        direction LR
        LAT2["latent z"] --> DIFF["U-Net diffusion"]
        COND["condition y"] --> DIFF
        DIFF --> OUT["denoised latent"]
    end
    LAT -.-> LAT2
```

### What it can do

From the README model zoo:

- **Unconditional generation** — CelebA-HQ, FFHQ, LSUN
- **Class-conditional generation** — ImageNet (FID **3.6** with classifier-free guidance)
- **Text-to-image** — LAION / Conceptual Captions (1.45B model)
- **Inpainting** — state of the art at publication
- **Super-resolution** and **semantic / layout-to-image synthesis**

---

## 2. The theory used — and where it lives

### 2.1 Diffusion probabilistic models (DDPM)

A **forward Markov chain** gradually adds Gaussian noise to a clean sample `x₀`:

$$
q(x_t \mid x_{t-1}) = \mathcal{N}\!\left(x_t;\ \sqrt{1-\beta_t}\,x_{t-1},\ \beta_t I\right)
$$

Because Gaussians compose, you can jump directly to any timestep:

$$
q(x_t \mid x_0) = \mathcal{N}\!\left(x_t;\ \sqrt{\bar\alpha_t}\,x_0,\ (1-\bar\alpha_t)I\right),
\qquad \bar\alpha_t = \prod_{s=1}^{t}(1-\beta_s)
$$

In code: `q_sample()` in `ldm/models/diffusion/ddpm.py` (≈ line 274), with schedule buffers `betas`, `alphas_cumprod`, `sqrt_alphas_cumprod`, … built in `register_schedule()` (≈ line 117).

A neural net learns the **reverse process** `p_θ(x_{t-1} | x_t)` by predicting the noise. The simplified (and in practice used) loss is:

$$
\mathcal{L}_{\text{simple}} =
\mathbb{E}_{t,\,x_0,\,\varepsilon}
\left[\left\|\varepsilon - \varepsilon_\theta(x_t, t)\right\|^2\right]
$$

That is exactly `p_losses()` (≈ line 1012 for `LatentDiffusion`, ≈ line 294 for pixel `DDPM`): sample a random `t`, noise the input, ask the U-Net to predict the noise, take MSE. This is also **denoising score matching** — the noise prediction is proportional to the score `∇ log p(x)`, linking DDPM to score-based / SDE generative models.

> 💡 **Intuition:** "predict the noise" and "estimate the gradient of the log-density" are the same task. Sampling is then gradient-ascent-like denoising along that score.

### 2.2 Latent diffusion (the LDM objective)

Encode the image once, then diffuse in latent space:

```python
z    = E(x)                                  # encoder
z_t  = sqrt(alpha_bar_t) * z + sqrt(1 - alpha_bar_t) * eps
loss = MSE(eps, eps_theta(z_t, t, tau_theta(y)))
```

$$
\mathcal{L}_{\text{LDM}} =
\mathbb{E}_{\mathcal{E}(x),\,y,\,\varepsilon,\,t}
\left[\left\|\varepsilon - \varepsilon_\theta(z_t, t, \tau_\theta(y))\right\|^2\right]
$$

- `E` is the **frozen autoencoder** (`encode_first_stage`, `decode_first_stage`).
- `τ_θ(y)` is the **conditioning encoder** (text / class / etc.).
- The latent is rescaled by `scale_factor` (**0.18215** in the text config) for stable diffusion training — see `get_first_stage_encoding()`.

**Why it still works theoretically:** the autoencoder's reconstruction term acts like a perceptual / regularization term, while the diffusion term models the latent distribution. The paper shows this is a valid (weighted) bound on the data likelihood — a *perceptual* variant of the ELBO.

### 2.3 The autoencoder (stage 1)

Two variants, both in `ldm/models/autoencoder.py`:

| Variant | Latent | How it works | Used by |
|---|---|---|---|
| **`AutoencoderKL`** | continuous | Encoder outputs a diagonal Gaussian `q(z|x)=N(μ,σ²)`, sampled with the reparameterization trick (`DiagonalGaussianDistribution`). KL-regularized. | Stable Diffusion |
| **`VQModel`** | discrete | Vector-quantizes the encoder output to a learned codebook (VQGAN / `taming-transformers`). | LSUN / CelebA / ImageNet configs |

The autoencoder loss (`ldm/modules/losses/contperceptual.py`, `LPIPSWithDiscriminator`) combines:

- **Reconstruction** — L1
- **Perceptual loss** — LPIPS
- **Adversarial loss** — patch discriminator, hinge, with an *adaptive* weight computed from gradient norms
- **KL regularizer** — for the KL variant (or a codebook/commitment loss for VQ)

```mermaid
flowchart LR
    X["x"] --> ENC["Encoder"]
    ENC --> POST["q(z|x)"]
    POST --> Z["z"]
    Z --> DEC["Decoder"]
    DEC --> R["x̂"]
    X --> L1["L1 recon"]
    R --> L1
    X --> LP["LPIPS perceptual"]
    R --> LP
    R --> G["Patch discriminator (hinge GAN)"]
    POST --> KL["KL(q(z|x) ‖ N(0,I))"]
    L1 --> TOT["Total AE loss"]
    LP --> TOT
    G --> TOT
    KL --> TOT
```

This **GAN + perceptual + reconstruction** recipe is what makes latents both compressible and visually faithful.

### 2.4 The U-Net backbone

`ldm/modules/diffusionmodules/openaimodel.py` (ported from OpenAI's ADM). Key pieces:

- Convolutional **encoder–decoder with skip connections** (U-Net)
- **ResBlocks + GroupNorm**
- **Timestep conditioning**: sinusoidal positional embedding added into each ResBlock (`TimestepEmbedSequential`, ≈ line 74)
- **Self-attention** at chosen resolutions
- **`SpatialTransformer`** (`ldm/modules/attention.py`, ≈ line 218): reshapes `B×C×H×W → B×(HW)×C`, runs transformer blocks, reshapes back, adds residual

### 2.5 Conditioning via cross-attention (the "general mechanism")

This is what turns a plain generator into a controllable one. From `attention.py` (`CrossAttention`, ≈ line 152):

$$
Q = W_Q\,\varphi(z), \qquad
K = W_K\,\tau(y), \qquad
V = W_V\,\tau(y)
$$

$$
\operatorname{Attention}(Q,K,V) =
\operatorname{softmax}\!\left(\frac{QK^\top}{\sqrt{d}}\right)V
$$

`BasicTransformerBlock` does **self-attention → cross-attention → feed-forward** (≈ line 211). Because keys/values come from `τ(y)`, any condition that can be encoded into a sequence works:

- **Text** — BERT or CLIP token embeddings
- **Class labels** — class embeddings
- **Segmentation maps / bounding boxes** — encoded maps or tokens
- **Inpainting masks / low-res images** — spatially concatenated

Two conditioning modes in `LatentDiffusion`:

| `conditioning_key` | Mechanism | Typical tasks |
|---|---|---|
| `crossattn` | Cross-attention with `K,V` from `τ(y)` | text-to-image, class-conditional |
| `concat` | Condition concatenated spatially to the noisy latent | inpainting, super-resolution, segmentation |

That generality is the paper's headline contribution for controllable synthesis.

### 2.6 Classifier-free guidance (CFG)

At sampling time, mix conditional and unconditional predictions:

$$
\tilde\varepsilon =
\varepsilon_\theta(z_t, \varnothing)
+ s \cdot \left(
\varepsilon_\theta(z_t, y) - \varepsilon_\theta(z_t, \varnothing)
\right)
$$

- `s = 1` → plain conditional sampling
- `s > 1` → stronger prompt/class adherence, lower diversity
- `∅` is the null condition (e.g. `""` for text)

Larger `s` (`--scale`) → better prompt adherence, less diversity. Implemented in the samplers and driven by `--scale` in `scripts/txt2img.py`.

### 2.7 Sampling algorithms

| Sampler | File | Properties |
|---|---|---|
| **DDPM ancestral** | `p_sample_loop` | Stochastic, high quality, slow (≈1000 steps) |
| **DDIM** | `ldm/models/diffusion/ddim.py` | Deterministic when `eta=0`, far fewer steps |
| **PLMS** | `ldm/models/diffusion/plms.py` | Even faster at low step counts (`--plms`) |

`ddim_steps`, `ddim_eta`, and `scale` are the three quality/speed/diversity knobs.

### 2.8 Evaluation metrics

- **FID** — Fréchet Inception Distance (lower is better)
- **Inception Score (IS)** — quality/diversity proxy (higher is better)
- **Precision / Recall** — fidelity vs coverage

LDM-VQ-8 reaches **FID 3.6** on ImageNet class-conditional with guidance.

---

## 3. How the code flows

### Training stage 1 — autoencoder

```
image → Encoder → μ, σ → sample z → Decoder → reconstruction
loss = L1 + LPIPS + GAN + KL
```

### Training stage 2 — LDM

```
image ──E(frozen)──► z ──noise(t)──► z_t
condition y ──τ(frozen or trainable)──► c
U-Net(z_t, t, c) → predicted ε ;  loss = MSE(ε, ε̂)
```

### Inference

```
c = τ(prompt)
z_T ~ N(0, I)
for t = T..1:  z ← DDIM/PLMS step( U-Net(z, t, c), s )
x̂ = D(z / scale_factor)
```

```mermaid
sequenceDiagram
    participant U as User
    participant S as Sampler
    participant M as LatentDiffusion
    participant D as Decoder D
    U->>M: prompt
    M->>M: c = τ(prompt)
    M->>S: z_T ~ N(0,I)
    loop t = T … 1
        S->>M: apply_model(z_t, t, c)
        M-->>S: ε̂
        S->>S: DDIM/PLMS step + guidance
    end
    S-->>M: z_0
    M->>D: z_0 / scale_factor
    D-->>U: image x̂
```

### Key entry points

| File | Role |
|---|---|
| `main.py` | PyTorch-Lightning train/test driver (reads YAML configs) |
| `ldm/models/diffusion/ddpm.py` | `DDPM` (pixel) and `LatentDiffusion` (the real one) |
| `ldm/models/autoencoder.py` | `AutoencoderKL`, `VQModel` |
| `ldm/modules/attention.py` | Self/cross-attention, `SpatialTransformer` |
| `ldm/modules/diffusionmodules/openaimodel.py` | U-Net |
| `configs/autoencoder/*.yaml`, `configs/latent-diffusion/*.yaml` | Model hyperparameters |
| `scripts/txt2img.py`, `inpaint.py`, `sample_diffusion.py`, `knn2img.py` | Inference |

> 📚 Deeper walkthroughs: [`../docs/THEORY.md`](../docs/THEORY.md), [`../docs/ARCHITECTURE.md`](../docs/ARCHITECTURE.md), [`../docs/CODE_MAP.md`](../docs/CODE_MAP.md).

---

## 4. How to run it

> ⚠️ **Reality check about the machine this was documented on**
>
> - Python **3.13.13** installed, but the repo pins **Python 3.8.5**
> - **No `conda`** found
> - **No `nvidia-smi`** found (no NVIDIA GPU toolchain visible)
>
> The repo's `environment.yaml` pins old versions (`torch==1.7.0`, `cuda 11.0`, `pytorch-lightning==1.4.2`) and uses APIs removed in modern Lightning. It is also **Linux/WSL-oriented**:
> - `scripts/download_models.sh` are bash scripts
> - `main.py` uses `signal.SIGUSR1`, which **does not exist on native Windows**
>
> ➡️ **Recommended:** use **WSL2 (Ubuntu)** or a Linux box with an NVIDIA GPU. Native Windows will fight you.

### Step 0 — Install Miniconda (in WSL/Linux)

```bash
wget https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh
bash Miniconda3-latest-Linux-x86_64.sh
```

### Step 1 — Create the environment

```bash
cd latent-diffusion
conda env create -f environment.yaml
conda activate ldm
```

The `-e .` at the end pip-installs the repo itself, and pulls `taming-transformers` and `CLIP` from GitHub.

### Step 2 — Download pretrained weights

```bash
# all LDMs (several GB)
bash scripts/download_models.sh

# optional: pretrained autoencoders
bash scripts/download_first_stages.sh
```

On Windows without bash, download manually:

```powershell
curl -L -o models\ldm\text2img-large\model.ckpt `
  https://ommer-lab.com/files/latent-diffusion/nitro/txt2img-f8-large/model.ckpt
```

URLs are listed in [`ORIGINAL_README.md`](../docs/ORIGINAL_README.md).

### Step 3 — Run inference

**Text-to-image** (needs the 5.7 GB `text2img-large` checkpoint):

```bash
python scripts/txt2img.py \
  --prompt "a virus monster is playing guitar, oil on canvas" \
  --ddim_eta 0.0 --n_samples 4 --n_iter 4 --scale 5.0 --ddim_steps 50
```

| Flag | Meaning |
|---|---|
| `--scale` | Classifier-free guidance strength |
| `--ddim_steps` | Sampler steps (50 is a good balance; >250 diminishing) |
| `--ddim_eta 0.0` | Deterministic/fast; add `--plms` for faster still |
| `--H 384 --W 1024` | Wide high-res via convolutional rollout |

**Inpainting:**

```bash
python scripts/inpaint.py --indir data/inpainting_examples/ --outdir outputs/inpainting_results
```

Input folder needs `*.png` plus `<name>_mask.png`.

**Unconditional** (LSUN, FFHQ, CelebA-HQ):

```bash
CUDA_VISIBLE_DEVICES=0 python scripts/sample_diffusion.py \
  -r models/ldm/<model_spec>/model.ckpt -l outputs -n 8 \
  --batch_size 4 -c 200 -e 1.0
```

`-c` = DDIM steps, `-e` = eta.

**Retrieval-augmented text-to-image:**

```bash
python scripts/knn2img.py --prompt "a happy bear reading a newspaper, oil on canvas"
```

### Step 4 — Train your own

**Stage 1 (autoencoder):**

```bash
CUDA_VISIBLE_DEVICES=0 python main.py \
  --base configs/autoencoder/autoencoder_kl_8x8x64.yaml -t --gpus 0,
```

**Stage 2 (LDM):**

```bash
CUDA_VISIBLE_DEVICES=0 python main.py \
  --base configs/latent-diffusion/lsun_bedrooms-ldm-vq-4.yaml -t --gpus 0,
```

Logs/checkpoints go to `logs/<timestamp>_<config>/`. Data layout is documented in the original README (LSUN, CelebA-HQ/FFHQ via taming-transformers, ImageNet via Academic Torrents).

### Modern / easy alternative

If the pinned environment is painful, use **Hugging Face `diffusers`**, which reimplements Stable Diffusion (LDM's direct successor):

```bash
pip install diffusers transformers accelerate torch
```

```python
from diffusers import StableDiffusionPipeline
import torch

pipe = StableDiffusionPipeline.from_pretrained(
    "runwayml/stable-diffusion-v1-5",
    torch_dtype=torch.float16,
).to("cuda")

pipe("a virus monster playing guitar, oil on canvas").images[0].save("out.png")
```

Same theory, far simpler setup. For this exact repo, though, the conda env is the supported path.

---

## 5. How to understand it — a study order

1. **Skim the paper's Section 3 (Method)** — 3.1 Perceptual Compression, 3.2 Latent Diffusion, 3.3 Conditioning. This maps 1:1 to the three models above.
2. **Trace one training step** in `LatentDiffusion.p_losses` (`ddpm.py` ≈ 1012): `z = E(x)` → `q_sample` → `apply_model` → MSE. Everything else is detail.
3. **Read `autoencoder.py` + `contperceptual.py`** to see why the latent is well-behaved.
4. **Read `attention.py` + the U-Net** to see where conditioning enters.
5. **Read `ddim.py`** to understand fast sampling.
6. **Reproduce the ablations** in Section 4.1: downsample factor `f ∈ {4, 8, 16, 32}` trades FID vs speed — the README reconstruction table lets you see it directly.
7. **Experiment:** run `txt2img.py` varying `--scale`, `--ddim_steps`, `--ddim_eta`; then try `--H/--W` beyond 256 to see the convolutional high-res behavior.

> 🧠 **Mental model to keep:**
> **Autoencoder = "what to keep" (perceptual compression).
> Diffusion = "what to generate" (semantic compression).
> Cross-attention = "what to follow" (conditioning).**

---

## 6. Modern context: from LDM (2022) to 2026

LDM is not the end of the story — it is the *template* for almost every modern open text-to-image system. The core recipe (compress → denoise in latent space → condition) survived; the **backbone, training objective, and scale** changed.

### 6.1 Lineage at a glance

| Year | System | What changed vs. this repo |
|---|---|---|
| 2022 | **LDM / Stable Diffusion 1.x** | VAE latent + U-Net + text cross-attention (SD 1.x uses a CLIP ViT-L/14 text encoder) |
| 2022 | **Stable Diffusion 2.x** | Switched to **OpenCLIP ViT-H** text encoder, retrained on a larger dataset |
| 2023 | **SDXL** | Dual text encoders (CLIP ViT-L + OpenCLIP ViT-bigG), larger U-Net, optional refiner |
| 2023 | **DiT / PixArt** | **Diffusion Transformer** replaces the U-Net backbone |
| 2024 | **SD3 / SD3.5** | **MMDiT** (multimodal transformer) + **rectified flow** training |
| 2024 | **FLUX.1** | 12B rectified-flow transformer; strong prompt following |
| 2023–24 | **ControlNet, LoRA, DreamBooth, IP-Adapter** | Controllability and personalization layered on top |
| 2024 | **SVD / AnimateDiff** | Latent video diffusion (temporal layers) |
| 2025–26 | **FLUX.2, Z-Image, UltraFlux, RAEs** | Single-stream MMDiT, native 4K, representation latents, flow matching, few-step distillation |

```mermaid
timeline
    title Latent image generation, 2022 → 2026
    2022 : LDM / Stable Diffusion 1.x : DDPM in a VAE latent
    2022 : Stable Diffusion 2.x : OpenCLIP text encoder
    2023 : SDXL : dual encoders + refiner
    2023 : DiT / PixArt : transformer backbone
    2024 : SD3 / SD3.5 : MMDiT + rectified flow
    2024 : FLUX.1 : 12B rectified-flow transformer
    2024 : Video LDMs : SVD / AnimateDiff
    2025 : FLUX.2 / Z-Image : single-stream MMDiT, efficiency
    2026 : Native 4K / RAEs : higher-compression and semantic latents
```

### 6.2 What stayed the same

- **Latent-space diffusion** — every major system still compresses pixels before denoising.
- **Conditioning by attention** — text tokens still enter through attention (cross-attention or joint/self-attention).
- **Guidance** — classifier-free guidance remains the default quality/control knob.
- **Two-stage training** — tokenizer/autoencoder first, generative model second (though joint training is an active research direction).

### 6.3 What changed

| Aspect | LDM (2022) | Modern (2023–2026) |
|---|---|---|
| **Backbone** | U-Net (CNN + attention) | Diffusion Transformer (DiT / MMDiT / single-stream DiT) |
| **Objective** | DDPM noise prediction (`ε`) | **Rectified flow / flow matching** (predict velocity), v-prediction |
| **Text encoder** | BERT (original) / CLIP (SD 1.x) | CLIP + T5, LLM-based encoders (e.g. Qwen) |
| **Latent** | VAE, 4 channels, `f=8` | higher-channel VAEs, `f=8`–`f=16`, **representation autoencoders** (SigLIP/DINO features) |
| **Sampling** | 50–1000 DDIM/PLMS steps | 1–8 step distilled models (LCM, Turbo, Lightning) |
| **Resolution** | 256–512 | 1024 native, **4K** native (2025–26) |
| **Attention** | vanilla attention | FlashAttention, xFormers, RoPE, QK-norm |
| **Scale** | 1.45B params | 6B–80B params |

### 6.4 Notable directions (2025–2026)

- **Flow matching / rectified flow** has largely replaced the original DDPM noise-prediction objective for large models.
- **Native high resolution** (2K–4K) via higher-compression VAEs, 2D RoPE with YaRN-style extension, and resolution-aware training.
- **Representation autoencoders (RAEs)** — using frozen vision-foundation features (SigLIP, DINOv3) as the latent space instead of a pure reconstruction VAE.
- **End-to-end / joint VAE + diffusion training** to make the latent "generation-friendly".
- **Single-stream multimodal DiT** — text and image tokens concatenated into one transformer stream.
- **Few-step and sub-second inference** via distillation and reward post-training.

> These are active research areas; the 2022 LDM objective remains the conceptual root even where the architecture has changed.

---

## 7. Engineering: this repo vs modern stacks

If you want to *use* LDMs today rather than study the 2022 code, expect these differences:

| Concern | This repo (2022) | Modern practice |
|---|---|---|
| Runtime | PyTorch-Lightning 1.4.2 | `diffusers` + `accelerate` |
| Precision | FP32 | FP16/BF16 mixed precision |
| Attention | vanilla | FlashAttention / xFormers / SDPA |
| Memory | gradient checkpointing | + CPU offload, quantized weights (8-bit/4-bit) |
| Checkpoints | `.ckpt` | `.safetensors` |
| Sampling | DDIM/PLMS | DPM-Solver++, Euler, LCM/Turbo/Lightning |
| Text | BERT / CLIP | CLIP + T5, dual encoders |
| Control | concat / cross-attn | ControlNet, IP-Adapter, LoRA, T2I-Adapter |
| Deployment | research scripts | ONNX / TensorRT / CoreML / WebGPU |

**Practical recommendation:** study this repo to understand the mechanics, then use `diffusers` for modern inference, fine-tuning (LoRA/DreamBooth), and production.

---

## 8. Glossary

| Term | Meaning |
|---|---|
| **LDM** | Latent Diffusion Model — diffusion in a compressed latent space |
| **VAE** | Variational Autoencoder — the perceptual compressor/decoder |
| **VQ** | Vector Quantization — discrete latent codebook variant |
| **DDPM** | Denoising Diffusion Probabilistic Model |
| **DDIM** | Deterministic (non-Markovian) fast sampler |
| **PLMS** | Pseudo-Numerical Multi-Step sampler |
| **CFG** | Classifier-Free Guidance |
| **ε-prediction** | Network predicts the added noise |
| **Rectified flow** | Modern objective predicting a velocity between noise and data |
| **DiT / MMDiT** | Diffusion Transformer / Multimodal Diffusion Transformer |
| **FID** | Fréchet Inception Distance |
| **LoRA** | Low-Rank Adaptation — cheap fine-tuning |
| **RAE** | Representation Autoencoder — latent built from foundation-model features |
| **Scale factor** | Constant (e.g. `0.18215`) that normalizes latents |

---

## 9. References

**Foundational**

- Rombach et al. *High-Resolution Image Synthesis with Latent Diffusion Models.* CVPR 2022. [arXiv:2112.10752](https://arxiv.org/abs/2112.10752)
- Ho et al. *Denoising Diffusion Probabilistic Models.* NeurIPS 2020. [arXiv:2006.11239](https://arxiv.org/abs/2006.11239)
- Song et al. *Denoising Diffusion Implicit Models (DDIM).* ICLR 2021. [arXiv:2010.02502](https://arxiv.org/abs/2010.02502)
- Song et al. *Score-Based Generative Modeling through Stochastic Differential Equations.* ICLR 2021. [arXiv:2011.13456](https://arxiv.org/abs/2011.13456)
- Esser et al. *Taming Transformers for High-Resolution Image Synthesis (VQGAN).* CVPR 2021. [arXiv:2012.09841](https://arxiv.org/abs/2012.09841)
- Ho & Salimans. *Classifier-Free Diffusion Guidance.* [arXiv:2207.12598](https://arxiv.org/abs/2207.12598)

**Modern descendants & extensions**

- Peebles & Xie. *Scalable Diffusion Models with Transformers (DiT).* [arXiv:2212.09748](https://arxiv.org/abs/2212.09748)
- Esser et al. *Scaling Rectified Flow Transformers for High-Resolution Image Synthesis (SD3).* [arXiv:2403.03206](https://arxiv.org/abs/2403.03206)
- Zhang et al. *Adding Conditional Control to Text-to-Image Diffusion Models (ControlNet).* [arXiv:2302.05543](https://arxiv.org/abs/2302.05543)
- Hu et al. *LoRA: Low-Rank Adaptation of Large Language Models.* [arXiv:2106.09685](https://arxiv.org/abs/2106.09685)
- Ruiz et al. *DreamBooth.* [arXiv:2208.12242](https://arxiv.org/abs/2208.12242)
- Luo et al. *Latent Consistency Models (LCM).* [arXiv:2310.04378](https://arxiv.org/abs/2310.04378)
- Blattmann et al. *Stable Video Diffusion.* [arXiv:2311.13805](https://arxiv.org/abs/2311.13805)
- *Scaling Text-to-Image Diffusion Transformers with Representation Autoencoders.* [arXiv:2601.16208](https://arxiv.org/abs/2601.16208)
- *UltraFlux: native 4K text-to-image.* [arXiv:2511.18050](https://arxiv.org/abs/2511.18050)
- *Z-Image: efficient single-stream diffusion transformer.* [arXiv:2511.22699](https://arxiv.org/abs/2511.22699)

---

<div align="center">

**Credits:** original code and models by Rombach, Blattmann, Lorenz, Esser, and Ommer.
This explainer was written for this repository and summarizes/extends the original material.

[⬆ Back to top](#high-resolution-image-synthesis-with-latent-diffusion-models)

</div>
