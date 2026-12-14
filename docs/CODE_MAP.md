<div align="center">

# ??? Code Map

*A file-by-file and function-by-function walkthrough of the codebase.*

[![Back to README](https://img.shields.io/badge/?_Back-README-1f6feb?style=flat-square)](../README.md)
[![Theory](https://img.shields.io/badge/Docs-Theory-6e7681?style=flat-square)](THEORY.md)
[![Architecture](https://img.shields.io/badge/Docs-Architecture-6e7681?style=flat-square)](ARCHITECTURE.md)
[![How to Run](https://img.shields.io/badge/Docs-How_to_Run-6e7681?style=flat-square)](HOW_TO_RUN.md)

</div>

---

## Project context

This is a practical map of where things live in the source. Line numbers can shift after edits.

### File structure (full)

```text
latent-diffusion/
??? main.py                        # training/testing driver (PyTorch Lightning)
??? setup.py                       # package install
??? environment.yaml               # pinned conda env
??? notebook_helpers.py            # notebook utilities
??? configs/
?   ??? autoencoder/               # stage-1 configs (KL/VQ, f=4/8/16/32)
?   ??? latent-diffusion/          # stage-2 configs (txt2img, LSUN, FFHQ, inpaint, ...)
?   ??? retrieval-augmented-diffusion/
??? ldm/
?   ??? models/
?   ?   ??? autoencoder.py         # AutoencoderKL, VQModel
?   ?   ??? diffusion/
?   ?       ??? ddpm.py            # DDPM, LatentDiffusion (core)
?   ?       ??? ddim.py            # DDIM sampler
?   ?       ??? plms.py            # PLMS sampler
?   ?       ??? classifier.py      # classifier guidance helper
?   ??? modules/
?   ?   ??? attention.py           # CrossAttention, SpatialTransformer
?   ?   ??? diffusionmodules/      # U-Net + encoder/decoder blocks
?   ?   ??? encoders/modules.py    # condition encoders (BERT/CLIP/class/...)
?   ?   ??? losses/                # LPIPS + GAN + KL/VQ losses
?   ?   ??? distributions/         # DiagonalGaussianDistribution
?   ?   ??? ema.py                 # EMA weights
?   ?   ??? x_transformer.py       # transformer building blocks
?   ??? data/                      # dataset loaders (LSUN, ImageNet, faces, ...)
?   ??? util.py                    # instantiate_from_config, checkpoints
??? scripts/                       # inference + download scripts
??? docs/                          # documentation
??? Paper/                         # paper + explainer
??? assets/                        # demo images/animation
```

### Step-by-step: how the code works (one training/sampling pass)

1. **Config loads** (`main.py` / scripts): YAML is parsed and objects are built via `instantiate_from_config`.
2. **Stage 1 encode** (`AutoencoderKL.encode` / `VQModel.encode`): image ? latent `z`.
3. **Noise** (`ddpm.q_sample`): pick timestep `t`, mix `z` with noise `?` to get `z_t`.
4. **Condition** (`get_learned_conditioning`): encode prompt/class/layout into `c`.
5. **Predict noise** (`UNetModel` via `LatentDiffusion.apply_model`): output `??`.
6. **Loss/backprop** (`p_losses`): MSE between `?` and `??` (plus AE losses in stage 1).
7. **Sample** (`DDIMSampler`/`PLMSSampler`): denoise `z_T ? z_0`, then decode `D(z_0 / scale_factor)`.

---

## 1. Top-level files

| File | Purpose |
|------|---------|
| `main.py` | Training/testing driver built on PyTorch-Lightning. Parses YAML configs, instantiates model/data, builds trainer + callbacks, runs `fit`/`test`. |
| `environment.yaml` | Conda environment pinned to Python 3.8, torch 1.7, PL 1.4.2. |
| `setup.py` | Installs the `ldm` package. |
| `notebook_helpers.py` | Utilities used by the example notebooks. |
| `README.md` | This repository's documentation entry point. |
| `docs/` | Theory, architecture, run guide, code map, original README. |
| `configs/` | YAML configs for stage-1 autoencoders and stage-2 LDMs. |
| `ldm/` | The library code (models, modules, data). |
| `scripts/` | Inference scripts and download helpers. |
| `assets/`, `data/`, `models/` | Figures, example inputs, and model configs (weights are downloaded). |

---

## 2. `ldm/models/`

### `ldm/models/autoencoder.py`

| Symbol | Description |
|--------|-------------|
| `VQModel` | Vector-quantized autoencoder (VQGAN-style). `encode`, `decode`, `forward`, `training_step`, `configure_optimizers`. |
| `VQModelInterface` | Extends `VQModel` with helpers for conditional tasks. |
| `AutoencoderKL` | Continuous Gaussian autoencoder. `encode` returns `DiagonalGaussianDistribution`. |
| `IdentityFirstStage` | Pass-through "autoencoder" when diffusing pixels directly. |

Key flow in `AutoencoderKL`:

```
encode(x):        h = encoder(x); moments = quant_conv(h); return DiagonalGaussianDistribution(moments)
decode(z):        z = post_quant_conv(z); return decoder(z)
forward(x):       posterior = encode(x); z = posterior.sample(); return decode(z), posterior
training_step:    reconstruction loss via self.loss(inputs, reconstructions, posterior, optimizer_idx, ...)
```

### `ldm/models/diffusion/ddpm.py`

| Symbol | Description |
|--------|-------------|
| `DDPM` | Pixel-space diffusion. Educational baseline; contains the schedule and sampling math reused by LDM. |
| `LatentDiffusion(DDPM)` | The actual LDM. Adds first-stage autoencoder and condition encoder. |
| `DiffusionWrapper` | Holds the U-Net and dispatches `c_concat` / `c_crossattn`. |

`DDPM` highlights:

| Function | Purpose |
|----------|---------|
| `register_schedule` | Builds `betas`, `alphas_cumprod`, posterior coefficients, VLB weights. |
| `q_mean_variance` | Distribution `q(x_t | x₀)`. |
| `q_sample` | Forward noising: `√ᾱ_t·x₀ + √(1−ᾱ_t)·ε`. |
| `q_posterior` | Posterior `q(x_{t-1} | x_t, x₀)`. |
| `predict_start_from_noise` | Recover `x̂₀` from predicted noise. |
| `p_mean_variance` | Model's reverse-step mean/variance. |
| `p_sample` / `p_sample_loop` / `sample` | Ancestral sampling. |
| `p_losses` | Noise-prediction MSE (+ optional VLB term). |
| `ema_scope` | Context manager to swap in EMA weights for evaluation. |

`LatentDiffusion` highlights:

| Function | Purpose |
|----------|---------|
| `instantiate_first_stage` | Builds the autoencoder and freezes it. |
| `instantiate_cond_stage` | Builds the condition encoder (text/class/…). |
| `get_first_stage_encoding` | Samples latent `z` from the posterior and applies `scale_factor`. |
| `get_learned_conditioning` | Runs the condition encoder `τ`. |
| `get_input` | Full preprocessing: image → `z`, condition → `c`. |
| `encode_first_stage` / `decode_first_stage` | `E(x)` / `D(z)` with optional patch-wise handling for huge images. |
| `apply_model` | Calls U-Net with the correct condition dict. |
| `p_losses` | Latent-space noise-prediction loss. |
| `p_mean_variance` / `p_sample` | Conditional reverse step. |
| `forward` | Samples `t` and calls `p_losses`. |

### `ldm/models/diffusion/ddim.py`

`DDIMSampler` — deterministic/η-stochastic fast sampler. Main method `sample(S, batch_size, shape,
conditioning, unconditional_guidance_scale, unconditional_conditioning, eta, ...)`.

### `ldm/models/diffusion/plms.py`

`PLMSSampler` — pseudo-numerical multi-step sampler, faster at low step counts.

### `ldm/models/diffusion/classifier.py`

Noise-aware classifier used for classifier guidance / evaluation.

---

## 3. `ldm/modules/`

### `ldm/modules/attention.py`

| Symbol | Purpose |
|--------|---------|
| `CrossAttention` | `softmax(QKᵀ/√d)V`; Q from features, K/V from `context` (self-attention if `context=None`). |
| `BasicTransformerBlock` | LayerNorm → self-attn → LayerNorm → cross-attn → LayerNorm → feed-forward, all residual. |
| `SpatialTransformer` | Applies transformer blocks to image-like tensors and restores `B×C×H×W`. |

### `ldm/modules/diffusionmodules/openaimodel.py`

| Symbol | Purpose |
|--------|---------|
| `UNetModel` | Main denoiser. `forward(x, timesteps, context, y)`. |
| `TimestepEmbedSequential` | Routes timestep embeddings to blocks and context to `SpatialTransformer`. |
| `ResBlock`, `AttentionBlock`, `Downsample`, `Upsample` | Standard U-Net building blocks. |

### `ldm/modules/diffusionmodules/model.py`

Encoder/decoder backbone for the autoencoder (`Encoder`, `Decoder`, `ResnetBlock`, `AttnBlock`).

### `ldm/modules/diffusionmodules/util.py`

Utilities: timestep embedding, checkpointing, `extract_into_tensor`, `make_beta_schedule`, etc.

### `ldm/modules/encoders/modules.py`

Condition encoders: `FrozenCLIPEmbedder`, `FrozenOpenCLIPEmbedder`, `BERTEmbedder`, class-label and
other adapters.

### `ldm/modules/losses/contperceptual.py`

`LPIPSWithDiscriminator` — reconstruction + LPIPS + hinge GAN + KL/codebook loss, with adaptive GAN
weighting. This is the stage-1 training objective.

### `ldm/modules/losses/vqperceptual.py`

VQ-specific variants (imported from `taming-transformers`).

### `ldm/modules/distributions/distributions.py`

`DiagonalGaussianDistribution` — mean/logvar → sample, mode, KL. Backbone of the KL autoencoder.

### `ldm/modules/ema.py`

`LitEma` — exponential moving average of model weights for stable evaluation.

### `ldm/modules/x_transformer.py`

Transformer encoder building blocks (from lucidrains' `x-transformers`).

### `ldm/modules/image_degradation/`

BSRGAN-based degradation pipeline used to build super-resolution training pairs.

---

## 4. `ldm/data/`

| File | Purpose |
|------|---------|
| `ldm/data/base.py` | Base dataset classes, including iterable text-to-image datasets. |
| `ldm/data/imagenet.py` | ImageNet class-conditional dataset. |
| `ldm/data/lsun.py` | LSUN dataset loader. |

The data module used by `main.py` is `main.DataModuleFromConfig`, which instantiates the datasets
named in the YAML `data:` section.

---

## 5. `scripts/`

| Script | Purpose |
|--------|---------|
| `txt2img.py` | Text-to-image sampling (DDIM/PLMS, classifier-free guidance). |
| `inpaint.py` | Inpainting on a folder of images + masks. |
| `sample_diffusion.py` | Generic unconditional/conditional sampling from a checkpoint. |
| `knn2img.py` | Retrieval-augmented text-to-image (RDM). |
| `train_searcher.py` | Builds the ScaNN index for retrieval databases. |
| `download_models.sh` | Downloads all LDM checkpoints. |
| `download_first_stages.sh` | Downloads all autoencoder checkpoints. |
| `latent_imagenet_diffusion.ipynb` | Class-conditional ImageNet demo. |

---

## 6. `configs/`

### Autoencoders (`configs/autoencoder/`)

| Config | Downsamples | Latent channels | Notes |
|--------|-------------|-----------------|-------|
| `autoencoder_kl_8x8x64.yaml` | 32× | 64 | `f=32, d=64` |
| `autoencoder_kl_16x16x16.yaml` | 16× | 16 | `f=16, d=16` |
| `autoencoder_kl_32x32x4.yaml` | 8× | 4 | `f=8, d=4` |
| `autoencoder_kl_64x64x3.yaml` | 4× | 3 | `f=4, d=3` |

### Latent diffusion (`configs/latent-diffusion/`)

| Config | Dataset / task | Autoencoder | Conditioning |
|--------|----------------|-------------|--------------|
| `celebahq-ldm-vq-4.yaml` | CelebA-HQ unconditional | VQ-4 | none |
| `ffhq-ldm-vq-4.yaml` | FFHQ unconditional | VQ-4 | none |
| `lsun_bedrooms-ldm-vq-4.yaml` | LSUN bedrooms | VQ-4 | none |
| `lsun_churches-ldm-kl-8.yaml` | LSUN churches | KL-8 | none |
| `cin-ldm-vq-f8.yaml` | ImageNet class-conditional | VQ-8 | class |
| `cin256-v2.yaml` | ImageNet class-conditional | VQ-8 | class |
| `txt2img-1p4B-eval.yaml` | LAION text-to-image | KL-8 | cross-attn (BERT) |

`configs/retrieval-augmented-diffusion/768x768.yaml` configures the RDM.

---

## 7. Two call graphs

### Training

```
main.py
 └─ Trainer.fit
     └─ LatentDiffusion.training_step
         └─ shared_step
             ├─ get_input
             │   ├─ encode_first_stage          (→ z)
             │   └─ get_learned_conditioning    (→ c)
             └─ forward
                 ├─ q_sample                    (→ z_t)
                 └─ p_losses
                     ├─ apply_model             (U-Net → ε̂)
                     └─ get_loss                (MSE)
```

### Sampling

```
scripts/txt2img.py
 ├─ load_model_from_config
 ├─ DDIMSampler/PLMSSampler
 │   └─ sample
 │       └─ p_sample loop
 │           ├─ apply_model                (U-Net → ε̂)
 │           └─ p_mean_variance            (reverse step)
 └─ decode_first_stage                     (→ image)
```

---

## 8. Common modification points

| Goal | Edit |
|------|------|
| Change compression factor / latent size | `configs/autoencoder/*.yaml` (`ch_mult`, `z_channels`) |
| Switch KL ↔ VQ | Change `first_stage_config.target` |
| Change text encoder | `cond_stage_config.target` (BERT/CLIP) + `context_dim` in U-Net |
| Add a new condition type | Implement an encoder in `ldm/modules/encoders/modules.py`, wire it via config |
| Change guidance behavior | `scripts/txt2img.py` / `ddim.py` (`unconditional_guidance_scale`) |
| Change loss | `LatentDiffusion.p_losses` (diffusion) or `LPIPSWithDiscriminator` (autoencoder) |
| Add a new dataset | `ldm/data/` + a YAML `data:` section |
