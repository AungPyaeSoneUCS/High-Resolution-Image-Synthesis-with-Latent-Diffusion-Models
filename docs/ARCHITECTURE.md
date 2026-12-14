<div align="center">

# ??? Architecture ? How the Code Fits Together

*Components, data flow, and where each piece lives.*

[![Back to README](https://img.shields.io/badge/?_Back-README-1f6feb?style=flat-square)](../README.md)
[![Theory](https://img.shields.io/badge/Docs-Theory-6e7681?style=flat-square)](THEORY.md)
[![Code Map](https://img.shields.io/badge/Docs-Code_Map-6e7681?style=flat-square)](CODE_MAP.md)
[![How to Run](https://img.shields.io/badge/Docs-How_to_Run-6e7681?style=flat-square)](HOW_TO_RUN.md)

</div>

---

## Project context

This document explains the components, how data flows through them, and where each piece lives. For the mathematics, see [THEORY.md](THEORY.md). For commands, see [HOW_TO_RUN.md](HOW_TO_RUN.md).

### File structure (core modules)

```text
ldm/
??? models/
?   ??? autoencoder.py              # AutoencoderKL, VQModel (stage 1)
?   ??? diffusion/
?       ??? ddpm.py                 # DDPM + LatentDiffusion (stage 2)
?       ??? ddim.py                 # DDIM sampler
?       ??? plms.py                 # PLMS sampler
??? modules/
?   ??? attention.py                # CrossAttention, SpatialTransformer
?   ??? diffusionmodules/
?   ?   ??? openaimodel.py          # U-Net backbone
?   ?   ??? model.py                # Encoder/Decoder blocks
?   ??? encoders/modules.py         # Conditioning encoders (text/class/...)
?   ??? losses/contperceptual.py    # AE training losses
??? data/                           # Dataset loaders
```

### How it works (step by step)

1. **Stage 1 (Autoencoder):** encode image `x` ? latent `z`, decode back to `x?`; train with reconstruction + perceptual + GAN (+ KL/VQ) loss.
2. **Freeze stage 1:** the encoder/decoder become fixed perceptual compressors.
3. **Stage 2 (LDM):** sample `t`, noise `z` to `z_t`, encode condition `y` to `c`, predict noise with U-Net, optimize MSE.
4. **Inference:** sample `z_T ~ N(0,I)`, denoise with DDIM/PLMS under condition `c`, decode with `D(z_0 / scale_factor)`.

---

## 1. The two-stage design

```
                 STAGE 1 — perceptual compression (train once, then freeze)
 ┌──────────────────────────────────────────────────────────────────────────────┐
 │  image x ──► Encoder E ──► q(z|x) ──► sample z ──► Decoder D ──► x̂            │
 │  (H×W×3)                              (H/8 × W/8 × 4)                        │
 │  loss = L1 + LPIPS + GAN + KL (or VQ commitment)                             │
 └──────────────────────────────────────────────────────────────────────────────┘
                                   │  frozen E, D
                                   ▼
                 STAGE 2 — latent diffusion (the generative model)
 ┌──────────────────────────────────────────────────────────────────────────────┐
 │  z ──► q_sample(z, t) ──► z_t                                                │
 │  condition y ──► τ(y) ──► c                                                  │
 │  U-Net(z_t, t, c) ──► ε̂        loss = ‖ε − ε̂‖²                               │
 │                                                                              │
 │  inference: z_T ~ N(0,I) ──► DDIM/PLMS loop ──► z₀ ──► D(z₀ / scale) ──► x̂   │
 └──────────────────────────────────────────────────────────────────────────────┘
```

The two stages are trained **separately**. The autoencoder is frozen while the LDM trains.

---

## 2. Tensor shapes

Using the `f=8` text-to-image configuration (`configs/latent-diffusion/txt2img-1p4B-eval.yaml`):

| Stage | Tensor | Shape |
|-------|--------|-------|
| Image | `x` | `B × 3 × H × W` |
| Encoder output | `h` | `B × (2·z_channels) × H/8 × W/8` |
| Latent (after `quant_conv`) | `z` | `B × 4 × H/8 × W/8` |
| Noised latent | `z_t` | same as `z` |
| U-Net output | `ε̂` | same as `z` |
| Decoded image | `x̂` | `B × 3 × H × W` |

For a 256×256 image, the diffusion model sees `32 × 32 × 4 = 4096` values instead of
`256 × 256 × 3 = 196,608` — roughly a **48× reduction** in the tensor the iterative sampler touches.

The downsampling factor `f` is set by `ch_mult` in the autoencoder config. Larger `f` means smaller
latents (faster) but more reconstruction loss; the paper ablates `f ∈ {4, 8, 16, 32}`.

---

## 3. Component map

### 3.1 Autoencoders — `ldm/models/autoencoder.py`

| Class | Latent type | Notes |
|-------|-------------|-------|
| `AutoencoderKL` | continuous Gaussian | `encode()` returns a `DiagonalGaussianDistribution`; `decode()` reconstructs |
| `VQModel` | discrete codebook | `encode()` quantizes to nearest codebook entry |
| `VQModelInterface` | discrete | Adds helpers used by inpainting/super-resolution |
| `IdentityFirstStage` | none | Used when the diffusion model operates directly on pixels |

Key methods:

- `encode(x)` → posterior / quantized latent
- `decode(z)` → image
- `forward(input)` → `(reconstruction, posterior)`
- Loss is built from `lossconfig` (`LPIPSWithDiscriminator` by default).

### 3.2 Diffusion models — `ldm/models/diffusion/ddpm.py`

| Class | Description |
|-------|-------------|
| `DDPM` | Classic pixel-space Gaussian diffusion (baseline / educational) |
| `LatentDiffusion` | The real LDM: adds first-stage encoder/decoder + conditioning |
| `DiffusionWrapper` | Wraps the U-Net and routes `c_concat` / `c_crossattn` |

Important methods on `LatentDiffusion`:

| Method | What it does |
|--------|--------------|
| `get_input(batch)` | Reads image, encodes to `z`, encodes condition to `c` |
| `encode_first_stage(x)` | `E(x)`, optionally patch-wise for huge images |
| `decode_first_stage(z)` | `D(z / scale_factor)`, optionally patch-wise |
| `apply_model(x_noisy, t, cond)` | Calls the U-Net with the right conditioning key |
| `p_losses(x_start, cond, t)` | The training objective (noise prediction MSE) |
| `p_mean_variance(...)` | One reverse-step mean/variance computation |
| `p_sample(...)` | One reverse step |
| `sample(...)` / `p_sample_loop(...)` | Full ancestral sampling loop |

### 3.3 U-Net — `ldm/modules/diffusionmodules/openaimodel.py`

- `UNetModel.forward(x, timesteps, context, y)` is the main entry.
- `TimestepEmbedSequential` injects the timestep embedding into ResBlocks and routes `context`
  into `SpatialTransformer` layers.
- `attention_resolutions` controls where self-attention is applied.
- `use_spatial_transformer` + `context_dim` enable cross-attention conditioning.

### 3.4 Attention — `ldm/modules/attention.py`

| Class | Purpose |
|-------|---------|
| `CrossAttention` | Q from features, K/V from optional context; becomes self-attention if no context |
| `BasicTransformerBlock` | self-attn → cross-attn → feed-forward, with residual + LayerNorm |
| `SpatialTransformer` | Reshapes `B×C×H×W` → `B×(HW)×C`, runs transformer blocks, reshapes back |

### 3.5 Condition encoders — `ldm/modules/encoders/modules.py`

- `FrozenCLIPEmbedder`, `FrozenOpenCLIPEmbedder` — CLIP text embeddings
- `BERTEmbedder` — BERT tokens (used by the 1.4B text config)
- Class-label and other encoders for class-conditional / layout tasks

The condition encoder output shape determines `context_dim` in the U-Net config.

### 3.6 Samplers — `ldm/models/diffusion/ddim.py`, `plms.py`

- `DDIMSampler.sample(S, batch_size, shape, conditioning, ...)`
- `PLMSSampler` — faster multi-step integrator
- Both call `model.apply_model()` and `model.p_mean_variance()`.

---

## 4. Training flow (`main.py`)

```
main.py
  ├─ parse args + YAML configs (OmegaConf)
  ├─ instantiate model      (config.model.target)
  ├─ instantiate data module (config.data.target)
  ├─ build Lightning Trainer + callbacks (image logger, checkpointing, EMA, LR monitor)
  └─ trainer.fit(model, data)
        └─ LatentDiffusion.shared_step(batch)
              ├─ get_input():  x → E(x) = z ;  y → τ(y) = c
              ├─ forward():    sample t, q_sample(z, t) = z_t
              └─ p_losses():   ε̂ = apply_model(z_t, t, c); loss = MSE(ε, ε̂)
```

Configs are merged left-to-right and can be overridden on the command line with `key=value`.

---

## 5. Inference flow (`scripts/txt2img.py`)

```
1. Load config + checkpoint into LatentDiffusion
2. Build sampler (DDIM or PLMS)
3. c  = model.get_learned_conditioning([prompt])
   uc = model.get_learned_conditioning([""])        # for classifier-free guidance
4. samples = sampler.sample(shape=[4, H/8, W/8], conditioning=c,
                            unconditional_guidance_scale=scale,
                            unconditional_conditioning=uc, eta=ddim_eta)
5. images = model.decode_first_stage(samples)
6. images = (images + 1) / 2  → save PNGs
```

---

## 6. Config anatomy

A latent-diffusion config (e.g. `configs/latent-diffusion/lsun_churches-ldm-kl-8.yaml`) has:

```yaml
model:
  target: ldm.models.diffusion.ddpm.LatentDiffusion
  params:
    timesteps: 1000
    beta_schedule: linear
    parameterization: eps          # predict noise
    scale_factor: 0.18215          # latent rescaling
    conditioning_key: crossattn    # or concat / None
    unet_config:      { ... }      # U-Net backbone
    first_stage_config:{ ... }     # autoencoder (E, D)
    cond_stage_config: { ... }     # τ(y): text / class encoder

data:
  target: main.DataModuleFromConfig
  params: { batch_size, train, validation, test }

lightning:
  trainer: { ... }                 # GPUs, precision, accumulate_grad_batches
  callbacks: { ... }               # image logging, checkpointing
```

---

## 7. Where to look for what

| Question | File / function |
|----------|-----------------|
| How is the latent computed? | `LatentDiffusion.encode_first_stage` / `decode_first_stage` |
| How is noise added? | `DDPM.q_sample` |
| What is the loss? | `LatentDiffusion.p_losses` |
| How does text conditioning work? | `get_learned_conditioning` + `CrossAttention` |
| How is guidance applied? | `ddim.py` / `plms.py` (`unconditional_guidance_scale`) |
| How are schedules defined? | `DDPM.register_schedule` |
| Where is the U-Net? | `openaimodel.py` (`UNetModel`) |
| How is the autoencoder trained? | `AutoencoderKL.training_step` + `LPIPSWithDiscriminator` |
| How do I change the compression factor? | `configs/autoencoder/*.yaml` (`ch_mult`, `z_channels`) |
