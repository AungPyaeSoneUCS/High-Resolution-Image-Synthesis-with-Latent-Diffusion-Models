<div align="center">

# ?? Theory ? How Latent Diffusion Models Work

*The math behind the code, explained step by step.*

[![Back to README](https://img.shields.io/badge/?_Back-README-1f6feb?style=flat-square)](../README.md)
[![Architecture](https://img.shields.io/badge/Docs-Architecture-6e7681?style=flat-square)](ARCHITECTURE.md)
[![Code Map](https://img.shields.io/badge/Docs-Code_Map-6e7681?style=flat-square)](CODE_MAP.md)
[![How to Run](https://img.shields.io/badge/Docs-How_to_Run-6e7681?style=flat-square)](HOW_TO_RUN.md)

</div>

---

## Project context

This document explains the mathematics behind the code. Read it alongside [`ARCHITECTURE.md`](ARCHITECTURE.md) and the source in `ldm/`.

### File structure (relevant to theory)

```text
ldm/
??? models/diffusion/ddpm.py          # DDPM + LatentDiffusion (forward/reverse process, loss)
??? models/autoencoder.py             # AutoencoderKL / VQModel (latent compression)
??? modules/attention.py              # Self/cross-attention, SpatialTransformer
??? modules/distributions/            # Diagonal Gaussian posterior (KL)
??? modules/losses/contperceptual.py  # Perceptual + adversarial + KL/VQ losses
```

### How it works (step by step)

1. **Compress** an image `x` into a latent `z = E(x)` using a pretrained autoencoder.
2. **Forward diffuse**: add Gaussian noise to `z` over `t` steps (`q_sample`).
3. **Learn to denoise**: train a U-Net to predict the noise `?` from `(z_t, t, condition)`.
4. **Condition**: inject text/class/layout via cross-attention (`?(y)` ? K,V).
5. **Sample**: start from noise `z_T ~ N(0,I)`, iteratively denoise (DDIM/PLMS), then decode `x? = D(z_0 / scale)`.

---

## 1. Diffusion models in one page

A diffusion model defines two processes over data `x₀`:

### 1.1 Forward process (add noise)

A fixed Markov chain adds small Gaussian noise at each step `t = 1 … T`:

```
q(x_t | x_{t-1}) = N( x_t ; √(1 − β_t) · x_{t-1},  β_t · I )
```

`β_t` is the **noise schedule**. Because Gaussians compose, we can sample any `x_t` directly:

```
q(x_t | x₀) = N( x_t ; √(ᾱ_t) · x₀,  (1 − ᾱ_t) · I ),      ᾱ_t = ∏_{s=1..t} (1 − β_s)
```

Equivalently, with `ε ~ N(0, I)`:

```
x_t = √(ᾱ_t) · x₀ + √(1 − ᾱ_t) · ε
```

This is **`q_sample()`** in `ldm/models/diffusion/ddpm.py`. The schedule tensors
(`betas`, `alphas_cumprod`, `sqrt_alphas_cumprod`, …) are built in `register_schedule()`.

### 1.2 Reverse process (denoise)

We want to learn `p_θ(x_{t-1} | x_t)`. For small `β_t`, the reverse is also approximately Gaussian:

```
p_θ(x_{t-1} | x_t) = N( x_{t-1} ; μ_θ(x_t, t),  Σ_θ(x_t, t) )
```

Training maximizes a variational lower bound (ELBO) on `log p(x₀)`. Ho et al. (DDPM, 2020) showed
that this simplifies, in practice, to **predicting the noise** with an L2 loss:

```
L_simple = E_{t, x₀, ε} [ ‖ ε − ε_θ(x_t, t) ‖² ]
```

This is exactly `p_losses()`: sample `t`, noise the input, predict `ε`, take MSE.

### 1.3 Score-matching interpretation

The optimal denoiser is proportional to the **score** of the noised distribution:

```
ε_θ(x_t, t) ≈ −√(1 − ᾱ_t) · ∇_{x_t} log p(x_t)
```

So "predict the noise" and "estimate the gradient of the log-density" are the same task
(denoising score matching). Sampling is then (stochastic) Langevin-like descent along that score.
This is why DDPM, score-based generative models, and SDE formulations are deeply connected.

---

## 2. The latent diffusion objective

Instead of diffusing pixels, LDM diffuses latents `z = E(x)` produced by a pretrained autoencoder.
The training objective becomes:

```
z₀ = E(x)                                  # encode once (frozen encoder)
z_t = √(ᾱ_t) · z₀ + √(1 − ᾱ_t) · ε
L_LDM = E_{t, z₀, ε} [ ‖ ε − ε_θ(z_t, t, τ_θ(y)) ‖² ]
```

Where:

- `E` is the encoder (`encode_first_stage`), `D` is the decoder (`decode_first_stage`).
- `τ_θ(y)` encodes the condition `y` (text, class, layout, …).
- `ε_θ` is the U-Net, called through `apply_model()`.

At inference we reverse the chain entirely in latent space and decode once at the end:

```
x̂ = D(z₀ / scale_factor)
```

The `scale_factor` (e.g. `0.18215`) rescales latents to roughly unit variance for stable training.

### Why is this valid?

The autoencoder's reconstruction term behaves like a perceptual regularizer, and the diffusion term
models the latent distribution. The paper frames the LDM objective as a (weighted) bound on the data
likelihood where the decoder/encoder pair provides a **perceptual** reconstruction term. The key
empirical claim is that this is a near-optimal tradeoff between **complexity reduction** (small latent
→ cheap diffusion) and **detail preservation** (good decoder → high visual fidelity).

---

## 3. Stage 1: the autoencoder

Two variants appear in `ldm/models/autoencoder.py`.

### 3.1 KL-regularized (`AutoencoderKL`)

The encoder outputs the parameters of a **diagonal Gaussian** posterior:

```
q(z | x) = N( μ(x), diag(σ²(x)) )
```

Latents are sampled with the reparameterization trick (`DiagonalGaussianDistribution.sample()`):

```
z = μ + σ ⊙ ε,     ε ~ N(0, I)
```

The KL term keeps the posterior close to a standard normal prior so the latent space is smooth and
diffusion-friendly.

### 3.2 Vector-quantized (`VQModel`)

The encoder output is snapped to the nearest entry of a learned **codebook**:

```
z_q = argmin_{e_k ∈ C} ‖ z_e − e_k ‖²
```

This yields discrete tokens (VQGAN-style). The decoder reconstructs from the quantized embedding.

### 3.3 Autoencoder loss

From `ldm/modules/losses/contperceptual.py` (`LPIPSWithDiscriminator`):

```
L_AE = L_recon (L1)
     + λ_perceptual · LPIPS(x, x̂)
     + λ_adversarial · L_GAN(x̂)
     + λ_KL · KL(q(z|x) ‖ N(0, I))        # KL variant
     + λ_codebook · L_commitment          # VQ variant
```

The adversarial (patch-discriminator) term is weighted **adaptively** using the ratio of gradient
norms of the reconstruction and GAN losses (`calculate_adaptive_weight`). This prevents the GAN loss
from overwhelming reconstruction early in training — a trick inherited from VQGAN.

The combination is what makes a *small* latent still decode to a *sharp* image.

---

## 4. Stage 2: the U-Net denoiser

`ldm/modules/diffusionmodules/openaimodel.py` implements the ADM-style U-Net.

| Component | Role |
|-----------|------|
| Convolutional encoder/decoder + skip connections | Multi-scale feature extraction |
| ResBlocks + GroupNorm | Main building blocks |
| Sinusoidal timestep embedding | Tells the network *which noise level* it is at (`TimestepEmbedSequential`) |
| Self-attention | Global spatial mixing at selected resolutions |
| `SpatialTransformer` | Applies transformer blocks on `B×C×H×W` features reshaped to `B×(HW)×C` |

The network is fully convolutional, so it can be run on larger latents than seen in training
(the "Beyond 256²" trick in the README).

---

## 5. Conditioning: cross-attention

This is the mechanism that makes LDM a *general* conditional generator.

### 5.1 Cross-attention

From `ldm/modules/attention.py` (`CrossAttention`):

```
Q = W_Q · φ(z)          # queries from U-Net latent features
K = W_K · τ(y)          # keys   from condition embedding
V = W_V · τ(y)          # values from condition embedding

Attention(Q, K, V) = softmax( Q Kᵀ / √d ) · V
```

`BasicTransformerBlock` stacks **self-attention → cross-attention → feed-forward** with residuals and
LayerNorm.

Because only the encoder `τ` changes, the *same* diffusion backbone can be conditioned on:

- **Text** → BERT or CLIP token embeddings
- **Class labels** → class embedding / learned lookup
- **Layout / segmentation** → encoded map, often concatenated
- **Inpainting / super-resolution** → masked or low-res image, concatenated spatially

### 5.2 Two conditioning modes

`LatentDiffusion` chooses based on `conditioning_key`:

| Mode | Config value | How the condition enters | Typical tasks |
|------|--------------|--------------------------|----------------|
| Concatenation | `concat` | Condition is concatenated to the noisy latent channels | inpainting, super-resolution, segmentation |
| Cross-attention | `crossattn` | Condition becomes keys/values in attention | text-to-image, class-conditional |

In code, `apply_model()` builds `{'c_concat': [...]}` or `{'c_crossattn': [...]}` and passes it to
the U-Net's `forward`.

---

## 6. Classifier-free guidance (CFG)

At sampling time we can strengthen the condition by extrapolating away from the unconditional
prediction:

```
ε̃ = ε_θ(z_t, ∅) + s · ( ε_θ(z_t, y) − ε_θ(z_t, ∅) )
```

- `s = 1` → plain conditional sampling.
- `s > 1` → stronger prompt/class adherence, but lower diversity.
- `∅` is the empty/null condition (e.g. `""` for text).

In `scripts/txt2img.py` this is driven by `--scale`, using `unconditional_guidance_scale` and
`unconditional_conditioning`.

---

## 7. Sampling algorithms

The forward chain has `T = 1000` steps, but we do not need all of them at inference.

### 7.1 DDPM (ancestral)

Iteratively sample `x_{t-1} ~ N(μ_θ(x_t, t), Σ_θ)` for all `T` steps (`p_sample_loop`).
Stochastic, high quality, slow.

### 7.2 DDIM

A non-Markovian, deterministic (when `η = 0`) sampler that can skip many steps:

```
x_{t-1} = √(ᾱ_{t-1}) · x̂₀ + √(1 − ᾱ_{t-1} − σ²) · ε_θ(x_t, t) + σ · ε
```

- `η` (`--ddim_eta`) controls stochasticity; `η = 0` is deterministic and fast.
- Implemented in `ldm/models/diffusion/ddim.py`.

### 7.3 PLMS

A pseudo-numerical multi-step integrator that reaches good quality in even fewer steps
(`ldm/models/diffusion/plms.py`, enabled with `--plms`).

---

## 8. Metrics

- **FID** — Fréchet Inception Distance between real and generated feature distributions (lower is better).
- **Inception Score (IS)** — quality/diversity proxy (higher is better).
- **Precision / Recall** — fidelity vs coverage of the generated distribution.

The original README's model zoo tabulates these numbers for every released checkpoint.

---

## 9. Summary of key equations

| Concept | Equation |
|---------|----------|
| Forward marginal | `x_t = √(ᾱ_t) x₀ + √(1−ᾱ_t) ε` |
| Reverse step | `p_θ(x_{t-1} | x_t) = N(μ_θ, Σ_θ)` |
| Training loss | `‖ ε − ε_θ(x_t, t) ‖²` |
| Latent encode | `z = E(x)` |
| Latent loss | `‖ ε − ε_θ(z_t, t, τ(y)) ‖²` |
| Cross-attention | `softmax(QKᵀ/√d) V` |
| Classifier-free guidance | `ε̃ = ε(∅) + s·(ε(y) − ε(∅))` |
