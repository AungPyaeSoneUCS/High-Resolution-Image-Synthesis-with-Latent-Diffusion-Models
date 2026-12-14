<div align="center">

# ?? How to Run This Project

*Environment setup, weights, inference, training, and troubleshooting.*

[![Back to README](https://img.shields.io/badge/?_Back-README-1f6feb?style=flat-square)](../README.md)
[![Theory](https://img.shields.io/badge/Docs-Theory-6e7681?style=flat-square)](THEORY.md)
[![Architecture](https://img.shields.io/badge/Docs-Architecture-6e7681?style=flat-square)](ARCHITECTURE.md)
[![Code Map](https://img.shields.io/badge/Docs-Code_Map-6e7681?style=flat-square)](CODE_MAP.md)

</div>

---

## Project context

This guide covers environment setup, downloading weights, inference, and training for the `latent-diffusion` codebase.

> The original code targets **Linux + NVIDIA GPU**, with pinned old versions (`Python 3.8.5`, `PyTorch 1.7.0`, `CUDA 11.0`, `PyTorch-Lightning 1.4.2`). Use **WSL2** (recommended) or a Linux machine.

### File structure (what you run)

```text
latent-diffusion/
??? main.py                       # training / testing entry point
??? environment.yaml              # pinned conda environment
??? configs/                      # model configs (autoencoder + latent-diffusion)
??? scripts/
?   ??? download_models.sh        # download pretrained LDM checkpoints
?   ??? download_first_stages.sh  # download pretrained autoencoders
?   ??? txt2img.py                # text-to-image sampling
?   ??? inpaint.py                # inpainting
?   ??? sample_diffusion.py       # unconditional/class-conditional sampling
?   ??? knn2img.py                # retrieval-augmented generation
??? models/ldm/                   # downloaded checkpoints go here
??? data/                         # example inputs / datasets
```

### Step-by-step: how to run (quick path)

1. **Clone** the repo and enter it.
2. **Create the environment**: `conda env create -f environment.yaml && conda activate ldm`.
3. **Download weights**: `bash scripts/download_models.sh` (and first-stage models if needed).
4. **Run inference**: e.g. `python scripts/txt2img.py --prompt "..." --ddim_steps 50 --scale 5.0`.
5. **(Optional) Train**: run stage-1 autoencoder, then stage-2 LDM with `main.py -t --base <config>.yaml`.
6. **Check outputs**: samples/logs are written under `outputs/` or `logs/`.

### How it works when you run it

- **Inference** loads a config + checkpoint, encodes the condition (e.g. text prompt), samples a latent with DDIM/PLMS, then decodes it to an image.
- **Training** uses PyTorch Lightning (`main.py`) to optimize the autoencoder (stage 1) or the latent denoiser (stage 2).

---

## 0. Hardware and software requirements

| Requirement | Notes |
|-------------|-------|
| NVIDIA GPU | Strongly recommended. 8 GB+ VRAM for inference; more for training. |
| CUDA 11.0 | Pinned by `environment.yaml`; adapt if using a newer driver. |
| conda / Miniconda | Required for the pinned environment. |
| ~25 GB disk | Checkpoints (text model alone is 5.7 GB) + datasets. |

No GPU? You can still read the code, but sampling on CPU is extremely slow. Consider using
Hugging Face `diffusers` for a lightweight inference path (see the end of this document).

---

## 1. Get the code

```bash
git clone https://github.com/<your-user>/High-Resolution-Image-Synthesis-with-Latent-Diffusion-Models.git
cd High-Resolution-Image-Synthesis-with-Latent-Diffusion-Models
```

---

## 2. Create the environment (recommended: WSL2 / Linux)

### Option A — conda (matches the paper)

```bash
conda env create -f environment.yaml
conda activate ldm
```

The `pip` section also installs:
- `taming-transformers` (VQGAN components)
- OpenAI `CLIP`
- the repo itself (`-e .`)

### Option B — manual environment if the YAML fails

```bash
conda create -n ldm python=3.8 -y
conda activate ldm
pip install torch==1.13.1 torchvision==0.14.1 --index-url https://download.pytorch.org/whl/cu117
pip install pytorch-lightning==1.4.2 omegaconf==2.1.1 einops==0.3.0 \
            albumentations==0.4.3 opencv-python==4.1.2.30 pudb==2019.2 \
            imageio==2.9.0 imageio-ffmpeg==0.4.2 test-tube>=0.7.5 \
            streamlit>=0.73.1 torch-fidelity==0.3.0 transformers==4.3.1
pip install git+https://github.com/CompVis/taming-transformers.git@master
pip install git+https://github.com/openai/CLIP.git
pip install -e .
```

> Keep `pytorch-lightning==1.4.2`. `main.py` uses APIs removed in later versions
> (`Trainer.add_argparse_args`, `rank_zero_only` from `pytorch_lightning.utilities.distributed`).

---

## 3. Download pretrained weights

```bash
# All LDMs into models/ldm/<model_spec>/
bash scripts/download_models.sh

# Optional: pretrained autoencoders into models/first_stage_models/<model_spec>/
bash scripts/download_first_stages.sh
```

If you are on native Windows without bash, download with `curl` or PowerShell instead. For example,
the text-to-image model:

```powershell
New-Item -ItemType Directory -Force models\ldm\text2img-large | Out-Null
curl -L -o models\ldm\text2img-large\model.ckpt `
  https://ommer-lab.com/files/latent-diffusion/nitro/txt2img-f8-large/model.ckpt
```

The full list of checkpoints and download URLs is in
[`docs/ORIGINAL_README.md`](ORIGINAL_README.md) (Model Zoo section).

---

## 4. Run inference

### 4.1 Text-to-image

```bash
python scripts/txt2img.py \
  --prompt "a virus monster is playing guitar, oil on canvas" \
  --ddim_eta 0.0 --n_samples 4 --n_iter 4 --scale 5.0 --ddim_steps 50
```

Outputs go to `outputs/txt2img-samples/`.

| Flag | Meaning | Effect |
|------|---------|--------|
| `--prompt` | Text prompt | What to generate |
| `--scale` | Classifier-free guidance | Higher = closer to prompt, less diversity |
| `--ddim_steps` | Sampler steps | Higher = better quality, slower; >250 diminishing |
| `--ddim_eta` | DDIM stochasticity | `0.0` = deterministic/fast |
| `--plms` | Use PLMS sampler | Faster for low step counts |
| `--n_samples` | Images per iteration | Batch size |
| `--n_iter` | Iterations | Total images = `n_samples × n_iter` |
| `--H`, `--W` | Pixel size | Latent = `H/8 × W/8` |

**Beyond 256²** (convolutional rollout):

```bash
python scripts/txt2img.py \
  --prompt "a sunset behind a mountain range, vector image" \
  --ddim_eta 1.0 --n_samples 1 --n_iter 1 --H 384 --W 1024 --scale 5.0
```

### 4.2 Inpainting

```bash
python scripts/inpaint.py --indir data/inpainting_examples/ --outdir outputs/inpainting_results
```

`--indir` must contain `*.png` images and `<image_name>_mask.png` masks. Examples are provided in
`data/inpainting_examples/`.

### 4.3 Unconditional generation (LSUN / FFHQ / CelebA-HQ)

```bash
CUDA_VISIBLE_DEVICES=0 python scripts/sample_diffusion.py \
  -r models/ldm/<model_spec>/model.ckpt \
  -l outputs -n 8 --batch_size 4 -c 200 -e 1.0
```

| Flag | Meaning |
|------|---------|
| `-r` | Resume / checkpoint path |
| `-l` | Output log directory |
| `-n` | Number of samples |
| `--batch_size` | Batch size |
| `-c` | DDIM steps |
| `-e` | Eta (stochasticity) |

### 4.4 Retrieval-augmented text-to-image (RDM)

```bash
# extra deps
pip install transformers==4.19.2 scann kornia==0.6.4 torchmetrics==0.6.0
pip install git+https://github.com/arogozhnikov/einops.git

# weights + databases (see ORIGINAL_README for URLs)
mkdir -p models/rdm/rdm768x768
# download model.ckpt into that folder

python scripts/knn2img.py --prompt "a happy bear reading a newspaper, oil on canvas"
python scripts/knn2img.py --prompt "a happy pineapple" --use_neighbors --knn 5
```

### 4.5 Class-conditional ImageNet

Use the provided notebook:

```bash
jupyter notebook scripts/latent_imagenet_diffusion.ipynb
```

---

## 5. Train your own LDM

Training writes logs and checkpoints to `logs/<timestamp>_<config>/`.

### 5.1 Prepare data

- **LSUN** — download per the original README; filenames at `https://ommer-lab.com/files/lsun.zip`.
- **CelebA-HQ / FFHQ** — follow the `taming-transformers` instructions.
- **ImageNet** — downloaded/prepared automatically on first use (large; see original README).

### 5.2 Stage 1 — train the autoencoder

```bash
CUDA_VISIBLE_DEVICES=0 python main.py \
  --base configs/autoencoder/autoencoder_kl_8x8x64.yaml -t --gpus 0,
```

Other configs: `autoencoder_kl_16x16x16`, `autoencoder_kl_32x32x4`, `autoencoder_kl_64x64x3`.

### 5.3 Stage 2 — train the LDM

```bash
CUDA_VISIBLE_DEVICES=0 python main.py \
  --base configs/latent-diffusion/lsun_bedrooms-ldm-vq-4.yaml -t --gpus 0,
```

Other configs: `celebahq-ldm-vq-4`, `ffhq-ldm-vq-4`, `lsun_churches-ldm-kl-8`,
`cin-ldm-vq-f8`, `cin256-v2`, `txt2img-1p4B-eval`.

### 5.4 Override config values from the CLI

```bash
python main.py --base configs/latent-diffusion/...yaml -t --gpus 0, \
  model.params.unet_config.params.model_channels=256 \
  data.params.batch_size=4
```

---

## 6. Windows notes

The repository was written for Linux. Known issues on **native Windows**:

1. **`signal.SIGUSR1` in `main.py`** does not exist on Windows → training crashes.
2. **`scripts/*.sh`** are bash scripts → use Git Bash or WSL.
3. **Old PyTorch wheels** (`torch 1.7.0 + cu110`) may not support your GPU/driver.
4. Path separators and `os.rename` assumptions can break.

**Recommendation:** use **WSL2** (Ubuntu) and follow the Linux steps exactly:

```powershell
wsl --install -d Ubuntu
```

Then inside WSL: install Miniconda, clone the repo into the Linux filesystem (not `/mnt/c`), and run
the commands above.

---

## 7. Troubleshooting

| Symptom | Likely cause / fix |
|---------|--------------------|
| `ModuleNotFoundError: pytorch_lightning.utilities.distributed` | You installed a newer Lightning. Use `pytorch-lightning==1.4.2`. |
| `AttributeError: 'Trainer' has no attribute 'add_argparse_args'` | Same — Lightning too new. |
| `KeyError` / shape mismatch loading checkpoint | Wrong config for the checkpoint, or `scale_factor` mismatch. |
| CUDA out of memory | Lower `--batch_size` / `--n_samples`, or use `--H/--W 256`. |
| Sampling is extremely slow | No GPU detected; check `torch.cuda.is_available()`. |
| `bash: scripts/download_models.sh: No such file` | You are in the wrong directory; `cd` to the repo root. |
| Blank / black images | Guidance `--scale` too high or too few steps; try `--scale 5 --ddim_steps 50`. |

Verify the environment:

```bash
python -c "import torch, pytorch_lightning as pl; print(torch.__version__, torch.cuda.is_available(), pl.__version__)"
```

---

## 8. Lightweight alternative: Hugging Face `diffusers`

If the pinned environment is difficult, `diffusers` provides modern LDM/Stable Diffusion inference:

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

image = pipe("a virus monster playing guitar, oil on canvas").images[0]
image.save("out.png")
```

This is the same latent-diffusion theory, packaged with a modern, maintained runtime.
