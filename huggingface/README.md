---
license: mit
library_name: pytorch
datasets:
  - ILSVRC/imagenet-1k
tags:
  - image-generation
  - class-conditional-image-generation
  - one-step-generation
  - meanflow
  - duoflow
  - imagenet
  - eccv-2026
---

# DuoFlow: One-Step Image Generation

**[GitHub: zengarden/DuoFlow](https://github.com/zengarden/DuoFlow)** · [ECCV 2026](https://eccv.ecva.net/virtual/2026/poster/4139) · [Paper (PDF)](https://media.eventhosts.cc/Conferences/ECCV2026/pdfs/4636.pdf) · [Generate an image](#generate-your-first-image) · [Evaluation](https://github.com/zengarden/DuoFlow#evaluation) · [Training](https://github.com/zengarden/DuoFlow#training)

**Official PyTorch checkpoints for DuoFlow (ECCV 2026).** Pick an ImageNet class and a random seed to generate a **256 × 256 image in one step**. A single forward pass through DuoFlow turns noise into an image latent, which a VAE decodes into pixels.

On ImageNet, SiT-XL/2 reaches **2.48 FID at one function evaluation (1 NFE)**. By removing Jacobian-vector products from training, DuoFlow trains **2.54× faster** than the matched MeanFlow baseline.

[![One-step ImageNet samples from DuoFlow, including a peacock, a penguin, a cheetah and a coral reef](https://raw.githubusercontent.com/zengarden/DuoFlow/main/assets/duoflow_teaser.png)](https://github.com/zengarden/DuoFlow#results)

## Choose a checkpoint

| Model | Best for | Download | FID ↓ (1 NFE) |
| --- | --- | ---: | ---: |
| **SiT-B/4** | First samples and smaller downloads | [525 MB](https://huggingface.co/zengarden/DuoFlow/resolve/main/sit-b4/model.safetensors) | ≈ 9.2 |
| **SiT-XL/2** | Highest image quality | [2.71 GB](https://huggingface.co/zengarden/DuoFlow/resolve/main/sit-xl2/model.safetensors) | 2.48 |

Both models were trained from scratch on ImageNet-1K. They take **class IDs (0–999), not text prompts**. Each `.safetensors` file contains the exponential moving average (EMA) weights for the [SiT backbone](https://github.com/zengarden/DuoFlow/blob/main/tiny_meanflow/sit.py), not a standalone Diffusers pipeline.

## Generate your first image

![SiT-B/4 samples with seed 42: peacock, golden retriever, giant panda and mountain landscape](./sit-b4-seed42.jpg)

*SiT-B/4, seed `42`. Only the class ID changes: `84` (peacock), `207` (golden retriever), `388` (giant panda), `970` (alp).*

Start with the [official code](https://github.com/zengarden/DuoFlow) and [uv](https://docs.astral.sh/uv/getting-started/installation/). This example runs on a CUDA GPU or CPU and downloads both SiT-B/4 and the [VAE](https://huggingface.co/stabilityai/sd-vae-ft-ema) automatically. No ImageNet data or FID statistics are needed.

```bash
git clone https://github.com/zengarden/DuoFlow.git
cd DuoFlow
make install
source .venv/bin/activate
```

Run this from the repository root to save a peacock sample as **`duoflow.png`**:

```bash
python - <<'PY'
import torch
from diffusers import AutoencoderKL
from huggingface_hub import hf_hub_download
from safetensors.torch import load_file
from torchvision.utils import save_image
from tiny_meanflow.sit import SiT_models

name, folder = "SiT-B/4", "sit-b4"
class_id = 84  # peacock
device = "cuda" if torch.cuda.is_available() else "cpu"

path = hf_hub_download("zengarden/DuoFlow", f"{folder}/model.safetensors")
model = SiT_models[name](use_cfg=True, fused_attn=True, qk_norm=False)
model.load_state_dict(load_file(path))
model.to(device).eval()
vae = AutoencoderKL.from_pretrained("stabilityai/sd-vae-ft-ema").to(device).eval()

with torch.inference_mode():
    torch.manual_seed(42)
    z = torch.randn(1, 4, 32, 32).to(device)
    y = torch.tensor([class_id], device=device)
    t = torch.ones(1, device=device)
    latent = z - model(z, r=torch.zeros_like(t), t=t, y=y)
    # Match the latent scale used by the DuoFlow evaluator.
    image = vae.decode(latent / 0.18125).sample
    save_image((image + 1) / 2, "duoflow.png")
PY
```

- **Change the subject:** set `class_id` to a different [ImageNet class](https://raw.githubusercontent.com/pytorch/hub/master/imagenet_classes.txt) (the first line is ID `0`).
- **Get a different sample:** change the seed in `torch.manual_seed(42)`.
- **Switch to XL/2:** replace the `name, folder` line with `name, folder = "SiT-XL/2", "sit-xl2"`.

## Reproduce the results

For a full FID run, [download the reference statistics](https://github.com/zengarden/DuoFlow#environment) and follow the [two-GPU evaluation commands](https://github.com/zengarden/DuoFlow#evaluation). Expect approximately **9.2 FID** for B/4 or **2.5 FID** for XL/2. The evaluator loads these paths directly:

| `module_cfg.name` | `module_cfg.ckpt_path` |
| --- | --- |
| `SiT-B/4` | `hf://zengarden/DuoFlow/sit-b4/model.safetensors` |
| `SiT-XL/2` | `hf://zengarden/DuoFlow/sit-xl2/model.safetensors` |

## What changes in training?

MeanFlow training uses Jacobian-vector products (JVPs) to compute a directional derivative. [DuoFlow’s loss](https://github.com/zengarden/DuoFlow/blob/main/duoflow/duoflow_b4_1024b_exp.py) replaces the JVP with a finite difference: it takes a small step forward or backward along the trajectory and evaluates the model once more. The model predicts both mean and instantaneous velocities at the same noisy point.

In the [matched SiT-XL/2 experiment](https://github.com/zengarden/DuoFlow#results) on 8 NVIDIA H800 GPUs, DuoFlow cut training time per iteration from **0.89 s to 0.35 s** (2.54× faster) and peak memory from **97 GB to 73 GB**. Both DuoFlow and the MeanFlow baseline sample in one step.

## Citation

[**DuoFlow: JVP-Free Finite-Difference Mean Flows for One-Step Image Generation**](https://eccv.ecva.net/virtual/2026/poster/4139)

Zeming Li, Xiangyu Zhang, Ping Tan, Heung-Yeung Shum · ECCV 2026

```bibtex
@inproceedings{Li2026DuoFlow,
  author    = {Li, Zeming and Zhang, Xiangyu and Tan, Ping and Shum, Heung-Yeung},
  title     = {DuoFlow: JVP-Free Finite-Difference Mean Flows for One-Step Image Generation},
  booktitle = {European Conference on Computer Vision (ECCV)},
  year      = {2026}
}
```
