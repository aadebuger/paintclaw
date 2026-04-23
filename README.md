# PaintClaw

OpenAI-compatible image generation gateway, built around **Z-Image-Turbo** and **ERNIE-Image-Turbo** as local backends, with pluggable remote providers (fal.ai) for fallback.

Part of the Claw agent ecosystem — pairs with VoiceClaw (audio) and OpenClaw (gateway).

## Features

- **Single schema, many backends.** Clients talk `POST /v1/images/generations` in OpenAI's shape. A `Provider` abstraction routes to the right backend by `model` id.
- **Multi-model.** Z-Image-Turbo (8-step, CFG-free, sub-second on H800) and ERNIE-Image-Turbo (8-step, prompt enhancer built-in) run side by side on separate GPUs.
- **Multi-GPU.** Each model can be pinned to its own GPU via `.env` config. CPU offload respects the assigned device.
- **Drop-in for ClawKit / OpenAI SDK.** Response shape is OpenAI-compatible — any existing image client works unchanged.
- **Batch client tools.** JSON-driven batch generation, collage assembly, model comparison — all included as CLI scripts.

## Architecture

```
                    ┌─ zimage_local  (cuda:0)  ← model="zimage-turbo"
Client ──▶ FastAPI ─┤
  POST /v1/images   ├─ ernie_local  (cuda:1)  ← model="ernie-image-turbo"
                    │
                    └─ fal (remote)            ← model="zimage-turbo-fal"
```

## Quick Start

### Prerequisites

- Python ≥ 3.10
- NVIDIA GPU with 16G+ VRAM per model
- CUDA 12.x driver

### One-Shot Install (Ubuntu/Debian)

```bash
scp -r paintclaw/ your-server:~/paintclaw
ssh your-server
cd ~/paintclaw
bash install.sh
```

The installer will:
1. Install `uv` (if needed) and `tmux` (if needed)
2. Create venv + install PyTorch (cu124), diffusers (from source), and PaintClaw
3. Generate `.env` from template
4. Optionally pre-download model weights (~12GB per model)
5. Launch uvicorn in a tmux session

### Manual Install

```bash
cd paintclaw
uv venv && source .venv/bin/activate
uv pip install torch --index-url https://download.pytorch.org/whl/cu124
uv pip install -e .
uv pip install "git+https://github.com/huggingface/diffusers"
cp .env.example .env
# edit .env
uvicorn paintclaw.main:app --host 0.0.0.0 --port 8787
```

### Run as Background Service

**tmux:**
```bash
tmux new-session -d -s paintclaw -c ~/paintclaw \
  "source .venv/bin/activate && uvicorn paintclaw.main:app --host 0.0.0.0 --port 8787 2>&1 | tee -a paintclaw.log"
```

**screen:**
```bash
screen -dmS paintclaw bash -c \
  'cd ~/paintclaw && source .venv/bin/activate && uvicorn paintclaw.main:app --host 0.0.0.0 --port 8787 2>&1 | tee -a paintclaw.log'
```

**Session management:**

| Action | tmux | screen |
|---|---|---|
| Attach (view logs) | `tmux attach -t paintclaw` | `screen -r paintclaw` |
| Detach (keep running) | `Ctrl-b` then `d` | `Ctrl-a` then `d` |
| Kill (stop server) | `tmux kill-session -t paintclaw` | `screen -X -S paintclaw quit` |
| Scroll logs | `Ctrl-b [` then arrows, `q` to exit | `Ctrl-a [` then arrows, `Esc` to exit |

## Server Configuration

All config via `.env` (or environment variables). Copy `.env.example` and edit.

### Core

```bash
PAINTCLAW_HOST=0.0.0.0
PAINTCLAW_PORT=8787
PAINTCLAW_API_KEY=              # leave empty = no auth
```

### Z-Image-Turbo

```bash
PAINTCLAW_ZIMAGE_REPO=/path/to/Z-Image-Turbo   # HF repo id or local path
PAINTCLAW_ZIMAGE_DEVICE=cuda:0
PAINTCLAW_ZIMAGE_DTYPE=bfloat16
PAINTCLAW_ZIMAGE_ATTENTION=sdpa                 # sdpa | flash | _flash_3
PAINTCLAW_ZIMAGE_CPU_OFFLOAD=false
PAINTCLAW_ZIMAGE_STEPS=9                        # 9 = 8 DiT forwards
```

### ERNIE-Image-Turbo

```bash
PAINTCLAW_ERNIE_REPO=/path/to/ERNIE-Image-Turbo  # leave empty to disable
PAINTCLAW_ERNIE_DEVICE=cuda:1
PAINTCLAW_ERNIE_DTYPE=bfloat16
PAINTCLAW_ERNIE_CPU_OFFLOAD=true
PAINTCLAW_ERNIE_STEPS=8
PAINTCLAW_ERNIE_GUIDANCE_SCALE=1.0
PAINTCLAW_ERNIE_USE_PE=true                       # prompt enhancer
```

### fal.ai Fallback

```bash
FAL_KEY=                        # leave empty to disable
FAL_MODEL_SLUG=fal-ai/z-image-turbo
```

### Multi-GPU Layout Examples

Two 24G cards, both models fully loaded:
```bash
PAINTCLAW_ZIMAGE_DEVICE=cuda:0
PAINTCLAW_ZIMAGE_CPU_OFFLOAD=false
PAINTCLAW_ERNIE_DEVICE=cuda:1
PAINTCLAW_ERNIE_CPU_OFFLOAD=false
```

Single 24G card, one loaded + one offloaded:
```bash
PAINTCLAW_ZIMAGE_DEVICE=cuda:0
PAINTCLAW_ZIMAGE_CPU_OFFLOAD=false
PAINTCLAW_ERNIE_DEVICE=cuda:0
PAINTCLAW_ERNIE_CPU_OFFLOAD=true
```

### Offline Mode (Pre-Downloaded Weights)

Point `REPO` to the directory containing `model_index.json`:
```bash
PAINTCLAW_ZIMAGE_REPO=/mnt/models/Z-Image-Turbo
HF_HUB_OFFLINE=1
TRANSFORMERS_OFFLINE=1
```

## API Reference

### `POST /v1/images/generations`

**Request:**
```json
{
  "model": "zimage-turbo",
  "prompt": "a red panda reading a book on a rainy Shanghai balcony",
  "n": 1,
  "size": "1024x1024",
  "response_format": "b64_json",
  "seed": 42,
  "steps": 9
}
```

| Field | Required | Default | Notes |
|---|---|---|---|
| `model` | no | `zimage-turbo` | `zimage-turbo` / `ernie-image-turbo` / `zimage-turbo-fal` |
| `prompt` | **yes** | — | Chinese and English supported |
| `n` | no | 1 | 1-4 images per request |
| `size` | no | `1024x1024` | WxH, auto-aligned to 8px |
| `seed` | no | random | RNG seed for reproducibility |
| `steps` | no | model default | Inference steps override |
| `negative_prompt` | no | null | Z-Image only |
| `extra` | no | `{}` | e.g. `{"use_pe": false}` for ERNIE |

**Response:**
```json
{
  "created": 1760000000,
  "data": [{ "b64_json": "iVBORw0KGgo..." }],
  "model": "zimage-turbo",
  "provider": "zimage_local"
}
```

### `GET /v1/models`

List registered models and their providers.

### `GET /healthz`

Liveness probe. Returns `{"status": "ok", "providers": [...], "models": [...]}`.

### OpenAI SDK Usage

```python
from openai import OpenAI
client = OpenAI(base_url="http://your-server:8787/v1", api_key="dummy")
img = client.images.generate(model="zimage-turbo", prompt="...", size="1024x1024")
# extension fields via extra_body:
img = client.images.generate(
    model="ernie-image-turbo", prompt="...",
    extra_body={"seed": 42, "steps": 8}
)
```

### Server-Side Log Output

Each request logs model name, size, prompt, and latency:
```
INFO paintclaw.router: [zimage-turbo] generating 1024x1024 n=1 prompt='a red panda reading a book...'
INFO paintclaw.router: [zimage-turbo] done in 1.84s via zimage_local
```

## Client Tools

All scripts in `scripts/`. Dependencies: `pip install httpx pillow`.

### paintclaw_client.py — Single Image

```bash
# generate
python scripts/paintclaw_client.py "a red panda" --url http://server:8787 --model zimage-turbo --out panda.png

# health check / list models
python scripts/paintclaw_client.py --health --url http://server:8787
python scripts/paintclaw_client.py --list-models --url http://server:8787
```

### paintclaw_batch.py — Batch from JSON

Input: `[{"word": "apple", "sentence": "...", "prompt": "..."}, ...]`

```bash
# batch generate
python scripts/paintclaw_batch.py vocab.json --url http://server:8787 --model ernie-image-turbo --out-dir out_ernie_a

# loop a-z
for letter in {a..z}; do
  python scripts/paintclaw_batch.py \
    --url http://server:8787 --model zimage-turbo \
    /path/to/level2_vocab_${letter}_prompts.json \
    --out-dir out_${letter}
done

# resume interrupted batch (skips existing files)
python scripts/paintclaw_batch.py vocab.json --out-dir out_a
```

### paintclaw_collage.py — Manual Collage

```bash
# 2x2 social media ad
python scripts/paintclaw_collage.py img1.png img2.png img3.png img4.png \
    --grid 2x2 --tile 600 --gap 12 --radius 20 --out ad.png

# 4x4 brand wall with caption
python scripts/paintclaw_collage.py out_a/ --grid 4x4 --shuffle --seed 42 \
    --caption "1000+ Vocab Cards" --out brand.png
```

### paintclaw_collage_all.py — Auto Batch Collage

```bash
# group ALL images into 2x2 tiles, output multiple collages
python scripts/paintclaw_collage_all.py out_a out_b out_c --seed 42 --out-dir ads/

# with caption template
python scripts/paintclaw_collage_all.py out_* --grid 4x4 \
    --caption "Pack {i}/{n}" --out-dir packs/
```

### paintclaw_compare.py — Model A vs B Comparison

```bash
# compare (same filenames in both dirs)
python scripts/paintclaw_compare.py out_zimage_a out_ernie_a

# split into pages of 4
python scripts/paintclaw_compare.py out_zimage_a out_ernie_a \
    --rows-per-page 4 --out-dir comparison/
```

Outputs: `compare_strip_*.png` (side-by-side per word) + `compare_grid_a.png` / `compare_grid_b.png` (overview).

## Project Layout

```
paintclaw/
├── README.md
├── pyproject.toml
├── install.sh
├── .env.example
├── paintclaw/                      # server
│   ├── main.py
│   ├── config.py
│   ├── schemas.py
│   ├── router.py
│   ├── utils.py
│   └── providers/
│       ├── __init__.py             # Provider ABC
│       ├── registry.py
│       ├── zimage_local.py
│       ├── ernie_local.py
│       └── fal.py
└── scripts/                        # client CLI tools
    ├── smoke_test.py
    ├── paintclaw_client.py
    ├── paintclaw_batch.py
    ├── paintclaw_collage.py
    ├── paintclaw_collage_all.py
    └── paintclaw_compare.py
```

## Troubleshooting

| Symptom | Fix |
|---|---|
| `ImportError: ZImagePipeline` | `uv pip install -U "git+https://github.com/huggingface/diffusers"` |
| `CUDA out of memory` | Set `CPU_OFFLOAD=true`, or reduce `size` |
| ERNIE OOM on wrong GPU | Ensure `PAINTCLAW_ERNIE_DEVICE=cuda:1` and restart |
| Slow first request | Normal — weights load + CUDA warmup |
| `401 Unauthorized` | `PAINTCLAW_API_KEY` set but request missing `Authorization: Bearer ...` |
| Weight download hangs | `export HF_ENDPOINT=https://hf-mirror.com` |

## License

Apache-2.0
