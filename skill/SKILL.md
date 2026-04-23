---
name: paintclaw
description: Use this skill when the user mentions PaintClaw, image generation via PaintClaw server, batch vocab card image generation, image collage creation, or model comparison between Z-Image-Turbo and ERNIE-Image-Turbo. Triggers on phrases like "generate images", "batch generate vocab cards", "make a collage", "compare models", "paintclaw", "paintclaw_batch", "paintclaw_client", "paintclaw_collage", "paintclaw_compare". Also trigger when the user wants to deploy or configure the PaintClaw image generation server, manage GPU assignment, or troubleshoot image generation issues.
---

# PaintClaw Skill

PaintClaw is an OpenAI-compatible image generation gateway supporting Z-Image-Turbo and ERNIE-Image-Turbo. This skill covers all client-side CLI tool usage.

## Server Info

- Default URL: `http://<server-ip>:8787`
- API endpoint: `POST /v1/images/generations`
- Health check: `GET /healthz`
- Model list: `GET /v1/models`
- Available models: `zimage-turbo`, `ernie-image-turbo`, `zimage-turbo-fal`

## Client Scripts

All scripts are in the `scripts/` directory of the PaintClaw project. They require `httpx` and `pillow`.

---

### 1. paintclaw_client.py — Single Image

Generate one image and save to disk.

```bash
python scripts/paintclaw_client.py "<prompt>" \
    --url http://<server>:8787 \
    --model <model-id> \
    --size 1024x1024 \
    --seed 42 \
    --out output.png
```

**Key flags:**
- `--model`: `zimage-turbo` (default) or `ernie-image-turbo`
- `--size`: WxH (default `1024x1024`)
- `--seed`: reproducible output
- `--out`: output filename (default `paintclaw_out.png`)
- `--health`: health check and exit
- `--list-models`: list available models and exit
- `-v`: verbose, print full response JSON

---

### 2. paintclaw_batch.py — Batch from JSON

Batch generate images from a JSON file. Each entry needs `word`, `sentence`, `prompt`.

**Input JSON format:**
```json
[
  {"word": "apple", "sentence": "I eat an apple.", "prompt": "生成一个图..."},
  {"word": "cat",   "sentence": "I have a cat.",   "prompt": "生成一个图..."}
]
```

**Basic usage:**
```bash
python scripts/paintclaw_batch.py <input.json> \
    --url http://<server>:8787 \
    --model <model-id> \
    --out-dir <output-directory>
```

**Key flags:**
- `--model`: `zimage-turbo` (default) or `ernie-image-turbo`
- `--out-dir`: output directory (default `out`)
- `--force`: overwrite existing files (default: skip existing = resume)
- `--limit N`: only process first N entries (dry run)
- `--seed`: fixed seed for all images
- `--retry N`: retry count on failure (default 2)

**Loop multiple JSON files:**
```bash
for letter in {a..z}; do
  python scripts/paintclaw_batch.py \
    --url http://<server>:8787 \
    --model zimage-turbo \
    /path/to/level2_vocab_${letter}_prompts.json \
    --out-dir out_${letter}
done
```

**Two models side by side:**
```bash
for letter in {a..z}; do
  python scripts/paintclaw_batch.py \
    --url http://<server>:8787 --model zimage-turbo \
    /path/to/vocab_${letter}.json --out-dir out_zimage_${letter}

  python scripts/paintclaw_batch.py \
    --url http://<server>:8787 --model ernie-image-turbo \
    /path/to/vocab_${letter}.json --out-dir out_ernie_${letter}
done
```

**Output naming:** Images are named by the `word` field: `apple.png`, `a_an.png` (slashes become underscores).

---

### 3. paintclaw_collage.py — Manual Collage

Pick specific images and arrange into a grid.

```bash
python scripts/paintclaw_collage.py <images-or-dirs> \
    --grid <COLSxROWS> \
    --tile <px> --gap <px> --radius <px> \
    --bg <color> --caption "<text>" \
    --out <output.png>
```

**Key flags:**
- `--grid`: COLSxROWS (default `2x2`). Common: `2x2`, `3x3`, `4x4`, `3x1` (horizontal banner)
- `--tile`: cell size in pixels (default 512)
- `--gap`: gap between tiles (default 8)
- `--radius`: rounded corners (default 0)
- `--bg`: background color — `white`, `black`, `transparent`, `#RRGGBB`
- `--caption`: text below the grid
- `--shuffle`: randomize image order
- `--seed`: reproducible shuffle

**Recommended grid sizes by use case:**
- Social media ad: `2x2` at 600px tiles
- Brand wall: `4x4` at 400px tiles
- YouTube banner: `3x1` at 1024px tiles
- Story ad: `1x2` at 1080px tiles

---

### 4. paintclaw_collage_all.py — Auto Batch Collage

Randomly group ALL images into pages of N-per-collage.

```bash
python scripts/paintclaw_collage_all.py <dirs> \
    --grid <COLSxROWS> \
    --seed <N> \
    --caption "Pack {i}/{n}" \
    --leftover <drop|keep|pad> \
    --out-dir <dir> --prefix <name>
```

**Key flags:**
- `--leftover`: how to handle partial last group:
  - `drop` (default): discard remainder
  - `keep`: emit with empty cells
  - `pad`: recycle earlier images to fill
- `--caption`: template with `{i}` (index) and `{n}` (total)
- `--prefix`: filename prefix (default `collage` → `collage_001.png`)

---

### 5. paintclaw_compare.py — Model Comparison

Side-by-side comparison between two models' outputs.

```bash
python scripts/paintclaw_compare.py <dir_a> <dir_b> \
    --label-a "Z-Image-Turbo" --label-b "ERNIE-Image-Turbo" \
    --rows-per-page 4 \
    --tile 512 \
    --out-dir comparison/
```

**Key flags:**
- `--label-a` / `--label-b`: model display names in the image header
- `--rows-per-page N`: split strip into pages of N rows (default: all in one)
- `--limit N`: only compare first N pairs
- `--no-strip`: skip comparison strip, only overview grids
- `--no-grid`: skip overview grids, only comparison strip

**Output files:**
- `compare_strip.png` (or `compare_strip_1.png` ... with `--rows-per-page`)
- `compare_grid_a.png` — model A overview
- `compare_grid_b.png` — model B overview

**Prerequisite:** Both directories must have images with matching filenames (e.g. both have `apple.png`).

---

## Server Deployment Quick Reference

### Install
```bash
cd ~/paintclaw && bash install.sh
```

### Key .env settings
```bash
PAINTCLAW_ZIMAGE_REPO=/path/to/Z-Image-Turbo
PAINTCLAW_ZIMAGE_DEVICE=cuda:0
PAINTCLAW_ERNIE_REPO=/path/to/ERNIE-Image-Turbo
PAINTCLAW_ERNIE_DEVICE=cuda:1
```

### Start / Stop
```bash
# start (screen)
screen -dmS paintclaw bash -c 'cd ~/paintclaw && source .venv/bin/activate && uvicorn paintclaw.main:app --host 0.0.0.0 --port 8787 2>&1 | tee -a paintclaw.log'

# stop
screen -X -S paintclaw quit

# view logs
screen -r paintclaw          # Ctrl-a d to detach
tail -f ~/paintclaw/paintclaw.log
```

### Troubleshooting
- `CUDA out of memory` → set `CPU_OFFLOAD=true` or check device assignment
- `ImportError: ZImagePipeline` → `uv pip install -U "git+https://github.com/huggingface/diffusers"`
- ERNIE on wrong GPU → ensure `enable_model_cpu_offload(gpu_id=N)` matches device
- Offline mode → set `HF_HUB_OFFLINE=1` and `TRANSFORMERS_OFFLINE=1`
