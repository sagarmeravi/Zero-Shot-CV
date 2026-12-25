# Shelf Zero-Shot Detector

Find a product in a shelf photo with no training. Give a product photo or a product name. The app returns the shelf photo with a box around each match.

## What it does

1. You upload an optional product photo and a shelf photo, or you type a product name.
2. A vision-language model names the product from the photo (for example "Coca-Cola 2 litre bottle").
3. An open-vocabulary detector (OWLv2) finds the product in the shelf image.
4. The browser draws boxes on the shelf image. You can change the match threshold live and download the result as a PNG.

See `ARCHITECTURE.md` for the full design.

## Requirements

- macOS with Apple Silicon (uses the Metal GPU through MPS), an NVIDIA GPU, or a CPU. CPU is much slower.
- Python 3.14 virtual environment in `.venv/`.
- About 8 GB of disk for cached model weights, and about 8 GB of RAM.
- The first start downloads the models from Hugging Face (about 7.5 GB for the product model).

## Install

```bash
cd "/Users/sagar/Documents/Zero Shot"
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

## Run

```bash
.venv/bin/python app.py
```

Then open <http://127.0.0.1:8000>.

The server loads the models at start. This takes about 40 seconds on a cold start. The page shows the model status and waits until the models are ready. The server listens on `127.0.0.1` only.

## How to use

1. **Product image** (optional): drop a photo of the product. The app names it and fills the product name field.
2. **Product name**: edit the name if it is wrong, or type one yourself. A typed name wins over the photo.
3. **Shelf image**: drop the shelf photo where the app must find the product.
4. **Match threshold**: the default is Balanced (0.28). Use Loose (0.15) for faint products and Strict (0.45) for dense shelves. Changes apply at once with no new model run.
5. Click **Detect products in shelf**. Use **Download image** to save the annotated PNG.

## API

| Method | Path | Use |
| --- | --- | --- |
| `GET` | `/api/health` | Model status: `ready`, `detail`, `device`, `product_model` |
| `POST` | `/api/analyze` | Form field `product` (file) → short product name `{caption, label}` |
| `POST` | `/api/detect` | Form fields `shelf` (file, required), `product` (file, optional), `prompt` (text, optional), `threshold` (float, default 0.28) → boxes and scores |

Example:

```bash
curl -F "shelf=@shelf.jpg" -F "prompt=Nutella jar" -F "threshold=0.28" \
  http://127.0.0.1:8000/api/detect
```

Upload limit: 25 MB per image. Supported formats: any image that Pillow can read (JPG, PNG, WebP). Phone photos are rotated correctly from EXIF data.

## Models

| Model | Use |
| --- | --- |
| `Qwen/Qwen2.5-VL-3B-Instruct` | Names the product from the product photo |
| `Salesforce/blip-image-captioning-base` | Fallback namer if Qwen2.5-VL cannot load |
| `google/owlv2-base-patch16-ensemble` | Finds the product in the shelf image from a text prompt |

## Settings

All environment variables are optional.

| Variable | Default | Effect |
| --- | --- | --- |
| `ZS_DETECTOR_MODEL` | `google/owlv2-base-patch16-ensemble` | Detector model ID |
| `ZS_PRODUCT_MODEL` | `Qwen/Qwen2.5-VL-3B-Instruct` | Product naming model ID |
| `ZS_CAPTION_MODEL` | `Salesforce/blip-image-captioning-base` | Fallback caption model ID |
| `ZS_DEVICE` | auto (`mps` → `cuda` → `cpu`) | Force the torch device |

## Project files

```
Zero Shot/
├── app.py              FastAPI server and upload checks
├── detector.py         Model loading, product naming, detection, NMS
├── requirements.txt    Python packages
├── ARCHITECTURE.md     Full design and data flow
├── README.md           This file
└── static/
    ├── index.html      Page
    ├── styles.css      Style
    └── app.js          Browser logic
```

## Privacy

- The server binds to `127.0.0.1` and does not accept network connections.
- Images are processed in memory and never written to disk.
- The app writes only the PNG you download and the model cache on first start.
- There are no analytics and no external calls at run time.

## Known limits

- The detector sees only the text prompt, not the product photo. If the name is wrong, edit it.
- Dense shelves can give weak boxes on look-alike packages from other brands. Raise the threshold.
- The product photo must show the same package type as the shelf item. A photo of a tube may not find a box.
- Detection speed is about 0.5 s per shelf photo on an Apple M4 with MPS. CPU is much slower.
