# Shelf Zero-Shot Detector — Architecture and Flow

This document explains how the application is built and how a request moves through it.

---

## 1. What the application does

You give the application two things:

1. A **product reference** — a photo of a product, or a typed product name.
   Example: a photo of a Coca-Cola 2L bottle, or the text "Coca-Cola bottle".
2. A **shelf image** — the shelf photo where the product must be found.

The application returns the shelf image with a box around each match, a confidence score, and a label.
It also shows the detections in a list and lets you download the annotated image as a PNG file.

### Why it is called "zero-shot"

The object detector (OWLv2) is not trained on your products or your shelves.
It was trained on image–text pairs. It can find any object that you describe with words.
So a new product needs no training and no fine-tuning. The pipeline only needs a **text description** of the product.

The main job of the application is to turn a product photo into a good text description.
It uses a vision-language model for this: a model that looks at an image and answers questions about it in text.

---

## 2. High-level architecture

The system has three layers and two AI models.

```
┌──────────────────────────────────────────────────────────────────────┐
│  WEB BROWSER (the user's computer)                                   │
│                                                                      │
│  static/index.html   page structure (two dropzones, canvas, buttons) │
│  static/styles.css   layout and visual style                         │
│  static/app.js       UI logic: upload, API calls, canvas drawing     │
│                                                                      │
│  No image is processed in the browser. The browser only:             │
│   - previews the files you select                                    │
│   - sends files to the local server                                  │
│   - draws returned boxes on a <canvas>                               │
└───────────────────────────────┬──────────────────────────────────────┘
                                │  HTTP, localhost only
                                │  JSON + multipart form data
                                ▼
┌──────────────────────────────────────────────────────────────────────┐
│  LOCAL SERVER — app.py (FastAPI, uvicorn on 127.0.0.1:8000)          │
│                                                                      │
│  GET  /                → serves static/index.html                    │
│  GET  /static/*        → serves CSS and JS                           │
│  GET  /api/health      → model status                                │
│  POST /api/analyze     → product photo → product name                │
│  POST /api/detect      → shelf + product name → boxes                │
│                                                                      │
│  Upload checks: size limit, image decode, EXIF rotation, RGB convert │
│  Model calls run in worker threads (asyncio.to_thread)               │
└───────────────────────────────┬──────────────────────────────────────┘
                                │  Python function calls
                                ▼
┌──────────────────────────────────────────────────────────────────────┐
│  CORE — detector.py (class ShelfDetector)                            │
│                                                                      │
│  ┌──────────────────────────┐      ┌───────────────────────────────┐   │
│  │ Qwen2.5-VL product model │      │ OWLv2 detection model         │   │
│  │ identify(product photo)  │      │ detect(shelf, text prompts)   │   │
│  │ → brand + product type   │      │ → boxes + confidence scores   │   │
│  └──────────────────────────┘      └───────────────────────────────┘   │
│  BLIP caption model          fallback if Qwen2.5-VL cannot load       │
│                                                                      │
│  name_from_description() VLM answer → short product phrase            │
│  label_from_caption()   BLIP caption → short product name (fallback)  │
│  normalise_brands()     fix common brand spellings                    │
│  build_prompts()        product phrase → OWLv2 prompts                │
│  _nms()                 greedy non-maximum suppression                │
│  ShelfDetector.detect() resize, OWLv2 pass, filter, NMS          │
└───────────────────────────────┬──────────────────────────────────────┘
                                │  PyTorch
                                ▼
┌──────────────────────────────────────────────────────────────────────┐
│  HARDWARE — Apple MPS (Metal GPU), CUDA GPU, or CPU                  │
│  Models are loaded once at server start and kept in memory.          │
│  Weights are cached locally (~/.cache/huggingface/hub).              │
└──────────────────────────────────────────────────────────────────────┘
```

### Models

| Model | Role | Input | Output |
| --- | --- | --- | --- |
| `Qwen/Qwen2.5-VL-3B-Instruct` (Qwen2.5-VL) | Name the product in the photo | Product image + fixed instruction | Short phrase, for example "Coca-Cola 2 litre bottle" or "Nutella hazelnut spread jar" |
| `Salesforce/blip-image-captioning-base` (BLIP) | Fallback product describer, used only when Qwen2.5-VL cannot load | Product image | Short caption, for example "a bottle of soda sitting on the ground" |
| `google/owlv2-base-patch16-ensemble` (OWLv2) | Find objects that match a text description | Shelf image + text prompts | Boxes, confidence scores, matched prompt |

Qwen2.5-VL is a vision-language model. It can read text on a package and recognise many brands, so it returns a useful search phrase for almost any product. The code asks it for a plain 2–6 word phrase: brand + product type.

BLIP is a smaller image captioning model. It describes the scene, but it cannot read brand names well ("a can of soda" for a Red Bull can). It is kept only as a fallback when Qwen2.5-VL is not available.

OWLv2 is an open-vocabulary object detector. It compares image regions with text and returns the regions that match the text.

**Important consequence:** OWLv2 never sees the product photo. It only sees the text prompt.
The product photo affects the result only through the product phrase.
This is why the product name field in the UI is editable. If the recognition is wrong, the user can type the correct name.

### Rejected alternative: image-guided detection

The OWL-ViT and OWLv2 image-guided modes can take a reference image directly. We tested them and rejected them:

- With the raw reference photo, the box covered almost the whole image.
- With a cropped reference, the detector gave many high-score false positives.

The image → text → detection path gave cleaner and more predictable results.

---

## 3. Project structure

```
Zero Shot/
├── app.py              FastAPI server, HTTP endpoints, upload validation
├── detector.py         Model loading, product naming (Qwen2.5-VL + BLIP fallback), label cleaning, detection, NMS
├── requirements.txt    Python dependencies
├── ARCHITECTURE.md     This document
├── .gitignore          Ignores .venv/, __pycache__/, *.pyc, .DS_Store, *.log
├── .venv/              Python 3.14 virtual environment (not part of the source)
└── static/
    ├── index.html      Single page
    ├── styles.css      Styles
    └── app.js          Browser logic
```

### Dependencies (`requirements.txt`)

| Package | Used for |
| --- | --- |
| `torch` | Tensor operations, model inference, device selection |
| `torchvision` | Required by the Qwen2.5-VL processor |
| `transformers` | Qwen2.5-VL, BLIP and OWLv2 classes and processors |
| `fastapi` | HTTP server and routes |
| `uvicorn[standard]` | ASGI server that runs FastAPI |
| `pillow` | Image decode, EXIF rotation, resize, RGB conversion |
| `python-multipart` | Multipart file upload parsing |
| `numpy` | Box arrays, size filters, NMS |
| `scipy` | Required by the OWLv2 image processor internally |

### How to run

```bash
cd "/Users/sagar/Documents/Zero Shot"
.venv/bin/python app.py
```

Then open `http://127.0.0.1:8000`.
The server binds to `127.0.0.1` only, so it is reachable from this computer only.

---

## 4. Server startup sequence

1. `app.py` is imported. The module creates one global `detector = ShelfDetector()`.
   This only stores configuration. It does not load weights yet.
2. `ShelfDetector.__init__` picks the device with `pick_device()`:
   - If `ZS_DEVICE` is set, use that value.
   - Else use `mps` if Apple Metal is available.
   - Else use `cuda` if an NVIDIA GPU is available.
   - Else use `cpu`.
3. FastAPI starts its **lifespan** hook: `await asyncio.to_thread(detector.load)`.
   The models load in a worker thread, so the event loop stays responsive.
4. `detector.load()` runs these steps in order:
   - Set status to "Loading OWLv2 detector…".
   - Load `Owlv2Processor` and `Owlv2ForObjectDetection`. Move the model to the device. Set it to eval mode.
   - Set status to "Loading product recognition model…".
   - Load `AutoProcessor` and `Qwen2_5_VLForConditionalGeneration` for `Qwen/Qwen2.5-VL-3B-Instruct`. Move it to the device, in bfloat16 on MPS or CUDA, in float32 on CPU. Set it to eval mode. `product_backend = "vlm"`.
   - If that load fails: store the reason in `product_error`, then load the BLIP fallback (`BlipProcessor` + `BlipForConditionalGeneration`) and set `product_backend = "blip"`. The server keeps working with the fallback.
   - Set status to "Model ready" and `ready = True`.
   - On any error: store the error text, set status to "Model failed to load", and re-raise.
5. The server accepts requests only after the lifespan hook finishes.
   Each endpoint also calls `require_ready()` and returns HTTP 503 if the model is not ready.

**Observed timing:** cold start takes about 40 seconds on this computer. The server reads about 8 GB of weights from the local cache (OWLv2 and Qwen2.5-VL 3B). The first download (about 7.5 GB for Qwen2.5-VL) happens only once; on this connection it took about 55 minutes.

### Model loading is shared and serialized

There is only **one** copy of each model in the server process.
`ShelfDetector` holds a `threading.Lock`. Every model call runs inside `with self._lock, torch.inference_mode():`.
This gives two properties:

- Only one inference runs at a time, so memory use stays bounded.
- `inference_mode` turns off gradient tracking, which saves memory and time.

If two browser tabs send requests together, the second request waits for the first model call to finish.

---

## 5. HTTP API

All endpoints return JSON, except `/` and `/static/*`, which return files.

### 5.1 `GET /api/health`

Response:

```json
{"ready": true, "detail": "Model ready", "device": "mps", "product_model": "vlm"}
```

- `ready` is `true` only after the detection model and one product model are loaded.
- `detail` is the current status text. If loading failed, it includes the error.
- `device` is `mps`, `cuda`, or `cpu`.
- `product_model` is `vlm` when Qwen2.5-VL is in use, `blip` when the BLIP fallback is in use, and `none` before loading finishes.

The browser polls this endpoint every 1.5 seconds until `ready` is `true`.
The status pill in the top bar shows "Model loading…", then "Model ready", or "Server offline" if the fetch fails.

### 5.2 `POST /api/analyze`

Purpose: turn a product photo into a product name.

Request: multipart form data with one field.

| Field | Type | Required | Meaning |
| --- | --- | --- | --- |
| `product` | file | yes | Product reference image |

Response:

```json
{
  "caption": "Coca-Cola 2 litre bottle",
  "label": "Coca-Cola 2 litre bottle"
}
```

- `caption` is the raw model answer. With Qwen2.5-VL it is a short phrase. With the BLIP fallback it is a full caption sentence.
- `label` is the cleaned product name that the UI puts into the product name field.
- If the product name is empty after cleaning, the endpoint returns HTTP 500: "Could not name the product in this image."

### 5.3 `POST /api/detect`

Purpose: find the product in a shelf image.

Request: multipart form data.

| Field | Type | Required | Default | Meaning |
| --- | --- | --- | --- | --- |
| `shelf` | file | yes | — | Shelf image |
| `product` | file | no | none | Product reference image. Used only when `prompt` is empty. |
| `prompt` | text | no | `""` | Typed product name. Takes priority over the product image. |
| `threshold` | float | no | `0.28` | Minimum confidence score |

Response:

```json
{
  "product": {
    "label": "Nutella hazelnut spread jar",
    "source": "text",
    "caption": null
  },
  "detections": [
    {"box": [412.5, 233.0, 498.2, 701.4], "score": 0.4123, "label": "Nutella hazelnut spread jar"}
  ],
  "elapsed_ms": 642,
  "image_size": [1920, 1280],
  "threshold": 0.28
}
```

| Field | Meaning |
| --- | --- |
| `product.label` | The cleaned product name actually used for detection |
| `product.source` | `"image"` if the name came from the product photo caption, `"text"` if it came from the typed prompt |
| `product.caption` | The raw model answer for the product image (VLM phrase or BLIP caption), or `null` when no product image was used |
| `detections[].box` | `[x1, y1, x2, y2]` in pixels of the **original** uploaded shelf image, top-left origin. Corner format. |
| `detections[].score` | Confidence between 0 and 1, rounded to 4 decimals |
| `detections[].label` | The display label for the box |
| `elapsed_ms` | Time spent in detection only (model + post-processing), in milliseconds. It excludes upload transfer and capping. |
| `image_size` | `[width, height]` of the uploaded shelf image |
| `threshold` | The threshold after clamping to `[0.01, 0.99]` |

Detections come back sorted by score, best first, before the 150-item cap is applied.

The API honours `threshold` exactly as sent. The web page sends the low floor `0.05` once, receives all candidates above it, and then filters them in the browser with the slider, number input or preset buttons. This gives instant threshold changes without a new model run. A direct API caller can still send any threshold in `[0.01, 0.99]`.

### 5.4 Status codes and error messages

| Code | When | Message |
| --- | --- | --- |
| 400 | File is empty | "The {field} image is empty." |
| 400 | File cannot be decoded as an image | "The {field} file is not a valid image." |
| 400 | No prompt and no usable product image | "Upload a product image or type a product name to search for." |
| 413 | File is larger than 25 MB | "The {field} image is larger than 25 MB." |
| 500 | Product naming raised an error | "Could not analyze the product image." |
| 500 | Product naming returned an empty name | "Could not name the product in this image." |
| 500 | Detection raised an error | "Detection failed on this image." |
| 503 | Model is not ready | "The model is still loading. Try again in a moment." |

`{field}` is `product` or `shelf`.

### 5.5 Upload validation (`read_image`)

Both endpoints use the same helper for every uploaded file:

1. Read all bytes from the upload.
2. Empty bytes → HTTP 400.
3. More than 25 MB (`25 * 1024 * 1024` bytes) → HTTP 413.
4. Decode with Pillow. Apply `ImageOps.exif_transpose` so phone photos are rotated correctly from their EXIF tag.
5. Convert to RGB. This removes alpha, grayscale, palette, and CMYK modes, which the models do not use.
6. A decode error → HTTP 400.

The size check is based on the compressed file size. A 25 MB compressed image can be much larger as raw pixels.

---

## 6. Product name derivation

This stage turns the product photo into a short search phrase. It has two parts: a model answer and text cleanup.

### 6.1 Product identifier (`ShelfDetector.identify`)

`identify(image)` returns `(label, description)`:

1. If Qwen2.5-VL is loaded, `_describe_vlm(image)` runs it and gives the raw answer. `name_from_description()` cleans the answer into `label`. If the label is not empty, return both.
2. Else, if the BLIP fallback is loaded, `_caption_blip(image)` gives a caption and `label_from_caption()` cleans it.

If neither model is loaded (only possible during a failed start), it returns empty strings.

#### Qwen2.5-VL step

Input preparation: if the longer side of the product image is more than `MAX_PRODUCT_SIDE = 896` pixels, the image is scaled down to 896 with LANCZOS, keeping the aspect ratio. This caps the number of image tokens and keeps the call fast.

The image and one fixed instruction (`PRODUCT_PROMPT`) go into the model's chat template:

> You identify products in photos for a visual search system. Look at the product in this image. Answer with ONLY a short search phrase of 2 to 6 words: the brand name followed by the product type. Add the size or flavour only if it is clearly visible. If you can read a brand name on the package, include it exactly. If no brand is visible, name the product type with one or two visual details (colour, material, shape). Examples: 'Coca-Cola 2 litre bottle', 'Nutella hazelnut spread jar', 'Lay's potato chips bag', 'Colgate toothpaste tube'. No sentences, no explanation, no quotes.

Generation: greedy decoding (`do_sample=False`), at most 24 new tokens. The prompt tokens are cut off before decoding, so only the answer is returned.

Why this model: it reads package text and recognises many brands. That is what makes the pipeline work for arbitrary products, not only for famous soda brands.

#### `name_from_description` cleanup (VLM path)

1. Take the first non-empty line.
2. Remove list markers ("-", "*", "1.") and wrapping quotes, backticks and asterisks.
3. Remove a lead-in sentence such as "The product is …" or "This is …".
4. Keep the first sentence only (cut at `.`, `;`, newline).
5. Drop a trailing scene clause starting with "on", "against", "in front of", "sitting", "standing", "placed", "set", "isolated". Example: "Lay's potato chips bag on a white background" → "Lay's potato chips bag".
6. Remove "a photo of", "close-up of" style prefixes and a leading article.
7. Run `normalise_brands`.
8. Collapse spaces, strip punctuation, limit to `MAX_LABEL_WORDS = 12` words.
9. Capitalize the first word only if it is all lowercase. Mixed-case brand names such as "iPhone" stay intact.

The phrase itself is kept, including colours and size words, because the VLM was told to include useful ones. This is different from the BLIP path below, which removes such words because BLIP often adds wrong ones.

### 6.2 `normalise_brands`

Both paths share this helper:

- "coca cola", "coca-cola", "coca" → `Coca-Cola`
- "coke" → `Coca-Cola`
- "pepsi cola", "pepsi-cola" → `Pepsi`

All other brand names pass through unchanged. This is why the detector works for any brand: the brand comes from the model or the user text, and only these few famous spellings are fixed.

### 6.3 BLIP fallback path (`label_from_caption`)

This is pure text processing for a BLIP caption. It is used only when Qwen2.5-VL cannot load.

Steps in order:

1. **Normalize text.** Strip, remove the trailing period, lowercase, collapse repeated spaces.
2. **Remove image phrases.** Remove leading "a photo of", "an image of", "a picture of". Then remove a leading article "a", "an", or "the".
3. **Handle shelf-style captions.** If the caption starts with a scene word (shelf, shelves, display, store, shop, supermarket, fridge, refrigerator, counter, rack, aisle, showcase) followed by "with / of / containing / full of / holding", keep only the part after that word. Mark `from_scene = true`.
   Example: "a shelf with two cans of coke" → "two cans of coke".
4. **Remove a person or hand holding the product.** Remove a leading phrase like "person holding", "a hand carrying", "woman with up" etc. Remove the article again after that.
5. **Remove quantifiers.** Remove "a row of", "two", "several", "a stack of", "a group of", "a pack of", and similar count words.
6. **Cut the scene clause.** Cut the text at the first location or placement word: on, in, at, inside, near, next to, beside, with, against, under, from, sitting, standing, lying, displayed, placed, sold, resting, hanging. Keep only what is before it.
   Example: "a bottle of soda sitting on the ground" → "bottle of soda".
7. **Remove look adjectives.** Remove a leading color, material, or size word. The list includes red, blue, green, yellow, orange, black, white, silver, gold, pink, purple, brown, clear, transparent, plastic, glass, metal, aluminium, aluminum, small, large, big, tall, cold, empty, full, fresh.
   Example: "red can of coke" → "can of coke".
8. **Singularize container words.** Map plural container words to singular: bottles → bottle, cans → can, boxes → box, cartons → carton, packs → pack, jars → jar, cups → cup, bags → bag, pouches → pouch, containers → container, tubes → tube.
9. **Fix scene-caption container types.** Shelf captions often name the wrong container ("cans" for bottles). If the caption came from a scene prefix and the text starts with a container word followed by "of", keep only the part after "of".
   Example: "can of coca cola" → "coca cola".
10. **Normalize brands.**
    - "coca cola", "coca-cola", "coca" (only if not followed by "cola") → `Coca-Cola`
    - "coke" → `Coca-Cola`
    - "pepsi cola", "pepsi-cola" → `Pepsi`
    Other brand names pass through unchanged.
11. **Final cleanup.** Strip spaces, commas, periods, hyphens. Capitalize the first letter.

### `clean_label`

`clean_label` is the simpler version used for user text and for display:

- Collapse spaces and strip the trailing period.
- Remove a leading "a", "an", "the", "photo of a", "photo of", "image of a", "image of".
- Keep everything else, including brand capitalization from the user.

### Product name priority in `/api/detect`

1. If `clean_label(prompt)` is not empty, use it. `source = "text"`.
   The product image, even if uploaded, is ignored. The typed name wins.
2. Else, if a product file was sent, run `detector.identify` (Qwen2.5-VL, or the BLIP fallback) → label, and set `source = "image"`.
3. If the result is still empty, return HTTP 400.

Note: the browser sends the product file even when the prompt field is filled. The server decides which one to use.

### Observed product naming results

Tests on photos from Wikimedia Commons and Openverse, run on this computer (Qwen2.5-VL on Apple M4 MPS):
| Product photo | Qwen2.5-VL answer | Label |
| --- | --- | --- |
| Jar of Nutella held in a hand | "Nutella hazelnut spread jar" | "Nutella hazelnut spread jar" |
| Close-up of a Lay's bag | "Lay's potato chips bag" | "Lay's potato chips bag" |
| Heineken beer bottle | "Heineken lager beer bottle" | "Heineken lager beer bottle" |
| Red Bull can on grass | "Red Bull energy drink can" | "Red Bull energy drink can" |
| Nestlé KitKat bar | "Nestle KitKat chocolate bar" | "Nestle KitKat chocolate bar" |
| Oreo cookies package | "Oreo cookies box" | "Oreo cookies box" |
| Pringles can | "Pringles Original potato chip bag" | "Pringles Original potato chip bag" |
| Colgate toothpaste advertisement | "Colgate Dental Cream tube" | "Colgate Dental Cream tube" |
| Cereal boxes (Apple Jacks and Honey Nut Cheerios) | "Kellogg's Apple Jacks cereal box." | "Kellogg's Apple Jacks cereal box" |
| A non-Dove "Love pill" art object | "Love pill" | "Love pill" |

For comparison, the old BLIP model gave "Bottle of nutella", "Bag of chips", "Bottle of beer", "Can of soda", "Box filled" and "Cereal" on the same photos. It gave no brand except Nutella.

Detection test results with these labels:

- Nutella shelf photo: product photo only → label "Nutella hazelnut spread jar", 17 boxes in 751 ms, all on Nutella jars.
- Lay's bag photo on a cluttered chip shelf: 4 boxes in 486 ms, one on the held Lay's bag and three on chip bags on the shelf.
- Colgate: the label "Colgate Dental Cream tube" found 0 boxes on a shelf of Colgate boxes at threshold 0.28. The shelf item is a box, not a tube, and OWLv2 gave low scores (about 0.12) even for the typed prompt "Colgate toothpaste box". At threshold 0.05 it showed many boxes. This is a detection sensitivity limit, not a naming problem. A reference photo that shows the same package type as the shelf item gives better results.

---

## 7. Prompt building (`build_prompts`)

OWLv2 compares image regions with every text prompt. The same product name gives better or worse results depending on the exact phrasing.
For one label, the application builds three prompt variants.
`{core}` is the lowercased result of `clean_label(label)`:

```
1. "a photo of a {core}"
2. "a photo of {core}"
3. "{core}"
```

Example for `Nutella jar`:

```
["a photo of a nutella jar",
 "a photo of nutella jar",
 "nutella jar"]
```

A temporary version also added container phrases such as "a jar of nutella" and a brand-only prompt. That version was removed: it gave more boxes, but also more boxes on look-alike packages from other brands.

Duplicates are removed with `dict.fromkeys`, which keeps the order.
All prompts are passed to OWLv2 together as **one** label set for **one** image.
OWLv2 scores every detected region against every prompt. The best prompt score for a region gives the region its score.
All boxes still get the same display label (`clean_label(label)`), so the user sees one product query, not several.

If the label is empty, `build_prompts` returns an empty list and `detect` returns no detections.

---

## 8. Detection pipeline (`ShelfDetector.detect`)

This is the core of the backend. It runs in a worker thread.

Input: `shelf` PIL image (RGB), `label` string, `threshold` float.

### Step 1 — Build prompts

`prompts = build_prompts(label)`. Return `[]` if empty.

### Step 2 — Resize the shelf image

- Record `orig_w, orig_h` from the uploaded image.
- If the longer side is more than `MAX_SIDE = 2048` pixels, scale the image down so the longer side is 2048, using LANCZOS resampling. Keep the aspect ratio.
- If the image is 2048 px or smaller, use it as is.
- Record `work_w, work_h`.

Why: OWLv2 inference time and memory grow with image size. 2048 is a balance between seeing small shelf items and keeping inference fast.

### Step 3 — Run OWLv2 on the full image

`_owl_boxes(work, prompts, threshold)` runs one time on the full work image:

```python
inputs = self.owl_processor(text=[prompts], images=image, return_tensors="pt").to(device)
outputs = self.owl_model(**inputs)
result = self.owl_processor.post_process_grounded_object_detection(
    outputs,
    threshold=threshold,
    target_sizes=torch.tensor([(h, w)], device=device),
    text_labels=[prompts],
)[0]
```

- `text=[prompts]` has one inner list per image. There is one image, so one inner list of prompts.
- `post_process_grounded_object_detection` converts raw model output into boxes in pixel coordinates of the image.
- It applies the threshold: only regions with at least one prompt score ≥ threshold are kept.
- It returns `boxes` in corner format `[x1, y1, x2, y2]` as `[xmin, ymin, xmax, ymax]`.

### Step 4 — Clamp to the work image

- Convert boxes and scores to CPU float32 NumPy arrays inside `_owl_boxes`.
- Clamp box coordinates to `[0, w]` and `[0, h]`. The model can output slightly out-of-frame boxes at picture edges.
- If no box is left, return `[]`.

A temporary version ran the model on four overlapping tiles too (`_windows`). That version was removed. It gave higher scores on small products, but it also made more boxes on look-alike packages from other brands and made each run about 2 seconds slower.

### Step 5 — Size filters

Compute for each box:

- `width = x2 - x1`, `height = y2 - y1`
- `area_fraction = (width * height) / (work_w * work_h)`

Keep a box only if all four conditions hold:

| Filter | Value | Rejects |
| --- | --- | --- |
| Minimum width | 8 px | Thin slivers, single edges |
| Minimum height | 8 px | Thin slivers |
| Minimum area fraction | 0.0004 (0.04% of image) | Tiny texture noise |
| Maximum area fraction | 0.60 (60% of image) | Boxes that cover most of the picture |

On a 1920×1280 shelf image, the minimum area is about 984 square pixels. A 30×33 px logo passes; a 15×15 px noise patch does not.

### Step 6 — Non-maximum suppression (`_nms`)

The model often gives several overlapping boxes for the same bottle.

Algorithm: greedy NMS, custom NumPy implementation.

1. Compute box areas.
2. Sort indexes by score, highest first.
3. Take the best remaining box and keep it.
4. For every other remaining box, compute two values against the kept box:
   - **IoU** = intersection area / union area.
   - **Containment** = intersection area / the smaller of the two box areas.
5. Drop a box if `IoU > 0.35` OR `containment >= 0.85`.
6. Repeat with the remaining boxes.

Why an extra containment rule: a small box that sits fully inside a larger box has a low IoU, so plain NMS keeps it. That small box is usually a duplicate prediction for a part of the same product (a label or a cap inside the bottle box). The containment rule removes it when the larger box has the better score.

Constants: `NMS_IOU = 0.35`.

### Step 7 — Cap the result

Keep at most `MAX_DETECTIONS = 150` boxes, taking the highest scores.

### Step 8 — Scale boxes back to the original image

- `scale_x = orig_w / work_w`
- `scale_y = orig_h / work_h`
- Multiply each coordinate by the matching scale.
- Round coordinates to 1 decimal place.

If the image was not resized, the scales are 1 and the boxes stay the same.
Example: a 2560×1920 upload is resized to 2048×1536 for inference. A box `[x1, y1, x2, y2]` in the work image becomes `[x1 × 1.25, y1 × 1.25, x2 × 1.25, y2 × 1.25]`. This was tested and the boxes landed on the same bottles.

### Step 9 — Build the response list

Each detection is:

```python
{
    "box": [x1, y1, x2, y2],   # original image pixels, 1 decimal place
    "score": 0.4123,           # rounded to 4 decimals
    "label": clean_label(label)
}
```

The display label is the cleaned product query. The backend does not tell the UI which prompt matched.

### Post-processing summary

```
full work image
   → one OWLv2 pass with the 3 prompt variants, threshold applied
   → clamp boxes to image bounds
   → drop if width < 8 or height < 8
   → drop if area < 0.04% or area > 60% of image
   → greedy NMS: IoU ≤ 0.35 and containment < 0.85
   → keep top 150 by score
   → scale to original pixels, round to 0.1 px
   → list of {box, score, label}
```

---

## 9. End-to-end flows

### Flow A — Page load and model readiness

```
User opens http://127.0.0.1:8000
  → FastAPI GET / returns static/index.html
  → Browser loads styles.css?v=9 and app.js?v=9
  → app.js starts checkHealth():
      GET /api/health
      if ready = false → wait 1500 ms → repeat
      if ready = true  → status pill turns green: "Model ready"
      if fetch fails   → status pill turns red: "Server offline", keep polling
  → The Detect button stays disabled until a shelf image is loaded.
```

On a cold server start, the browser can reach the page before the models finish loading, because the page itself is static. The health poll keeps the user informed. If the user sends a request too early, the server answers 503 with "The model is still loading. Try again in a moment."

The `?v=5` suffix on the CSS and JS links is a cache-busting query string. When the files change, the version number is increased, so the browser fetches the new file instead of a cached copy.

### Flow B — Product image upload and automatic label

```
User selects or drops a file on the "Product image" dropzone
  → app.js checks file.type starts with "image/"
      if not → show error "Please choose an image file (JPG, PNG or WebP)."
  → state.productFile = file
  → Dropzone shows a thumbnail and "name · size"
  → analyzeProduct(file):
      POST /api/analyze   (multipart: product)
        → server read_image(): size check, decode, EXIF rotate, RGB
        → detector.identify(img) in worker thread
            Qwen2.5-VL: image (≤896 px) + instruction → short product phrase
            → name_from_description(phrase)
            (fallback: BLIP caption → label_from_caption)
        → returns {caption, label}
      On success:
        → UI shows: Recognized product: “<caption>”
        → If product name field is empty, or still holds the last auto-filled
          value, it is set to <label>
        → The auto value is remembered as lastAutoPrompt
        → Hint: "Auto-filled from the product image. You can edit it or leave it empty."
      On failure:
        → Hide the caption box
        → Hint: "Could not read the product image automatically.
                 Type a product name, or detect with the image only."
```

The input event on the product name field clears `lastAutoPrompt`. This means: once the user types their own name, a later product image will not overwrite it. An empty field is always filled by a new product image.

The user can also skip the product image completely and type a name.

### Flow C — Shelf image upload

```
User selects or drops a file on the "Shelf image" dropzone
  → app.js checks MIME type
  → state.shelfFile = file
  → state.detections = []
  → Dropzone shows a thumbnail
  → Browser loads the file into an Image object via an object URL
  → On load:
      → state.shelfImg = img
      → Clear old summary, detection list, disable Download
      → Hide empty state, show <canvas>
      → Canvas size = natural image width and height
      → drawScene() draws only the photo (no boxes)
      → Subtitle: "Shelf image loaded. Click “Detect products in shelf”."
      → Enable the Detect button
  → On load error:
      → Error: "This image could not be opened. Try a different file."
```

`URL.revokeObjectURL` frees the temporary browser URL after each use.

### Flow D — Detection run

```
User clicks "Detect products in shelf"
  → runDetection():
      → guard: no shelf file or already busy → return
      → clear old error
      → state.busy = true, disable button, show "Running the model…" overlay
      → Build FormData:
            shelf    = shelf file        (always)
            product  = product file      (if one was selected)
            prompt   = trimmed text      (if not empty)
            threshold = SEARCH_FLOOR (0.05)
      → POST /api/detect
          → server require_ready()
          → read_image(shelf)
          → label = clean_label(prompt)
          → if label empty and product present:
                label, caption = detector.identify(product)
                source = "image"
          → if label still empty → 400
          → clamp threshold to [0.01, 0.99]
          → start timer
          → detections = detector.detect(shelf_img, label, threshold)
          → stop timer → elapsed_ms
          → return JSON (all candidates with score ≥ 0.05)
      → On success:
          → state.lastResult = data
          → state.allDetections = data.detections
          → state.productLabel = product.label
          → Reset label color map
          → applyThreshold(): keep candidates with score ≥ current slider value
          → renderResults(state.lastResult)
      → On failure (network error or non-OK response):
          → show error box with the server message or a fallback
          → subtitle: "Detection failed."
      → finally:
          → state.busy = false, hide overlay, update button state
```

`updateDetectButton` keeps the button enabled only when a shelf file exists and no request is running. This blocks double clicks.

**Threshold control:** three inputs edit one value between `0.05` and `0.95`, default `0.28`:

- **Number input** (`#thresholdNumber`, step 0.01): type an exact value; the slider follows. On blur or change the value is clamped and shown with two decimals.
- **Slider** (`#threshold`, step 0.01): drag for quick changes. The filled part of the track shows the current level.
- **Presets:** Loose `0.15`, Balanced `0.28`, Strict `0.45`. The active preset is highlighted when the value matches it.

How the filter works:

1. `/api/detect` is called once with `threshold = 0.05` (`SEARCH_FLOOR`). OWLv2 already dropped regions below 0.05, so the response holds every usable candidate.
2. `applyThreshold()` keeps candidates with `score ≥ current threshold`. It updates the count, subtitle, cards, canvas boxes and the Download button at once.
3. Changing the slider, number or preset after a run calls `applyThreshold()` only. There is no new upload and no new model run, so the boxes change immediately.
4. If the filter removes all candidates, the yellow message tells the user how many weaker candidates wait below the current threshold.

The server still clamps any `threshold` form field to `[0.01, 0.99]` and applies it inside `detect`, so direct API calls keep the documented behaviour.

**Why 0.28:** we tested shelves at several values. 0.32 found 43 boxes on a dense Walmart shelf, 0.28 found 51 including more real bottles, and a too-low value increased duplicates and false positives. 0.28 is a starting point, not a universal optimum. Dense shelves may need a higher value; a faint or partly hidden product may need a lower one.

### Flow E — Rendering results

`renderResults(data)` does the following:

1. Call `drawScene()` to redraw the photo and all boxes on the canvas.
2. Show the summary strip:
   - Number of matches (the filtered count).
   - Product query label (from `data.product.label`; the title tooltip holds the full text).
   - Run time in seconds, from `data.elapsed_ms / 1000`, one decimal place.
3. Show the detection list.
   - Enable Download only when there is at least one filtered detection.
   - If the filter leaves zero matches but the server returned candidates, show: "No matches at threshold X. Lower the threshold to bring back up to N weaker candidates." and set the subtitle to "No matches at threshold X."
   - If the server returned no candidates at all, show the yellow message: "No matches at threshold X. Try a lower threshold, a clearer product image, or a simple product name like “Coca-Cola bottle”."
   - If there are detections, sort them by score, highest first. For each one, add a card with:
     - a color swatch matching the box color,
     - the label,
     - the rounded box coordinates, for example `x 412–498, y 233–701`,
     - the score as a whole percent, for example `41%`.
   - Subtitle: "N matches at threshold X, drawn on the shelf."

### Flow F — Canvas drawing (`drawScene`)

The canvas is created at the shelf image's natural resolution (`canvas.width = naturalWidth`). CSS scales it to fit the viewer, so the drawing code always works in image pixels. The boxes from the API are also in image pixels, so they map directly with no conversion.

For each detection:

1. Pick a color for the label with `colorFor(label)`. Colors come from an 8-color palette and are assigned in order of first use, keyed by lowercase label. Reset on every new detection run. Today all boxes share one label, so all boxes share one color.
2. `lineWidth = max(3, round(max(w, h) / 320))`. A 1920 px image gets 6 px lines.
3. `fontSize = max(13, round(max(w, h) / 72))`. A 1920 px image gets 27 px text.
4. Draw a rectangle outline: `strokeRect(x1, y1, x2 - x1, y2 - y1)`.
5. Build the chip text:
   - Shorten the label for display: remove a leading container phrase like "bottle of", "can of", "pack of". So "Bottle of Coca-Cola" shows as "Coca-Cola".
   - Text is `"{short label}  {round(score × 100)}%"`, for example `Coca-Cola  41%`.
6. Measure the text. Chip width = text width + horizontal padding, capped at the image width. Chip height ≈ 1.55 × font size.
7. Place the chip above the box's top-left corner. Clamp it inside the image:
   - If the chip would start left of 0, move it right.
   - If it would go past the right edge, move it left.
   - If it would go above the top edge, place it inside the top of the box or the image.
8. Draw the chip as a rounded rectangle in the label color, then draw white text centered vertically inside it.

The canvas is fully redrawn from the original image for each render. Boxes never accumulate or smear across runs. When you load a new shelf image, the old boxes are cleared and the canvas shows only the photo.

### Flow G — Download annotated image

```
User clicks "Download image"
  → guard: need shelf image and at least one detection
  → drawScene() to make sure the canvas is current
  → canvas.toBlob(callback, "image/png")
      → create object URL for the blob
      → create a temporary <a download="shelf-detections.png">
      → append to page, click it, remove it
      → revoke the URL after 2 s
```

The saved PNG is the shelf image with boxes and chips, at the original image resolution. It is not a screenshot of the page. The original uploaded file is never changed.

---

## 10. Frontend structure

### Page layout (`index.html`)

- **Theme:** dark studio style. Near-black background with faint vertical grid lines, warm off-white text, lime accent and coral secondary. Serif headline with italic accent, monospace labels and numbers, numbered panel blocks (01, 02, 03), a viewfinder frame with lime corner marks over the shelf image, and an index-style detection list.
- **Top bar:** barcode-style brand mark, serif title, eyebrow text, model status pill.
- **Left card — controls** (sticky on wide screens):
  1. Product image dropzone (optional).
  2. Auto-label box, shown after analysis.
  3. Product name text field with hint.
  4. Shelf image dropzone.
  5. Match threshold block: large numeric readout (editable), slider (0.05–0.95), Loose/Balanced/Strict preset chips and hint.
  6. "Detect products in shelf" button.
  7. Error box (hidden by default, ARIA `role="alert"`).
- **Right card — viewer:**
  - Header with "Annotated shelf" subtitle and "Download image" button.
  - Canvas area with three states layered inside: empty state, `<canvas>`, and busy overlay with spinner. A white checkerboard background shows around non-square images.
  - Summary strip: detections, product query, seconds.
  - Detection cards grid.
- **Footer:** a note that detection uses OWLv2 and images stay on the computer.
- **Responsive:** at 1040 px and below, the layout becomes one column and the controls stop being sticky. At 560 px and below, padding and title size shrink.

A global rule `[hidden] { display: none !important; }` makes the `hidden` attribute work even on elements whose class sets `display: flex` or `display: grid` (for example the busy overlay and the filled dropzone).

### JavaScript state (`app.js`)

A single IIFE holds one `state` object:

| Field | Meaning |
| --- | --- |
| `productFile` | The selected product `File`, or `null` |
| `shelfFile` | The selected shelf `File`, or `null` |
| `shelfImg` | Loaded `Image` element for drawing |
| `allDetections` | All candidates returned by the server (at the 0.05 floor) |
| `detections` | Candidates that pass the current threshold (drawn and listed) |
| `lastResult` | Full last response, used to re-render when the threshold changes |
| `productLabel` | Label for the summary strip |
| `lastAutoPrompt` | Last label that the app itself wrote into the text field |
| `busy` | True while a detect request is in flight |
| `labelColors` | Map from lowercase label to palette color |

The frontend does no model work and keeps no data after the page closes.
Both files are sent again on each detect request. The product image is captioned again on each detect request if the prompt field is empty. The `/api/analyze` call from the upload is only for the UI label; `/api/detect` derives the name itself and does not depend on it.

### Dropzones

Each dropzone has a hidden `<input type="file" accept="image/*">` inside a `<label>`. Clicking the zone opens the file picker.
Drag events (`dragenter`, `dragover`, `dragleave`, `drop`) add and remove a highlight class.
A drop reads `dataTransfer.files[0]`. A picker change reads `input.files[0]`, then clears the input value so the same file can be picked again.

---

## 11. Configuration and constants

### Environment variables (all optional)

| Variable | Default | Effect |
| --- | --- | --- |
| `ZS_DETECTOR_MODEL` | `google/owlv2-base-patch16-ensemble` | Hugging Face model ID for OWLv2 |
| `ZS_PRODUCT_MODEL` | `Qwen/Qwen2.5-VL-3B-Instruct` | Hugging Face model ID for the product-naming model |
| `ZS_CAPTION_MODEL` | `Salesforce/blip-image-captioning-base` | Hugging Face model ID for the BLIP fallback |
| `ZS_DEVICE` | auto (`mps` → `cuda` → `cpu`) | Forces the torch device |

### Backend constants

| Name | Where | Value | Purpose |
| --- | --- | --- | --- |
| `MAX_UPLOAD_BYTES` | `app.py` | 25 MB | Upload size limit (413 above this) |
| Default threshold | `app.py` | 0.28 | Used if the request omits it |
| Threshold clamp | `app.py` | 0.01–0.99 | Hard limits on the threshold |
| `MAX_SIDE` | `ShelfDetector` | 2048 px | Longest side used for inference |
| `MIN_SIDE_PX` | `ShelfDetector` | 8 px | Minimum box width and height |
| `MIN_AREA_FRACTION` | `ShelfDetector` | 0.0004 | Minimum box area relative to the image |
| `MAX_AREA_FRACTION` | `ShelfDetector` | 0.6 | Maximum box area relative to the image |
| `NMS_IOU` | `ShelfDetector` | 0.35 | IoU limit for box merging |
| Containment limit | `_nms` | 0.85 | Drop a box mostly inside a stronger box |
| `MAX_DETECTIONS` | `ShelfDetector` | 150 | Cap on returned boxes |
| `MAX_PRODUCT_SIDE` | `detector.py` | 896 px | Longest side of the product photo sent to Qwen2.5-VL |
| `MAX_LABEL_WORDS` | `detector.py` | 12 | Maximum words kept in a VLM label |
| VLM generation | `_describe_vlm` | `max_new_tokens=24`, `do_sample=False` | Greedy answer, at most 24 tokens |
| BLIP generation (fallback) | `_caption_blip` | `max_new_tokens=28`, `num_beams=4` | Caption length and beam search width |

### Frontend constants

| Name | Value | Purpose |
| --- | --- | --- |
| Palette | 8 colors (lime first, then green, blue, orange, pink, yellow, violet, teal) | Box and swatch colors; chip text switches between dark and white by brightness (`inkFor`) |
| Threshold slider | 0.05–0.95, step 0.01, default 0.28 | Confidence control |
| Threshold presets | Loose 0.15, Balanced 0.28, Strict 0.45 | One-click values |
| `SEARCH_FLOOR` | 0.05 | Threshold sent to `/api/detect`; filtering happens in the browser |
| Health poll | 1500 ms | Retry interval until ready |
| Download filename | `shelf-detections.png` | Saved file name |
| Asset version | `?v=9` | Cache busting for CSS and JS |

---

## 12. Error handling

Errors are handled at three levels.

**Browser, before any request:**

- Wrong file type on a dropzone → error box, file is not accepted.
- Shelf image cannot be decoded by the browser → error box, previous state kept.

**Server, during a request:**

- Empty file, invalid image, missing product description → 400 with a specific message.
- File too large → 413.
- Model not loaded yet → 503.
- Model error during captioning or detection → 500.

The browser catches these through `res.ok` and shows `data.detail` in the error box. Each new action clears the error box first.

**Model loading failure:**

`detector.load()` stores the error and re-raises. `/api/health` then reports `ready: false` with the error text in `detail`, so a failed load can be diagnosed from the browser or from curl without reading server logs.

---

## 13. Performance and resource use

- **Model load:** measured at 40 seconds once per server start on this computer (OWLv2 + Qwen2.5-VL, about 8 GB of cached weights). The weights stay cached in `~/.cache/huggingface/hub` after the first run.
- **Product naming:** 2–7 seconds per product photo on this Apple M4 with MPS (one greedy generation, up to 24 tokens). It runs once on the upload for the label preview, and again inside `/api/detect` when the prompt field is empty.
- **Detection observed times on this computer (Apple MPS, single pass):** about 0.5 s warm per shelf image; 1.3 s on the first call after start. Test shelf photo (Nutella jars at a Carrefour, 1280×863) with the query "Nutella jar": 84 candidates at threshold 0.05, 50 boxes at 0.28, 42 at 0.45; top scores 0.562, 0.551, 0.550.
- **Typical total time in the UI:** upload a product photo and wait 2–7 seconds for the automatic name; then click Detect and wait about 0.5–0.6 s for the detection run. If the product name field is empty during Detect, the product photo is named again, so Detect takes a few seconds longer. Changing the threshold after a run takes no time (browser filter only).
- **Memory:** one copy of each model stays in memory. Inference runs under `torch.inference_mode()` and one lock, so memory does not grow with repeated requests.
- **Image size effect:** a shelf above 2048 px on the long side is scaled down to 2048 before the model sees it. This caps compute regardless of upload size, while a 25 MB limit caps upload risk.
- **Upload cost:** files travel over localhost only. For a local server, transfer time is small compared with inference.

The `elapsed_ms` value shown in the UI comes from the detection call only. It does not include the `/api/analyze` call, upload reading, or captioning inside `/api/detect`.

---

## 14. Privacy and data flow

- The server listens on `127.0.0.1` only. It does not accept connections from the network.
- Images are sent to the local server, processed in memory, and returned as boxes. The server does not write uploaded images to disk.
- The browser keeps the selected files only in memory for the open page. Reloading clears them.
- The only files the app writes are: the annotated PNG the user downloads, and the model cache from Hugging Face on first model load.
- There is no analytics, no external API call at run time, and no stored history. The model download at first start is the only network access.

---

## 15. Known limits

1. **Detection depends on the words.** OWLv2 matches text, so a wrong or vague product name gives a wrong or vague search. Qwen2.5-VL reads most package text, but a blurry, crushed or unbranded item can still get a generic name. The fix is to type the product name in the field.
2. **One product per run.** The label is one phrase. The pipeline cannot search for two different products in one request.
3. **Every box has the same label.** The server does not report which prompt matched, so all boxes share the product query label.
4. **Dense or small products.** Items under `MIN_AREA_FRACTION` are dropped, and very small print is still hard to read. Dense shelves can give weak boxes on similar-looking jars or bottles with other brands. Use the threshold control to raise or lower the cut.
5. **The product model can be wrong.** Qwen2.5-VL is small enough for this computer (3B parameters). It reads clear package text well, but small print, glare, heavy damage and unusual products can give a wrong brand or flavour. The label field is editable for this reason.
6. **Brand spelling is only fixed for Coca-Cola and Pepsi.** Other brands keep the spelling from the VLM answer or the user text. OWLv2 tolerates small spelling changes.
7. **Single request at a time.** A lock serializes inference. Concurrent users wait in turn.
8. **CPU fallback is slower.** On a machine without MPS or CUDA, detection still works but takes more time.
9. **BLIP fallback is less capable.** If Qwen2.5-VL cannot load (download blocked, no network, or not enough memory), the BLIP fallback describes products without reading most brand names. Type the brand in the name field for best results.

---

## 16. Summary of the complete path

```
Product photo ──► Qwen2.5-VL product name ──► text cleanup ──► product name ──┐
(BLIP caption ──► cleanup is the fallback if Qwen2.5-VL cannot load)        ├──► prompts (3) ──► OWLv2 ──► boxes
Shelf image ──► decode, EXIF fix, RGB ──► resize to ≤2048 px ───────┘                                  │
                                                                                                        ▼
Typed product name ───────────────────────────────────────────────┘                      clamp → size filter → NMS
                                                                                                        │
                                                                                                        ▼
                                                                                         scale to original pixels
                                                                                                        │
                                                                                                        ▼
                                                                        JSON: boxes + scores + label + timing
                                                                                                        │
                                                                                                        ▼
                                                                     Browser: draw boxes on canvas, list cards,
                                                                              show summary, download PNG
```

The same shelf-and-product request always follows this path. The only branch is where the product name comes from: typed text first, else the product photo caption.
