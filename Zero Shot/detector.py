"""Zero-shot shelf product detection.

Pipeline:
1. A vision-language model (Qwen2.5-VL) reads the reference product photo and names
   the product: brand + product type (for example "Coca-Cola 2 litre bottle").
2. The answer is cleaned into a short search phrase.
3. OWLv2 runs open-vocabulary detection on the shelf image with prompts built from
   that phrase. Boxes are filtered, merged with non-maximum suppression and returned.

If the vision-language model is not available, the code falls back to BLIP captioning.
"""

from __future__ import annotations

import os
import re
import threading
from typing import Any

import numpy as np
import torch
from PIL import Image
from transformers import (
    AutoProcessor,
    BlipForConditionalGeneration,
    BlipProcessor,
    Owlv2ForObjectDetection,
    Owlv2Processor,
)

try:
    from transformers import Qwen2_5_VLForConditionalGeneration
except ImportError:  # older transformers: use the BLIP fallback only
    Qwen2_5_VLForConditionalGeneration = None

DETECTOR_MODEL = os.environ.get("ZS_DETECTOR_MODEL", "google/owlv2-base-patch16-ensemble")
PRODUCT_MODEL = os.environ.get("ZS_PRODUCT_MODEL", "Qwen/Qwen2.5-VL-3B-Instruct")
CAPTION_MODEL = os.environ.get("ZS_CAPTION_MODEL", "Salesforce/blip-image-captioning-base")

PRODUCT_PROMPT = (
    "You identify products in photos for a visual search system. "
    "Look at the product in this image. "
    "Answer with ONLY a short search phrase of 2 to 6 words: the brand name followed "
    "by the product type. Add the size or flavour only if it is clearly visible. "
    "If you can read a brand name on the package, include it exactly. "
    "If no brand is visible, name the product type with one or two visual details "
    "(colour, material, shape). "
    "Examples: 'Coca-Cola 2 litre bottle', 'Nutella hazelnut spread jar', "
    "'Lay's potato chips bag', 'Colgate toothpaste tube'. "
    "No sentences, no explanation, no quotes."
)
MAX_PRODUCT_SIDE = 896
MAX_LABEL_WORDS = 12

IMMEDIATE_CONTAINERS = {
    "bottles": "bottle",
    "cans": "can",
    "boxes": "box",
    "cartons": "carton",
    "packs": "pack",
    "jars": "jar",
    "cups": "cup",
    "bags": "bag",
    "pouches": "pouch",
    "containers": "container",
    "tubes": "tube",
}

QUANTIFIERS = (
    r"(?:\d+|one|two|three|four|five|six|seven|eight|nine|ten|several|many|some|"
    r"a few|few|a row of|row of|rows of|a stack of|stack of|a group of|group of|"
    r"a pile of|pile of|a lot of|lot of|a bunch of|bunch of|a set of|set of|"
    r"a display of|display of|a tray of|tray of|box of|pack of|a collection of|collection of)\s+"
)

SCENE_PREFIX = re.compile(
    r"^(?:shelf|shelves|display|store|shop|supermarket|fridge|refrigerator|counter|"
    r"rack|aisle|showcase)\b.*?\b(?:with|of|containing|full of|holding)\s+(.*)$"
)


def clean_label(label: str) -> str:
    """Remove filler words from a user or caption label."""
    core = re.sub(r"\s+", " ", (label or "").strip().strip("."))
    core = re.sub(
        r"^(?:(?:a|an|the)\s+)?(?:photo|image|picture|close[- ]?up|closeup)\s+of\s+(?:(?:a|an|the)\s+)?",
        "",
        core,
        flags=re.I,
    )
    core = re.sub(r"^(?:a|an|the)\s+", "", core, flags=re.I)
    return core.strip()


def label_from_caption(caption: str) -> str:
    """Turn a BLIP caption into a short product name for detection prompts."""
    text = (caption or "").strip().strip(".").lower()
    text = re.sub(r"\s+", " ", text)

    # Drop leading "a photo of ..." style phrases.
    text = re.sub(
        r"^(?:(?:a|an|the)\s+)?(?:photo|image|picture|close[- ]?up|closeup)\s+of\s+(?:(?:a|an|the)\s+)?",
        "",
        text,
    )
    text = re.sub(r"^(?:a|an|the)\s+", "", text)

    # Scene captions start with the shelf or store instead of the product.
    scene = SCENE_PREFIX.match(text)
    from_scene = bool(scene)
    if scene:
        text = scene.group(1)

    # Reference photos often show a hand or a person holding the product.
    text = re.sub(
        r"^(?:\w+'s\s+)?(?:person|people|man|woman|someone|hand|hands|girl|boy|child|kid|customer)\s+"
        r"(?:holding|hanging|carrying|taking|picking|putting|grabbing|presenting|showing|with)\s+"
        r"(?:up\s+|out\s+|down\s+)?",
        "",
        text,
    )
    text = re.sub(r"^(?:a|an|the)\s+", "", text)
    text = re.sub(r"^" + QUANTIFIERS, "", text)

    # Keep the product phrase and drop where/how it is placed.
    text = re.split(
        r"\s+(?:on|in|at|inside|near|next to|beside|with|against|under|from|sitting|standing|"
        r"lying|displayed|placed|sold|resting|hanging|filled|covered|topped|decorated|"
        r"wrapped|packed|made)\b",
        text,
    )[0]
    text = re.sub(r"^(?:a|an|the)\s+", "", text).strip()

    # Drop look adjectives that make prompts less precise: "red can of coke" -> "can of coke".
    text = re.sub(
        r"^(?:red|blue|green|yellow|orange|black|white|silver|gold|pink|purple|brown|"
        r"clear|transparent|plastic|glass|metal|aluminium|aluminum|small|large|big|tall|"
        r"cold|empty|full|fresh|white)\s+",
        "",
        text,
    )

    # Make container words singular: "coca bottles" -> "coca bottle".
    words = [IMMEDIATE_CONTAINERS.get(w, w) for w in text.split()]
    text = " ".join(words)

    # Scene captions often guess the wrong container type ("cans" for bottles).
    # For those, keep only the brand or product name.
    if from_scene:
        match = re.match(
            r"^(?:bottle|can|box|carton|pack|jar|cup|bag|pouch|container|tube)\s+(?:of\s+)?(.+)$",
            text,
        )
        if match:
            text = match.group(1)

    text = normalise_brands(text)

    text = text.strip(" ,.-")
    if text:
        text = text[0].upper() + text[1:]
    return text


def normalise_brands(text: str) -> str:
    """Normalise common brand spellings. Other brand names pass through unchanged."""
    text = re.sub(r"\bcoca[\s-]*cola\b", "Coca-Cola", text, flags=re.I)
    text = re.sub(r"\bcoke\b", "Coca-Cola", text, flags=re.I)
    text = re.sub(r"\bcoca\b(?![\s-]*cola)", "Coca-Cola", text, flags=re.I)
    text = re.sub(r"\bpepsi[\s-]*cola\b", "Pepsi", text, flags=re.I)
    return text


def name_from_description(description: str) -> str:
    """Turn a vision-language model answer into a short search phrase.

    The model is asked for a plain phrase like "Nutella hazelnut spread jar".
    This function removes formatting, lead-in sentences, quotes and trailing
    scene words, and keeps the phrase intact (including brand capitalization).
    """
    text = (description or "").strip()
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    text = lines[0] if lines else ""
    text = re.sub(r"^(?:[-*\u2022]|\d+[.)])\s*", "", text)
    text = text.strip("\"'`*\u201c\u201d\u2018\u2019 ")
    text = re.sub(
        r"^(?:(?:the\s+)?(?:product|item|object|package)\s+(?:in\s+the\s+(?:image|photo|picture)\s+)?"
        r"(?:is|shows|contains|appears to be|looks like)\s+|"
        r"(?:this|it)\s+(?:is|appears to be|looks like)\s+)",
        "",
        text,
        flags=re.I,
    )
    # Keep the first sentence only.
    text = re.split(r"[.;\n]", text)[0]
    # Drop a trailing scene clause, for example "on a white background".
    text = re.split(
        r",?\s+(?:on|against|in front of|sitting|standing|placed|set|isolated)\b",
        text,
        maxsplit=1,
    )[0]
    text = re.sub(
        r"^(?:(?:a|an|the)\s+)?(?:photo|image|picture|close[- ]?up|closeup)\s+of\s+(?:(?:a|an|the)\s+)?",
        "",
        text,
        flags=re.I,
    )
    text = re.sub(r"^(?:a|an|the)\s+", "", text, flags=re.I)
    text = normalise_brands(text)
    text = re.sub(r"\s+", " ", text).strip(" ,.-")
    words = text.split()
    if len(words) > MAX_LABEL_WORDS:
        text = " ".join(words[:MAX_LABEL_WORDS]).strip(" ,.-")
    if text:
        first = text.split(" ", 1)[0]
        if first == first.lower():
            text = text[0].upper() + text[1:]
    return text


def build_prompts(label: str) -> list[str]:
    """Build text prompts for OWLv2 from a product name.

    OWLv2 treats each prompt as one class. Short variants are used so that one
    weak wording does not hide a product.
    """
    core = clean_label(label)
    if not core:
        return []
    low = re.sub(r"\s+", " ", core).strip().lower()
    candidates = [f"a photo of a {low}", f"a photo of {low}", low]
    return list(dict.fromkeys(candidates))


def _nms(boxes: np.ndarray, scores: np.ndarray, iou_threshold: float) -> list[int]:
    """Greedy non-maximum suppression. Returns kept indexes, best score first."""
    if len(boxes) == 0:
        return []
    x1, y1, x2, y2 = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
    areas = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)
    order = scores.argsort()[::-1]
    keep: list[int] = []
    while order.size > 0:
        i = int(order[0])
        keep.append(i)
        if order.size == 1:
            break
        rest = order[1:]
        xx1 = np.maximum(x1[i], x1[rest])
        yy1 = np.maximum(y1[i], y1[rest])
        xx2 = np.minimum(x2[i], x2[rest])
        yy2 = np.minimum(y2[i], y2[rest])
        inter = np.maximum(0.0, xx2 - xx1) * np.maximum(0.0, yy2 - yy1)
        iou = inter / (areas[i] + areas[rest] - inter + 1e-6)
        # Also drop boxes that are almost fully inside a stronger box: these are
        # duplicate predictions for a part of the same product.
        containment = inter / (np.minimum(areas[i], areas[rest]) + 1e-6)
        order = rest[(iou <= iou_threshold) & (containment < 0.85)]
    return keep


def pick_device() -> str:
    forced = os.environ.get("ZS_DEVICE")
    if forced:
        return forced
    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


class ShelfDetector:
    """Loads the models once and runs captioning and detection."""

    MAX_SIDE = 2048
    MIN_SIDE_PX = 8
    MIN_AREA_FRACTION = 0.0004
    MAX_AREA_FRACTION = 0.6
    NMS_IOU = 0.35
    MAX_DETECTIONS = 150

    def __init__(self) -> None:
        self.device = pick_device()
        self.ready = False
        self.status = "Loading models…"
        self.error: str | None = None
        self.product_backend = "none"
        self.product_error: str | None = None
        self._lock = threading.Lock()
        self.owl_processor: Owlv2Processor | None = None
        self.owl_model: Owlv2ForObjectDetection | None = None
        self.vlm_processor: Any = None
        self.vlm_model: Any = None
        self.blip_processor: BlipProcessor | None = None
        self.blip_model: BlipForConditionalGeneration | None = None

    def load(self) -> None:
        try:
            self.status = "Loading OWLv2 detector…"
            self.owl_processor = Owlv2Processor.from_pretrained(DETECTOR_MODEL)
            self.owl_model = (
                Owlv2ForObjectDetection.from_pretrained(DETECTOR_MODEL).to(self.device).eval()
            )
            self.status = "Loading product recognition model…"
            if not self._load_vlm():
                self.status = "Loading BLIP caption model…"
                self.blip_processor = BlipProcessor.from_pretrained(CAPTION_MODEL)
                self.blip_model = (
                    BlipForConditionalGeneration.from_pretrained(CAPTION_MODEL)
                    .to(self.device)
                    .eval()
                )
            self.product_backend = "vlm" if self.vlm_model is not None else "blip"
            self.status = "Model ready"
            self.ready = True
        except Exception as exc:  # keep the server alive so /api/health can report it
            self.error = f"{type(exc).__name__}: {exc}"
            self.status = "Model failed to load"
            raise

    def _load_vlm(self) -> bool:
        """Load the product-naming vision-language model. Returns False if unavailable."""
        if Qwen2_5_VLForConditionalGeneration is None:
            self.product_error = "Qwen2.5-VL is not available in this transformers version"
            return False
        try:
            dtype = torch.float32 if self.device == "cpu" else torch.bfloat16
            self.vlm_processor = AutoProcessor.from_pretrained(PRODUCT_MODEL)
            self.vlm_model = (
                Qwen2_5_VLForConditionalGeneration.from_pretrained(
                    PRODUCT_MODEL, dtype=dtype
                )
                .to(self.device)
                .eval()
            )
            return True
        except Exception as exc:
            self.vlm_processor = None
            self.vlm_model = None
            self.product_error = f"{type(exc).__name__}: {exc}"
            return False

    def _describe_vlm(self, image: Image.Image) -> str:
        """Ask the vision-language model to name the product in the image."""
        assert self.vlm_processor is not None and self.vlm_model is not None
        work = image
        w, h = work.size
        if max(w, h) > MAX_PRODUCT_SIDE:
            scale = MAX_PRODUCT_SIDE / max(w, h)
            work = work.resize(
                (max(1, round(w * scale)), max(1, round(h * scale))),
                Image.Resampling.LANCZOS,
            )
        messages = [
            {
                "role": "user",
                "content": [{"type": "image"}, {"type": "text", "text": PRODUCT_PROMPT}],
            }
        ]
        with self._lock, torch.inference_mode():
            prompt = self.vlm_processor.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
            inputs = self.vlm_processor(
                text=[prompt], images=[work], return_tensors="pt"
            ).to(self.device)
            if "pixel_values" in inputs:
                inputs["pixel_values"] = inputs["pixel_values"].to(
                    dtype=self.vlm_model.dtype
                )
            output = self.vlm_model.generate(**inputs, max_new_tokens=24, do_sample=False)
            new_tokens = output[:, inputs["input_ids"].shape[1]:]
            return self.vlm_processor.batch_decode(
                new_tokens, skip_special_tokens=True
            )[0].strip()

    def _caption_blip(self, image: Image.Image) -> str:
        """Fallback: describe a product image with BLIP. Returns a short caption."""
        assert self.blip_processor is not None and self.blip_model is not None
        with self._lock, torch.inference_mode():
            inputs = self.blip_processor(images=image, return_tensors="pt").to(self.device)
            output = self.blip_model.generate(**inputs, max_new_tokens=28, num_beams=4)
            return self.blip_processor.decode(output[0], skip_special_tokens=True).strip()

    def identify(self, image: Image.Image) -> tuple[str, str]:
        """Name the product in a reference image.

        Returns (label, description): the short search phrase and the raw model text.
        """
        if self.vlm_model is not None:
            description = self._describe_vlm(image)
            label = name_from_description(description)
            if label:
                return label, description
        if self.blip_model is not None:
            description = self._caption_blip(image)
            return label_from_caption(description), description
        return "", ""

    def _owl_boxes(
        self, image: Image.Image, prompts: list[str], threshold: float
    ) -> tuple[np.ndarray, np.ndarray]:
        """Run OWLv2 on one image. Returns corner boxes and scores in image pixels."""
        assert self.owl_processor is not None and self.owl_model is not None
        w, h = image.size
        with self._lock, torch.inference_mode():
            inputs = self.owl_processor(
                text=[prompts], images=image, return_tensors="pt"
            ).to(self.device)
            outputs = self.owl_model(**inputs)
            result = self.owl_processor.post_process_grounded_object_detection(
                outputs,
                threshold=threshold,
                target_sizes=torch.tensor([(h, w)], device=self.device),
                text_labels=[prompts],
            )[0]
        boxes = result["boxes"].detach().cpu().numpy().astype(np.float32)
        scores = result["scores"].detach().cpu().numpy().astype(np.float32)
        if boxes.size == 0:
            return np.zeros((0, 4), np.float32), np.zeros((0,), np.float32)
        boxes = boxes.copy()
        boxes[:, [0, 2]] = np.clip(boxes[:, [0, 2]], 0, w)
        boxes[:, [1, 3]] = np.clip(boxes[:, [1, 3]], 0, h)
        return boxes, scores

    def detect(
        self, shelf: Image.Image, label: str, threshold: float = 0.28
    ) -> list[dict[str, Any]]:
        """Find boxes that match the product label in the shelf image."""
        assert self.owl_processor is not None and self.owl_model is not None
        prompts = build_prompts(label)
        if not prompts:
            return []

        orig_w, orig_h = shelf.size
        work = shelf
        if max(orig_w, orig_h) > self.MAX_SIDE:
            scale = self.MAX_SIDE / max(orig_w, orig_h)
            new_size = (max(1, round(orig_w * scale)), max(1, round(orig_h * scale)))
            work = shelf.resize(new_size, Image.Resampling.LANCZOS)
        work_w, work_h = work.size

        # Run the model once on the full image.
        corners, scores = self._owl_boxes(work, prompts, threshold)
        if len(corners) == 0:
            return []

        # Remove tiny or huge boxes: they are almost always noise.
        widths = corners[:, 2] - corners[:, 0]
        heights = corners[:, 3] - corners[:, 1]
        area_fraction = (widths * heights) / float(work_w * work_h)
        valid = (
            (widths >= self.MIN_SIDE_PX)
            & (heights >= self.MIN_SIDE_PX)
            & (area_fraction >= self.MIN_AREA_FRACTION)
            & (area_fraction <= self.MAX_AREA_FRACTION)
        )
        corners, scores = corners[valid], scores[valid]

        keep = _nms(corners, scores, self.NMS_IOU)
        corners, scores = corners[keep], scores[keep]

        # Map boxes back to the original upload size.
        scale_x = orig_w / float(work_w)
        scale_y = orig_h / float(work_h)
        display_label = clean_label(label)

        detections: list[dict[str, Any]] = []
        for box, score in zip(corners[: self.MAX_DETECTIONS], scores[: self.MAX_DETECTIONS]):
            detections.append(
                {
                    "box": [
                        round(float(box[0]) * scale_x, 1),
                        round(float(box[1]) * scale_y, 1),
                        round(float(box[2]) * scale_x, 1),
                        round(float(box[3]) * scale_y, 1),
                    ],
                    "score": round(float(score), 4),
                    "label": display_label,
                }
            )
        return detections
