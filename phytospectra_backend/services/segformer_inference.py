"""
services/segformer_inference.py

SegFormer-B0 inference — aligned with segformer_boxfill training script.

Preprocessing matches training exactly:
  - RGN input  : build_rgn_input() → [R, G, NDVI_uint8] stacked as RGB
  - NDVI       : (NIR - Red) / (NIR + Red + 1e-6), NIR = channel index 2
  - Processor  : SegformerImageProcessor(do_resize=False, do_rescale=True,
                                         do_normalize=True)
  - Image size : resize whole image to IMG_SIZE=256 (single forward pass,
                 no tiling — matches training exactly)
  - Upsampling : bilinear upsample logits back to original resolution

Post-processing (inference-only enhancements, not in training loop):
  V5.1 — Global NDVI background removal  (pixels below threshold → IGNORE_LABEL)
  V5.2 — Largest-component background filtering  (small bg blobs reassigned)

Both post-processing steps are optional and can be toggled via run_segformer()
arguments.  Set ndvi_threshold=None to skip V5.1 entirely.
"""

from __future__ import annotations

import logging
import time
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from transformers import (
    SegformerForSemanticSegmentation,
    SegformerImageProcessor,
)

from core.config import settings

logger = logging.getLogger(__name__)

_BACKEND_ROOT = Path(__file__).resolve().parent.parent

# ── Constants — must match training script exactly ────────────────────────────
_SEGFORMER_BACKBONE = "nvidia/mit-b0"
_MODEL_PATH         = _BACKEND_ROOT / "models" / "segformer_b0_boxfill.pt"
_IMG_SIZE           = 256          # matches IMG_SIZE in training script
_NUM_LABELS         = 2
_DEVICE             = "cuda" if torch.cuda.is_available() else "cpu"
IGNORE_LABEL        = 255          # matches IGNORE_INDEX in training script

_SEG_CLASSES: dict[int, str] = {0: "healthy", 1: "stressed"}

# Colour palette — matches training script PALETTE exactly
_PALETTE: dict[int, tuple[int, int, int]] = {
    0: (46,  204, 113),   # healthy  — green
    1: (231,  76,  60),   # stressed — red
}
_BACKGROUND_COLOUR = (255, 255, 255)   # background / ignored pixels → white

# RGN channel indices — matches training script constants
_RGN_RED_IDX = 0
_RGN_NIR_IDX = 2   # blue slot holds NIR in RGN imagery

# ── V5.1 — Global NDVI background threshold ───────────────────────────────────
# Pixels with NDVI < this value are treated as background.
# Tune for your dataset; 0.10 suits dense canopy.
# Pass ndvi_threshold=None to run_segformer() to disable entirely.
NDVI_VEGETATION_THR: float = 0.10


# ── Preprocessing helpers — exact copies from training script ─────────────────

def _compute_ndvi_rgn(arr: np.ndarray) -> np.ndarray:
    """arr: H×W×C float32.  NIR is in the blue slot (channel index 2)."""
    red = arr[:, :, _RGN_RED_IDX].astype(np.float32)
    nir = arr[:, :, _RGN_NIR_IDX].astype(np.float32)
    return ((nir - red) / (nir + red + 1e-6)).clip(-1.0, 1.0)


def _ndvi_to_uint8(ndvi: np.ndarray) -> np.ndarray:
    return ((ndvi + 1.0) * 127.5).clip(0, 255).astype(np.uint8)


def _build_rgn_input(arr: np.ndarray) -> np.ndarray:
    """
    Convert raw image array → 3-channel uint8 [R, G, NDVI_uint8].
    Identical to build_rgn_input() in the training script.
    """
    ndvi_u8 = _ndvi_to_uint8(_compute_ndvi_rgn(arr))
    return np.stack([
        arr[:, :, _RGN_RED_IDX].clip(0, 255).astype(np.uint8),
        arr[:, :, 1            ].clip(0, 255).astype(np.uint8),
        ndvi_u8,
    ], axis=-1)


def _open_as_rgn_pil(
    image_path: str,
) -> tuple[Image.Image, np.ndarray, np.ndarray]:
    """
    Open an image (TIFF or standard RGB), apply RGN preprocessing.

    Returns
    -------
    pil_img : PIL RGB image with channels [R, G, NDVI_uint8]
    arr     : raw float32 array (H×W×3)
    ndvi    : float32 NDVI map (H×W), range [-1, 1]
    """
    path = Path(image_path)

    # Try tifffile first (handles multi-band TIFFs)
    try:
        import tifffile
        arr = tifffile.imread(str(path)).astype(np.float32)
        if arr.ndim == 2:
            arr = np.stack([arr, arr, arr], axis=-1)
        if arr.ndim == 3 and arr.shape[0] in (1, 3):
            arr = np.transpose(arr, (1, 2, 0))
        arr = arr[:, :, :3]
    except Exception:
        arr = np.array(Image.open(path).convert("RGB")).astype(np.float32)

    ndvi      = _compute_ndvi_rgn(arr)
    rgn_uint8 = _build_rgn_input(arr)
    return Image.fromarray(rgn_uint8, mode="RGB"), arr, ndvi


# ── Model loader — singleton, thread-safe via lru_cache ──────────────────────

@lru_cache(maxsize=1)
def _load_segformer() -> tuple[
    SegformerForSemanticSegmentation, SegformerImageProcessor
]:
    if not _MODEL_PATH.exists():
        raise FileNotFoundError(
            f"SegFormer weights not found at {_MODEL_PATH.resolve()}.\n"
            "Run the training script and place segformer_b0_boxfill.pt "
            "in the models/ folder."
        )
    logger.info("Loading SegFormer from %s on %s", _MODEL_PATH, _DEVICE)

    # Processor — must match training script settings exactly
    processor = SegformerImageProcessor.from_pretrained(
        _SEGFORMER_BACKBONE,
        do_resize    = False,
        do_rescale   = True,
        do_normalize = True,
    )

    # Model architecture — identical to training
    model = SegformerForSemanticSegmentation.from_pretrained(
        _SEGFORMER_BACKBONE,
        num_labels              = _NUM_LABELS,
        id2label                = _SEG_CLASSES,
        label2id                = {v: k for k, v in _SEG_CLASSES.items()},
        ignore_mismatched_sizes = True,
    )

    # Load weights
    state = torch.load(_MODEL_PATH, map_location=_DEVICE)
    if isinstance(state, dict) and "model_state_dict" in state:
        state = state["model_state_dict"]
    model.load_state_dict(state, strict=False)
    model.to(_DEVICE).eval()

    logger.info("SegFormer model ready (%s)", _DEVICE)
    return model, processor


def preload_segformer() -> None:
    """Warm up model at app startup so the first request is fast."""
    _load_segformer()


# ── Core inference — single resize + forward pass ────────────────────────────
# Matches training: whole image resized to IMG_SIZE=256, one forward pass,
# logits bilinearly upsampled back to original resolution.

@torch.no_grad()
def _run_forward(pil_img: Image.Image) -> np.ndarray:
    """
    Resize pil_img to _IMG_SIZE, run SegFormer, upsample predictions to
    the original image dimensions.

    Parameters
    ----------
    pil_img : PIL RGB image (channels must already be [R, G, NDVI_uint8])

    Returns
    -------
    class_map : H×W uint8 array of predicted class indices (0 or 1)
    """
    model, processor = _load_segformer()
    orig_W, orig_H = pil_img.size

    # Resize to training resolution — identical to SegDataset.__getitem__
    pil_resized = pil_img.resize((_IMG_SIZE, _IMG_SIZE), Image.BILINEAR)

    # Encode — do_resize=False so the processor won't resize again
    encoding     = processor(images=pil_resized, return_tensors="pt",
                             do_resize=False)
    pixel_values = encoding["pixel_values"].to(_DEVICE)    # (1, 3, 256, 256)

    # Forward pass
    logits = model(pixel_values=pixel_values).logits       # (1, 2, 64, 64)

    # Upsample logits to original resolution — same as predict_segmentation()
    logits_up = F.interpolate(
        logits,
        size          = (orig_H, orig_W),
        mode          = "bilinear",
        align_corners = False,
    )                                                       # (1, 2, H, W)

    class_map = logits_up.argmax(dim=1).squeeze(0).cpu().numpy()
    return class_map.astype(np.uint8)


# ── V5.1 — Global NDVI background removal ────────────────────────────────────

def _apply_ndvi_background_mask(
    class_map : np.ndarray,
    ndvi      : np.ndarray,
    threshold : float = NDVI_VEGETATION_THR,
) -> np.ndarray:
    """
    Set pixels with NDVI < threshold to IGNORE_LABEL (255).
    These are soil, shadow, or sky pixels that the model should not classify.

    Parameters
    ----------
    class_map : H×W uint8 predicted class indices
    ndvi      : H×W float32 NDVI, range [-1, 1]
    threshold : NDVI cut-off (raise to 0.15–0.20 for heavy bare-soil scenes)

    Returns
    -------
    masked class_map with background pixels = IGNORE_LABEL
    """
    masked              = class_map.copy()
    background          = ndvi < threshold
    masked[background]  = IGNORE_LABEL
    logger.debug(
        "NDVI mask: %d / %d px removed (%.1f%%)",
        int(background.sum()), background.size, 100.0 * background.mean(),
    )
    return masked


# ── V5.2 — Largest-component background filtering ────────────────────────────

def _keep_largest_background(class_map: np.ndarray) -> np.ndarray:
    """
    Keep only the single largest connected region of IGNORE_LABEL pixels.
    Smaller isolated background blobs are reassigned to the nearest
    vegetation class (0 or 1) using a fast distance transform.

    This removes noise specks that passed the NDVI threshold but are clearly
    not part of the dominant continuous background region.

    Parameters
    ----------
    class_map : H×W uint8 array where IGNORE_LABEL=255 marks background

    Returns
    -------
    Updated class_map with small background blobs reassigned.
    """
    from scipy.ndimage import label as ndi_label, distance_transform_edt

    binary = (class_map == IGNORE_LABEL).astype(np.uint8)
    labeled, num_features = ndi_label(binary)

    if num_features <= 1:
        return class_map   # zero or one background region — nothing to clean

    # Identify the largest connected background component
    sizes             = np.bincount(labeled.ravel())
    sizes[0]          = 0               # label-0 is the foreground
    largest_lbl       = int(sizes.argmax())

    # Small background blobs = all background except the largest component
    small_bg_mask = (labeled > 0) & (labeled != largest_lbl)
    if not small_bg_mask.any():
        return class_map

    # Reassign small blobs to nearest non-small-background pixel
    _, indices = distance_transform_edt(small_bg_mask, return_indices=True)
    nearest_y, nearest_x = indices

    result = class_map.copy()
    result[small_bg_mask] = class_map[nearest_y[small_bg_mask],
                                      nearest_x[small_bg_mask]]

    # Safety: if any remapped pixel is still IGNORE_LABEL, default to class 0
    still_ignore = (result == IGNORE_LABEL) & small_bg_mask
    if still_ignore.any():
        result[still_ignore] = 0

    logger.debug(
        "Largest-bg filter: %d blob(s) removed, %d px reassigned",
        num_features - 1, int(small_bg_mask.sum()),
    )
    return result


# ── Colourisation and statistics ──────────────────────────────────────────────

def _colourise(class_map: np.ndarray) -> Image.Image:
    """
    Convert a class index map to an RGB colour image.
    IGNORE_LABEL pixels are rendered as white (background).
    """
    H, W  = class_map.shape
    rgb   = np.full((H, W, 3), 255, dtype=np.uint8)  # white = background
    for cls_idx, colour in _PALETTE.items():
        rgb[class_map == cls_idx] = colour
    return Image.fromarray(rgb, "RGB")


def _label_counts(class_map: np.ndarray) -> dict[str, int]:
    unique, counts = np.unique(class_map, return_counts=True)
    return {str(int(u)): int(c) for u, c in zip(unique, counts)}


def _compute_stats(class_map: np.ndarray) -> dict[str, Any]:
    """
    Compute vegetation health statistics.
    Background pixels (IGNORE_LABEL) are excluded from all percentages so
    results reflect vegetation only, not the full image footprint.
    """
    veg_mask  = class_map != IGNORE_LABEL
    total_veg = int(veg_mask.sum())

    healthy   = int((class_map == 0).sum())
    stressed  = int((class_map == 1).sum())
    bg        = int((class_map == IGNORE_LABEL).sum())

    health_pct   = round(healthy  / total_veg * 100, 2) if total_veg > 0 else 0.0
    stressed_pct = round(stressed / total_veg * 100, 2) if total_veg > 0 else 0.0
    confidence   = round(max(healthy, stressed) / total_veg, 4) if total_veg > 0 else 0.0

    return {
        "healthy_pixel_count":    healthy,
        "stressed_pixel_count":   stressed,
        "background_pixel_count": bg,
        "vegetation_pixel_count": total_veg,
        "health_percentage":      health_pct,
        "stressed_percentage":    stressed_pct,
        "health_score":           health_pct,    # 0–100 float
        "stress_class":           "healthy" if healthy >= stressed else "stressed",
        "confidence":             confidence,
        "ndvi_threshold_used":    NDVI_VEGETATION_THR,
    }


# ── Public API ────────────────────────────────────────────────────────────────

def run_segformer(
    image_path     : str,
    ndvi_threshold : float | None = NDVI_VEGETATION_THR,
    filter_bg_blobs: bool = True,
) -> dict[str, Any]:
    """
    Run SegFormer segmentation on a single image file.

    Preprocessing and forward-pass logic are identical to the box-fill
    training script (segformer_boxfill).  Optional post-processing steps
    (NDVI background removal and largest-component filtering) can be toggled.

    Parameters
    ----------
    image_path      : path to the input image (TIFF or standard format)
    ndvi_threshold  : NDVI cut-off for background removal.
                      Pass None to skip the NDVI mask entirely.
                      Raise to 0.15–0.20 for images with heavy bare-soil.
    filter_bg_blobs : if True, discard small disconnected background blobs
                      (V5.2 patch).  Only applied when ndvi_threshold is set.

    Returns
    -------
    dict with keys:
        class_map              np.ndarray  H×W uint8, 255 = background
        mask_image             PIL.Image   RGB colourised, white = background
        label_counts           dict        {"0": int, "1": int, "255": int}
        healthy_pixel_count    int
        stressed_pixel_count   int
        background_pixel_count int
        vegetation_pixel_count int
        health_percentage      float       over vegetation pixels only
        stressed_percentage    float       over vegetation pixels only
        health_score           float       0–100
        stress_class           str         "healthy" or "stressed"
        confidence             float
        ndvi_threshold_used    float | None
    """
    # 1. Load image → RGN PIL + raw float array + NDVI map
    pil_img, _arr, ndvi = _open_as_rgn_pil(image_path)

    # 2. Single forward pass — resize to 256, upsample back to original size
    t0 = time.perf_counter()
    class_map = _run_forward(pil_img)
    logger.info(
        "run_segformer inference %.2fs | %s | original size: %dx%d",
        time.perf_counter() - t0, image_path, *pil_img.size,
    )

    # 3. V5.1 — optional NDVI-based background masking
    if ndvi_threshold is not None:
        class_map = _apply_ndvi_background_mask(
            class_map, ndvi, threshold=ndvi_threshold
        )

        # 4. V5.2 — optional largest-component background filtering
        if filter_bg_blobs:
            class_map = _keep_largest_background(class_map)

    # 5. Colourise + compute statistics
    mask_image = _colourise(class_map)
    stats      = _compute_stats(class_map)

    return {
        "class_map":    class_map,
        "mask_image":   mask_image,
        "label_counts": _label_counts(class_map),
        **stats,
    }


# ── Convenience: visualise a single image (mirrors predict_segmentation) ─────

def visualise_prediction(
    image_path : str,
    label_path : str | None = None,
    save_path  : str | None = None,
) -> np.ndarray:
    """
    Run inference on one image and display (or save) a three-panel figure:
    RGN image | segmentation mask | overlay.

    Mirrors predict_segmentation() from the training script, including
    optional YOLO bounding-box overlay.

    Parameters
    ----------
    image_path : path to the input image
    label_path : optional YOLO .txt label file for box overlay
    save_path  : if given, save the figure to this path instead of displaying

    Returns
    -------
    pred_mask : H×W uint8 class index array
    """
    import matplotlib.pyplot as plt
    import matplotlib.patches as mpatches

    result    = run_segformer(image_path)
    pred_mask = result["class_map"]
    pil_img, arr, _ = _open_as_rgn_pil(image_path)
    orig_W, orig_H  = pil_img.size

    colour_map = _PALETTE
    colour_img = np.zeros((orig_H, orig_W, 3), dtype=np.uint8)
    for cls_id, rgb in colour_map.items():
        colour_img[pred_mask == cls_id] = rgb

    display = arr[:, :, :3].clip(0, 255).astype(np.uint8)
    overlay = (0.45 * colour_img + 0.55 * display).astype(np.uint8)

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    axes[0].imshow(display);                  axes[0].set_title("RGN image")
    axes[1].imshow(colour_img);               axes[1].set_title("Segmentation mask")
    axes[2].imshow(Image.fromarray(overlay)); axes[2].set_title("Overlay")
    for ax in axes:
        ax.axis("off")

    patches = [
        mpatches.Patch(
            color  = tuple(c / 255 for c in colour_map[i]),
            label  = _SEG_CLASSES[i],
        )
        for i in sorted(colour_map)
    ]
    axes[2].legend(handles=patches, loc="lower right", fontsize=9)

    # Optional YOLO box overlay
    if label_path and Path(label_path).exists():
        def _parse_yolo(lp: str):
            boxes = []
            with open(lp, encoding="utf-8") as f:
                for line in f:
                    parts = line.strip().split()
                    if len(parts) == 5:
                        cls, cx, cy, bw, bh = parts
                        boxes.append((int(cls), float(cx), float(cy),
                                      float(bw), float(bh)))
            return boxes

        for ax in axes:
            for cls, cx, cy, bw, bh in _parse_yolo(label_path):
                x1 = int((cx - bw / 2) * orig_W)
                y1 = int((cy - bh / 2) * orig_H)
                x2 = int((cx + bw / 2) * orig_W)
                y2 = int((cy + bh / 2) * orig_H)
                ax.add_patch(mpatches.Rectangle(
                    (x1, y1), x2 - x1, y2 - y1,
                    linewidth=2, edgecolor="yellow", facecolor="none",
                ))

    plt.suptitle(Path(image_path).name, fontweight="bold")
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=120, bbox_inches="tight")
        print(f"Saved -> {save_path}")
    else:
        plt.show()

    total_px = pred_mask.size
    for c in range(_NUM_LABELS):
        n = int((pred_mask == c).sum())
        print(f"  {_SEG_CLASSES[c]:10s}: {n:>8,} px  ({100 * n / total_px:.1f}%)")
    bg_n = int((pred_mask == IGNORE_LABEL).sum())
    print(f"  {'background':10s}: {bg_n:>8,} px  ({100 * bg_n / total_px:.1f}%)")

    return pred_mask