"""
SAM2 + Gemini Parcel Classification — Core Module

Shared logic used by both the batch pipeline (classify-parcel-gemini.py)
and the single-parcel entry point (classify-parcel-single.py).
"""

from __future__ import annotations

import json, os, sys, time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

# ---------------------------------------------------------------------------
# Classes
# ---------------------------------------------------------------------------

CLASSES = [
    "house",                    # 0
    "shed",                     # 1
    "tree",                     # 2
    "swimming pool",            # 3
    "road or driveway",         # 4
    "grass or field",           # 5
    "car",                      # 6
    "creek drain or river",     # 7
    "crops or vegetable patch", # 8
    "shadow",                   # 9
]
N_CLASSES     = len(CLASSES)
BACKGROUND_ID = N_CLASSES

# ---------------------------------------------------------------------------
# Merged Group Classes (for dual-level YOLO training)
# ---------------------------------------------------------------------------

MERGED_CLASS_NAMES = [
    "house_group",              # 10
    "shed_group",               # 11
    "tree_group",               # 12
    "pool_group",               # 13
    "driveway_group",           # 14
    "grass_group",              # 15
    "car_group",                # 16
    "water_group",              # 17
    "crops_group",              # 18
    "shadow_group",             # 19
]
ALL_YOLO_CLASSES = CLASSES + MERGED_CLASS_NAMES
N_YOLO_CLASSES   = len(ALL_YOLO_CLASSES)

# Which individual class IDs should be merged into groups
MERGEABLE_CLASS_IDS = {0, 1, 2, 3, 4, 5, 8}  # house, shed, tree, pool, road, grass, crops

# Per-class dilation radius (pixels) for adjacency detection during merge
MERGE_DILATE_MAP = {
    0: 3,   # house — small gap bridging
    1: 3,   # shed
    2: 5,   # tree — canopies may have larger gaps
    3: 2,   # pool — tight, rarely merges
    4: 5,   # road/driveway — connect segments
    5: 5,   # grass — connect lawn areas
    8: 3,   # crops
}

LABEL_COLORS = {
    "house":                    (255,  70,  70),
    "shed":                     (255, 170,  30),
    "tree":                     ( 34, 197,  94),
    "swimming pool":            ( 59, 130, 246),
    "road or driveway":         (148, 163, 184),
    "grass or field":           (134, 239, 172),
    "car":                      (251, 191,  36),
    "creek drain or river":     ( 96, 165, 250),
    "crops or vegetable patch": (163, 230,  53),
    "shadow":                   ( 40,  40,  40),
}

LABEL_SHORT = {
    "house":                    "HOUSE",
    "shed":                     "SHED",
    "tree":                     "TREE",
    "swimming pool":            "POOL",
    "road or driveway":         "PAVE",
    "grass or field":           "GRASS",
    "car":                      "CAR",
    "creek drain or river":     "WATER",
    "crops or vegetable patch": "CROPS",
    "shadow":                   "SHADOW",
}

# ---------------------------------------------------------------------------
# SAM Config
# ---------------------------------------------------------------------------

SAM_MODEL        = "sam3.pt"       # "sam2.1_l.pt" or "sam3.pt"
USE_SAM3         = SAM_MODEL.startswith("sam3")
GRID_SCALES      = [14]            # SAM2 only — grid point density
MIN_AREA_RATIO   = 0.005
MAX_AREA_RATIO   = 0.90
IOU_DEDUP_THRESH = 0.85

# SAM3 text prompts → (class_id, per-class conf threshold)
# "building roof" detects 3x more roof pixels than "house roof" on light-colored roofs
SAM3_PROMPTS = {
    "building roof":         (0, 0.25),   # house — "building roof" > "house roof" for varied roof colors
    "shed":                  (1, 0.15),   # shed — "shed" is more precise than "shed roof"
    "tree":                  (2, 0.25),   # tree — "tree" detects 2-3x more than "tree canopy"
    "swimming pool":         (3, 0.20),   # pool — small, easily missed
    "driveway":              (4, 0.25),   # road or driveway
    "grass lawn":            (5, 0.25),   # grass or field
    "car":                   (6, 0.20),   # car — preserve legacy class coverage in SAM3 output
    "shadow":                (9, 0.15),   # shadow — useful for diagnostics and downstream area summaries
}

# ---------------------------------------------------------------------------
# Gemini Config
# ---------------------------------------------------------------------------

GEMINI_MODEL   = "gemini-3.1-flash-lite-preview"
BATCH_SIZE     = 16
CONF_THRESHOLD = 0.75

# ---------------------------------------------------------------------------
# Device
# ---------------------------------------------------------------------------

import torch
DEVICE = "mps" if torch.backends.mps.is_available() else (
         "cuda" if torch.cuda.is_available() else "cpu")

# ---------------------------------------------------------------------------
# SAM Model (SAM2 or SAM3)
# ---------------------------------------------------------------------------

_sam = None
_sam3_predictor = None

def load_sam():
    global _sam
    if _sam is None:
        from ultralytics import SAM
        print(f"Loading {SAM_MODEL}...", end="", flush=True, file=sys.stderr)
        _sam = SAM(SAM_MODEL)
        _sam.to(DEVICE)
        print(f" done ({DEVICE})", file=sys.stderr)
    return _sam

def load_sam3_predictor():
    global _sam3_predictor
    if _sam3_predictor is None:
        from ultralytics.models.sam import SAM3SemanticPredictor
        # CPU is faster for subprocess-per-parcel because MPS model loading is slow
        # (~6s GPU transfer per cold start). MPS only wins with a persistent server.
        # verbose=False suppresses Ultralytics banner/inference logs to stdout
        # (critical — stdout is parsed as JSON by the TypeScript bridge)
        print(f"Loading SAM3 predictor (cpu)...", end="", flush=True, file=sys.stderr)
        _sam3_predictor = SAM3SemanticPredictor(overrides=dict(
            conf=0.25, task="segment", mode="predict", model=SAM_MODEL,
            device="cpu", save=False, verbose=False,
            imgsz=644,
        ))
        print(f" done", file=sys.stderr)
    return _sam3_predictor


# ---------------------------------------------------------------------------
# Segment dataclass
# ---------------------------------------------------------------------------

@dataclass
class Segment:
    id:          int
    mask:        np.ndarray   # bool H×W
    bbox:        tuple        # x1, y1, x2, y2 (pixel)
    area_px:     int
    area_ratio:  float
    class_id:    int   = BACKGROUND_ID
    class_name:  str   = "background"
    confidence:  float = 0.0
    accepted:    bool  = False


# ---------------------------------------------------------------------------
# SegmentMergeGroup dataclass
# ---------------------------------------------------------------------------

@dataclass
class SegmentMergeGroup:
    class_id:      int
    class_name:    str
    seg_indices:   list[int]
    total_area_px: int
    bbox:          tuple = None   # (x1, y1, x2, y2) union bounding box
    is_primary:    bool = False   # for house groups: largest = primary
    outline:       list[tuple] = None  # smoothed polygon [(x,y), ...]

# Backward-compatible alias
BuildingGroup = SegmentMergeGroup


# ---------------------------------------------------------------------------
# SAM2 Segmentation
# ---------------------------------------------------------------------------

def _bbox_iou(a: tuple, b: tuple) -> float:
    ix1 = max(a[0], b[0]); iy1 = max(a[1], b[1])
    ix2 = min(a[2], b[2]); iy2 = min(a[3], b[3])
    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    if inter == 0:
        return 0.0
    area_a = (a[2] - a[0]) * (a[3] - a[1])
    area_b = (b[2] - b[0]) * (b[3] - b[1])
    return inter / (area_a + area_b - inter)


def _run_sam_grid(sam, img_path: str, W: int, H: int, grid_n: int) -> list[np.ndarray]:
    pts, lbs = [], []
    for gy in range(1, grid_n + 1):
        for gx in range(1, grid_n + 1):
            pts.append([int(W * gx / (grid_n + 1)), int(H * gy / (grid_n + 1))])
            lbs.append(1)
    results = sam(
        img_path,
        points=pts,
        labels=lbs,
        device=DEVICE,
        verbose=False,
        retina_masks=True,
    )
    if not results or results[0].masks is None:
        return []
    return [m > 0.5 for m in results[0].masks.data.cpu().numpy()]


def segment_image(img_path: Path, W: int, H: int) -> list[Segment]:
    sam      = load_sam()
    img_area = W * H

    all_masks: list[np.ndarray] = []
    for grid_n in GRID_SCALES:
        all_masks.extend(_run_sam_grid(sam, str(img_path), W, H, grid_n))

    raw: list[Segment] = []
    for i, m in enumerate(all_masks):
        area_px    = int(m.sum())
        area_ratio = area_px / img_area
        if area_ratio < MIN_AREA_RATIO or area_ratio > MAX_AREA_RATIO:
            continue
        rows_any = m.any(axis=1)
        cols_any = m.any(axis=0)
        if not rows_any.any():
            continue
        ys = np.where(rows_any)[0]; xs = np.where(cols_any)[0]
        y1, y2 = int(ys[0]), int(ys[-1])
        x1, x2 = int(xs[0]), int(xs[-1])
        raw.append(Segment(id=i, mask=m, bbox=(x1, y1, x2, y2),
                           area_px=area_px, area_ratio=area_ratio))

    if not raw:
        return []

    raw.sort(key=lambda s: s.area_px, reverse=True)
    keep: list[Segment] = []
    for seg in raw:
        if all(_bbox_iou(seg.bbox, k.bbox) < IOU_DEDUP_THRESH for k in keep):
            keep.append(seg)

    for i, seg in enumerate(keep):
        seg.id = i
    return keep


# ---------------------------------------------------------------------------
# SAM3 Segmentation (text-prompted — segments + classifies in one pass)
# ---------------------------------------------------------------------------

def segment_image_sam3(img_path: Path, W: int, H: int) -> list[Segment]:
    """Use SAM3 text prompts to segment and classify in a single pass.

    Runs each prompt sequentially for per-class confidence thresholds.
    Resolves pixel-level overlaps: highest confidence wins.
    """
    predictor = load_sam3_predictor()
    predictor.set_image(str(img_path))
    img_area = W * H

    all_segs: list[Segment] = []
    seg_id = 0

    for prompt_text, (class_id, class_conf) in SAM3_PROMPTS.items():
        try:
            results = predictor(text=[prompt_text])
        except Exception as e:
            print(f"    SAM3 prompt '{prompt_text}' failed: {e}", file=sys.stderr)
            continue

        if not results or results[0].masks is None:
            continue

        masks = results[0].masks.data.cpu().numpy()
        confs = results[0].boxes.conf.cpu().numpy() if results[0].boxes is not None else [0.8] * len(masks)

        for mask_tensor, conf in zip(masks, confs):
            conf_f = float(conf)
            if conf_f < class_conf:
                continue

            m = mask_tensor > 0.5
            area_px = int(m.sum())
            area_ratio = area_px / img_area

            if area_ratio < MIN_AREA_RATIO or area_ratio > MAX_AREA_RATIO:
                continue

            rows_any = m.any(axis=1)
            cols_any = m.any(axis=0)
            if not rows_any.any():
                continue
            ys = np.where(rows_any)[0]; xs = np.where(cols_any)[0]
            y1, y2 = int(ys[0]), int(ys[-1])
            x1, x2 = int(xs[0]), int(xs[-1])

            seg = Segment(
                id=seg_id, mask=m, bbox=(x1, y1, x2, y2),
                area_px=area_px, area_ratio=area_ratio,
                class_id=class_id,
                class_name=CLASSES[class_id],
                confidence=conf_f,
                accepted=True,
            )
            all_segs.append(seg)
            seg_id += 1

    # Resolve pixel-level overlaps: structural classes (buildings, sheds, pools)
    # always win over ground-cover classes (grass, driveway, tree) on contested
    # pixels, because SAM3 often gives grass higher raw confidence on light-colored
    # roofs. Within the same priority tier, highest confidence wins.
    STRUCTURAL_CLASSES = {0, 1, 3}  # house, shed, pool — hard structures
    PRIORITY_BOOST = 1.0            # added to structural class confidence for overlap

    if len(all_segs) > 1:
        conf_map = np.zeros((H, W), dtype=np.float32)
        owner_map = np.full((H, W), -1, dtype=np.int32)

        # Sort by effective confidence ascending so higher overwrites
        def _effective_conf(seg):
            return seg.confidence + (PRIORITY_BOOST if seg.class_id in STRUCTURAL_CLASSES else 0)

        for seg in sorted(all_segs, key=_effective_conf):
            eff = _effective_conf(seg)
            better = seg.mask & (eff > conf_map)
            conf_map[better] = eff
            owner_map[better] = seg.id

        # Update masks to non-overlapping regions
        for seg in all_segs:
            seg.mask = owner_map == seg.id
            seg.area_px = int(seg.mask.sum())
            if seg.area_px == 0:
                seg.accepted = False
                continue
            rows_any = seg.mask.any(axis=1)
            cols_any = seg.mask.any(axis=0)
            ys = np.where(rows_any)[0]; xs = np.where(cols_any)[0]
            seg.bbox = (int(xs[0]), int(ys[0]), int(xs[-1]), int(ys[-1]))
            seg.area_ratio = seg.area_px / img_area

    # Filter out empty segments and re-index
    keep = [s for s in all_segs if s.accepted and s.area_px > 0]
    for i, seg in enumerate(keep):
        seg.id = i
    return keep


# ---------------------------------------------------------------------------
# Masked Crop + Gemini Classification
# ---------------------------------------------------------------------------

def make_masked_crop(img_np: np.ndarray, seg: Segment,
                     context_ratio: float = 0.5) -> Image.Image:
    """Create a crop with the segment highlighted and surrounding context dimmed.

    The segment itself is shown at full brightness with a cyan boundary outline.
    Surrounding context is shown at 40% brightness so Gemini can see shadows,
    nearby structures, and spatial cues while knowing exactly what to classify.
    """
    H, W = img_np.shape[:2]
    x1, y1, x2, y2 = seg.bbox
    bw, bh = x2 - x1, y2 - y1

    # Expand crop by context_ratio around the segment bbox
    pad_x = int(bw * context_ratio)
    pad_y = int(bh * context_ratio)
    cx1 = max(0, x1 - pad_x);  cy1 = max(0, y1 - pad_y)
    cx2 = min(W, x2 + pad_x);  cy2 = min(H, y2 + pad_y)

    crop = img_np[cy1:cy2, cx1:cx2].copy()
    mask_crop = seg.mask[cy1:cy2, cx1:cx2]

    # Dim context: outside segment → 40% brightness
    crop[~mask_crop] = (crop[~mask_crop] * 0.4).astype(np.uint8)

    # Draw cyan boundary outline around segment
    from scipy.ndimage import binary_dilation, binary_erosion
    outline = binary_dilation(mask_crop, iterations=1) & ~binary_erosion(mask_crop, iterations=1)
    crop[outline] = [0, 255, 255]  # cyan

    return Image.fromarray(crop)


_GEMINI_PROMPT = """\
You are classifying aerial image segments for a computer vision training dataset.
These are crops from satellite/aerial photography (~5 cm/pixel) of residential parcels in Australia.

Each image shows one segment highlighted at full brightness with a CYAN outline border.
The surrounding area is dimmed (darker) to provide spatial context — shadows, nearby structures,
and terrain cues are visible. You MUST classify ONLY the highlighted segment inside the cyan border.
Ignore everything in the dimmed surrounding area.

Classify each segment into exactly one of these categories:

  0: house         — the main residential building roof visible from above (brick, tile, metal, concrete,
                     or Colorbond). The roof surface itself, not shadows cast by the roof.
                     DO NOT classify as house: dark shadow areas beside or under a building, ground-level
                     areas adjacent to walls, or any region that is clearly a shadow rather than a roof surface.
  1: shed          — small outbuilding, garage, carport roof, pergola, or any secondary roofed structure
  2: tree          — tree canopy (leafy, circular/irregular, casts shadows; may appear dark green or olive)
  3: swimming pool — a MAN-MADE pool filled with WATER. Must show actual water: bright blue/cyan/turquoise
                     LIQUID, typically rectangular or kidney-shaped with a solid coping border.
                     DO NOT classify as pool: rooftops (even blue/dark ones), shadows, driveways,
                     paved surfaces, dark asphalt, tarps, or any solid dry surface. If you are not
                     certain you are seeing actual water in a pool, assign background instead.
  4: road or driveway — sealed road, concrete or asphalt driveway, paved courtyard
  5: grass or field   — lawn, grass, bare earth, or unbuilt open land
  6: car           — vehicle visible on driveway or road
  7: creek drain or river — natural or engineered watercourse; water in a channel or drain
  8: crops or vegetable patch — cultivated garden rows, raised veggie beds, market garden plots,
                     vineyard rows, orchard rows, or any area showing organised planting patterns
  9: shadow        — dark shadow cast by a building, tree, or other structure onto the ground
  10: background / none of the above

CRITICAL — Distinguishing TREE (2) from GRASS (5):
Use the dimmed context area to check for these cues:
  TREE indicators:
    - Casts a visible SHADOW on the ground nearby (look in the dimmed area for dark shadow patches)
    - Irregular, rounded, bumpy canopy edges (not straight lawn edges)
    - Varied texture within the segment — mix of light and dark patches, branch gaps, depth variation
    - Darker green or olive tones compared to surrounding lawn
    - 3D appearance — the canopy has visible depth/volume from above
  GRASS indicators:
    - NO shadow cast nearby — flat on the ground
    - Uniform, smooth colour and texture across the entire segment
    - Lighter, brighter green (well-maintained lawn) or uniform brown (dry grass/bare earth)
    - Straight or geometric edges (follows fence lines, paths, or lot boundaries)
    - Completely flat — no depth variation, no bumps
  When in doubt: if the segment has uniform flat texture with no nearby shadow → grass.
  If it has irregular bumpy texture with a shadow visible in the dimmed area → tree.

Respond with a JSON array, one entry per image (in order):
[{"class_id": 0, "confidence": 0.92}, ...]

Rules:
- Only assign a non-background class if you are confident (>= 0.75)
- confidence must be between 0.0 and 1.0
- The array must have exactly as many entries as there are images
- Shadows are NOT houses — if a segment is mostly dark/black shadow, classify as shadow
- Parallel rows of plants (vineyard, orchard) are crops, not house roofs
"""


_gemini_client = None

def load_gemini():
    global _gemini_client
    if _gemini_client is not None:
        return _gemini_client
    gemini_key = os.environ.get("GEMINI_API_KEY", "")
    if not gemini_key:
        sys.exit("GEMINI_API_KEY not set")
    try:
        from google import genai
    except ImportError:
        sys.exit("Missing: pip install google-genai")
    _gemini_client = genai.Client(api_key=gemini_key)
    return _gemini_client


def _call_gemini(crops: list[Image.Image]) -> list[dict]:
    client = load_gemini()
    fallback = [{"class_id": BACKGROUND_ID, "confidence": 0.0} for _ in crops]
    for attempt in range(3):
        try:
            # Build contents: prompt text + PIL images
            contents = [_GEMINI_PROMPT] + crops
            response = client.models.generate_content(
                model=GEMINI_MODEL,
                contents=contents,
                config={"temperature": 0.1, "max_output_tokens": 2048},
            )
            finish_reason = "none"
            candidates = getattr(response, "candidates", None)
            if candidates:
                finish_reason = getattr(candidates[0], "finish_reason", "unknown")

            try:
                text = response.text
            except Exception:
                text = None

            if not text or not text.strip():
                raise ValueError(f"Empty/blocked response (finish_reason={finish_reason})")

            text = text.strip()
            if text.startswith("```"):
                parts = text.split("```")
                text  = parts[1].lstrip("json").strip() if len(parts) > 1 else text
            results = json.loads(text)
            if not isinstance(results, list):
                return fallback
            while len(results) < len(crops):
                results.append({"class_id": BACKGROUND_ID, "confidence": 0.0})
            return results[:len(crops)]
        except Exception as e:
            if attempt < 2:
                time.sleep(2 ** attempt)
            else:
                print(f"    Gemini error: {e}", file=sys.stderr)
                return fallback


def classify_segments(segs: list[Segment], img_np: np.ndarray) -> list[Segment]:
    if not segs:
        return segs
    crops = [make_masked_crop(img_np, seg) for seg in segs]
    for start in range(0, len(segs), BATCH_SIZE):
        batch_segs  = segs[start:start + BATCH_SIZE]
        batch_crops = crops[start:start + BATCH_SIZE]
        results     = _call_gemini(batch_crops)
        for seg, res in zip(batch_segs, results):
            cid  = int(res.get("class_id", BACKGROUND_ID))
            conf = float(res.get("confidence", 0.0))
            if 0 <= cid < N_CLASSES and conf >= CONF_THRESHOLD:
                seg.class_id   = cid
                seg.class_name = CLASSES[cid]
                seg.confidence = conf
                seg.accepted   = True
            else:
                seg.class_id   = BACKGROUND_ID
                seg.class_name = "background"
                seg.confidence = conf
                seg.accepted   = False
    return segs


# ---------------------------------------------------------------------------
# Secondary SAM2 Pass
# ---------------------------------------------------------------------------

def _mask_iou(a: np.ndarray, b: np.ndarray) -> float:
    inter = int((a & b).sum())
    union = int((a | b).sum())
    return inter / union if union > 0 else 0.0


def run_house_secondary_pass(img_np: np.ndarray, segs: list[Segment],
                              W: int, H: int) -> list[Segment]:
    import tempfile

    house_segs = [s for s in segs if s.accepted and s.class_name == "house"]
    if not house_segs:
        return []

    ux1 = min(s.bbox[0] for s in house_segs)
    uy1 = min(s.bbox[1] for s in house_segs)
    ux2 = max(s.bbox[2] for s in house_segs)
    uy2 = max(s.bbox[3] for s in house_segs)

    bw  = ux2 - ux1
    bh  = uy2 - uy1
    buf = int(max(bw, bh) * 0.50)

    cx1 = max(0, ux1 - buf)
    cy1 = max(0, uy1 - buf)
    cx2 = min(W, ux2 + buf)
    cy2 = min(H, uy2 + buf)
    crop_W = cx2 - cx1
    crop_H = cy2 - cy1

    if crop_W < 50 or crop_H < 50:
        return []

    parcel_mask = img_np.max(axis=2) > 10
    crop_np     = img_np[cy1:cy2, cx1:cx2].copy()
    next_id     = max((s.id for s in segs), default=-1) + 1

    tmp = tempfile.NamedTemporaryFile(suffix=".png", delete=False)
    tmp_path = Path(tmp.name)
    tmp.close()
    try:
        Image.fromarray(crop_np).save(tmp_path)
        crop_segs = segment_image(tmp_path, crop_W, crop_H)

        crop_parcel = parcel_mask[cy1:cy2, cx1:cx2]
        for seg in crop_segs:
            seg.mask    = seg.mask & crop_parcel
            seg.area_px = int(seg.mask.sum())
        crop_segs = [s for s in crop_segs if s.area_px > 0]

        if not crop_segs:
            return []

        crop_segs = classify_segments(crop_segs, crop_np)

        new_segs: list[Segment] = []
        for seg in crop_segs:
            if not seg.accepted:
                continue
            full_mask = np.zeros((H, W), dtype=bool)
            full_mask[cy1:cy2, cx1:cx2] = seg.mask
            seg.mask       = full_mask
            seg.area_px    = int(full_mask.sum())
            seg.area_ratio = seg.area_px / (W * H)
            seg.bbox       = (seg.bbox[0] + cx1, seg.bbox[1] + cy1,
                              seg.bbox[2] + cx1, seg.bbox[3] + cy1)
            seg.id         = next_id
            next_id       += 1
            new_segs.append(seg)

        return new_segs
    finally:
        tmp_path.unlink(missing_ok=True)


def merge_secondary_segments(primary: list[Segment], secondary: list[Segment],
                              iou_thresh: float = 0.4) -> list[Segment]:
    accepted = [s for s in primary if s.accepted]
    additions: list[Segment] = []
    for new_seg in secondary:
        if not new_seg.accepted:
            continue
        duplicate = any(
            _mask_iou(new_seg.mask, ex.mask) >= iou_thresh
            for ex in accepted + additions
        )
        if not duplicate:
            additions.append(new_seg)
    return additions


# ---------------------------------------------------------------------------
# Generalized Segment Merge (any class)
# ---------------------------------------------------------------------------

def merge_class_groups(segs: list[Segment], class_id: int,
                        dilate_px: int = 3,
                        compute_outlines: bool = False) -> list[SegmentMergeGroup]:
    """Merge adjacent accepted segments of a given class using union-find + dilation."""
    from scipy.ndimage import binary_dilation

    indices = [i for i, s in enumerate(segs)
               if s.accepted and s.class_id == class_id]
    if not indices:
        return []

    parent = {i: i for i in indices}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[ra] = rb

    struct = np.ones((dilate_px * 2 + 1, dilate_px * 2 + 1), dtype=bool)
    dilated = {i: binary_dilation(segs[i].mask, structure=struct) for i in indices}

    for ii, i in enumerate(indices):
        for j in indices[ii + 1:]:
            ax1, ay1, ax2, ay2 = segs[i].bbox
            bx1, by1, bx2, by2 = segs[j].bbox
            gap = dilate_px * 2
            if ax2 + gap < bx1 or bx2 + gap < ax1 or ay2 + gap < by1 or by2 + gap < ay1:
                continue
            if (dilated[i] & dilated[j]).any():
                union(i, j)

    groups_map: dict[int, list[int]] = {}
    for i in indices:
        groups_map.setdefault(find(i), []).append(i)

    class_name = CLASSES[class_id] if class_id < N_CLASSES else "unknown"

    groups: list[SegmentMergeGroup] = []
    for grp_indices in groups_map.values():
        # Compute union bounding box
        x1 = min(segs[i].bbox[0] for i in grp_indices)
        y1 = min(segs[i].bbox[1] for i in grp_indices)
        x2 = max(segs[i].bbox[2] for i in grp_indices)
        y2 = max(segs[i].bbox[3] for i in grp_indices)
        groups.append(SegmentMergeGroup(
            class_id=class_id,
            class_name=class_name,
            seg_indices=grp_indices,
            total_area_px=sum(segs[i].area_px for i in grp_indices),
            bbox=(x1, y1, x2, y2),
        ))

    # Mark largest group as primary (useful for house class)
    if groups:
        largest = max(groups, key=lambda g: g.total_area_px)
        largest.is_primary = True

    # Compute smoothed outlines for house groups (needed by TypeScript bridge)
    if compute_outlines:
        from scipy.ndimage import binary_dilation as bd, binary_fill_holes, gaussian_filter
        from skimage.measure import find_contours

        for grp in groups:
            union_mask = np.zeros_like(segs[grp.seg_indices[0]].mask, dtype=bool)
            for i in grp.seg_indices:
                union_mask |= segs[i].mask
            smooth = bd(union_mask, iterations=4)
            smooth = binary_fill_holes(smooth)
            blurred = gaussian_filter(smooth.astype(float), sigma=3)
            contours = find_contours(blurred, 0.5)
            if not contours:
                grp.outline = []
                continue
            longest = max(contours, key=len)
            step = max(1, len(longest) // 80)
            grp.outline = [(int(c[1]), int(c[0])) for c in longest[::step]]

    return groups


def merge_all_class_groups(segs: list[Segment]) -> list[SegmentMergeGroup]:
    """Merge adjacent segments for all mergeable classes. Returns all groups."""
    all_groups: list[SegmentMergeGroup] = []
    for class_id in sorted(MERGEABLE_CLASS_IDS):
        dilate = MERGE_DILATE_MAP.get(class_id, 3)
        # Compute outlines only for house (class 0) — needed by TypeScript bridge
        groups = merge_class_groups(segs, class_id, dilate,
                                     compute_outlines=(class_id == 0))
        all_groups.extend(groups)
    return all_groups


def merge_buildings(segs: list[Segment]) -> list[SegmentMergeGroup]:
    """Backward-compatible wrapper — merges house segments only with outlines."""
    return merge_class_groups(segs, class_id=0, dilate_px=3, compute_outlines=True)


# ---------------------------------------------------------------------------
# Pixel-Level Area Map
# ---------------------------------------------------------------------------

def build_pixel_label_map(segs: list[Segment], H: int, W: int) -> np.ndarray:
    label_map = np.full((H, W), -1, dtype=np.int8)
    conf_map  = np.zeros((H, W), dtype=np.float32)
    for seg in sorted((s for s in segs if s.accepted), key=lambda s: s.confidence):
        improve           = seg.mask & (seg.confidence > conf_map)
        label_map[improve] = seg.class_id
        conf_map[improve]  = seg.confidence
    return label_map


def area_breakdown(label_map: np.ndarray, m_per_pixel: float) -> dict[str, float]:
    return {
        CLASSES[cid]: round(int((label_map == cid).sum()) * (m_per_pixel ** 2), 1)
        for cid in range(N_CLASSES)
        if (label_map == cid).any()
    }


# ---------------------------------------------------------------------------
# YOLO Label Writing
# ---------------------------------------------------------------------------

YOLO_MIN_W = 0.02
YOLO_MIN_H = 0.02

# Persistent YOLO dataset directory (accumulates across runs)
YOLO_DIR = Path(os.environ.get("YOLO_DIR", os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "yolo-parcel"
)))


def write_yolo_labels(segs: list[Segment], name: str, W: int, H: int,
                       image_path: str | None = None,
                       groups: list[SegmentMergeGroup] | None = None) -> int:
    """Write YOLO .txt label file with both individual segment and merged group bboxes."""
    import shutil
    YOLO_DIR.mkdir(parents=True, exist_ok=True)
    (YOLO_DIR / "labels").mkdir(exist_ok=True)
    (YOLO_DIR / "images").mkdir(exist_ok=True)

    lines = []

    # --- Tier 1: Individual segment bounding boxes (classes 0-9) ---
    for seg in segs:
        if not seg.accepted:
            continue
        x1, y1, x2, y2 = seg.bbox
        cx = (x1 + x2) / 2 / W
        cy = (y1 + y2) / 2 / H
        w  = (x2 - x1) / W
        h  = (y2 - y1) / H
        if w < YOLO_MIN_W or h < YOLO_MIN_H:
            continue
        if not (0 < cx < 1 and 0 < cy < 1):
            continue
        lines.append(f"{seg.class_id} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}")

    # --- Tier 2: Merged group bounding boxes (classes 10-19) ---
    if groups:
        for grp in groups:
            # Skip single-segment groups (identical to the individual bbox)
            if len(grp.seg_indices) < 2:
                continue
            if grp.bbox is None:
                continue
            merged_class_id = grp.class_id + N_CLASSES
            x1, y1, x2, y2 = grp.bbox
            cx = (x1 + x2) / 2 / W
            cy = (y1 + y2) / 2 / H
            w  = (x2 - x1) / W
            h  = (y2 - y1) / H
            if w < YOLO_MIN_W or h < YOLO_MIN_H:
                continue
            if not (0 < cx < 1 and 0 < cy < 1):
                continue
            lines.append(f"{merged_class_id} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}")

    (YOLO_DIR / "labels" / f"{name}.txt").write_text("\n".join(lines))

    # Copy source image if provided
    if image_path:
        dest = YOLO_DIR / "images" / f"{name}.png"
        if not dest.exists():
            shutil.copy(image_path, dest)

    return len(lines)


def save_segment_crops(segs: list[Segment], groups: list[SegmentMergeGroup] | None,
                        name: str, img_np: np.ndarray) -> int:
    """Save individual segment crops and merged group crops for visual inspection."""
    crops_dir = YOLO_DIR / "crops" / name
    crops_dir.mkdir(parents=True, exist_ok=True)

    saved = 0
    H, W = img_np.shape[:2]

    # --- Individual segment crops (masked, same as what Gemini sees) ---
    for seg in segs:
        if not seg.accepted:
            continue
        crop_img = make_masked_crop(img_np, seg)
        label = seg.class_name.replace(" ", "_").replace("/", "-")
        crop_img.save(crops_dir / f"seg{seg.id:02d}_{label}_{seg.confidence:.0%}.png")
        saved += 1

    # --- Merged group crops (union of adjacent same-class segments) ---
    if groups:
        grp_counter: dict[int, int] = {}
        for grp in groups:
            if len(grp.seg_indices) < 2:
                continue
            if grp.bbox is None:
                continue

            # Build union mask from all segments in the group
            union_mask = np.zeros((H, W), dtype=bool)
            for i in grp.seg_indices:
                union_mask |= segs[i].mask

            # Crop to union bounding box with 4px padding
            x1, y1, x2, y2 = grp.bbox
            x1 = max(0, x1 - 4);  y1 = max(0, y1 - 4)
            x2 = min(W, x2 + 4);  y2 = min(H, y2 + 4)
            crop = img_np[y1:y2, x1:x2].copy()
            mask_crop = union_mask[y1:y2, x1:x2]
            crop[~mask_crop] = 128

            idx = grp_counter.get(grp.class_id, 0)
            grp_counter[grp.class_id] = idx + 1
            label = grp.class_name.replace(" ", "_").replace("/", "-")
            n_segs = len(grp.seg_indices)
            Image.fromarray(crop).save(crops_dir / f"grp_{label}_{idx}_{n_segs}segs.png")
            saved += 1

    return saved


# ---------------------------------------------------------------------------
# Class Outline Extraction (for tree canopies, pools, etc.)
# ---------------------------------------------------------------------------

def _extract_class_outlines(
    segs: list[Segment], class_name: str, H: int, W: int,
    min_area_px: int = 200,
) -> list[dict]:
    """
    Extract smoothed polygon outlines for all accepted segments of a given class.
    Uses the same contour technique as building merge but per-segment.
    """
    from scipy.ndimage import binary_dilation, binary_fill_holes, gaussian_filter
    from skimage.measure import find_contours

    outlines = []
    for seg in segs:
        if not seg.accepted or seg.class_name != class_name:
            continue
        if seg.area_px < min_area_px:
            continue

        mask = seg.mask
        smooth = binary_dilation(mask, iterations=2)
        smooth = binary_fill_holes(smooth)
        blurred = gaussian_filter(smooth.astype(float), sigma=2)
        contours = find_contours(blurred, 0.5)
        if not contours:
            continue
        longest = max(contours, key=len)
        step = max(1, len(longest) // 60)
        outline = [(int(c[1]), int(c[0])) for c in longest[::step]]
        if len(outline) < 3:
            continue
        outlines.append({
            "outline_px": outline,
            "area_px": seg.area_px,
        })

    return outlines


# ---------------------------------------------------------------------------
# Full Single-Parcel Processing
# ---------------------------------------------------------------------------

def process_single_parcel(
    image_path: str,
    m_per_pixel: float,
    parcel_area_sqm: float = 0,
    yolo_name: str | None = None,
) -> dict:
    """
    Process a single parcel image through SAM2 + Gemini.
    Returns a JSON-serialisable dict with building outlines, areas, timing.
    If yolo_name is provided, writes YOLO labels to data/yolo-parcel/.
    """
    t0 = time.perf_counter()
    img_np = np.array(Image.open(image_path).convert("RGB"))
    H, W   = img_np.shape[:2]

    # 1. Segmentation (SAM3 text-prompted or SAM2 grid + Gemini classification)
    t_sam = time.perf_counter()
    if USE_SAM3:
        segs = segment_image_sam3(Path(image_path), W, H)
    else:
        segs = segment_image(Path(image_path), W, H)
    dt_sam = time.perf_counter() - t_sam

    # Apply parcel mask
    parcel_mask = img_np.max(axis=2) > 10
    for seg in segs:
        seg.mask    = seg.mask & parcel_mask
        seg.area_px = int(seg.mask.sum())
    segs = [s for s in segs if s.area_px > 0]

    # 2. Gemini classification (SAM2 only — SAM3 already classifies via text prompts)
    t_gem = time.perf_counter()
    if not USE_SAM3:
        segs = classify_segments(segs, img_np)
    dt_gem = time.perf_counter() - t_gem

    # 3. Secondary SAM2 pass — SKIPPED (saves ~9s/parcel)
    dt_sec = 0.0

    # 4. Merge all class groups (generalized — house, shed, tree, etc.)
    all_groups = merge_all_class_groups(segs)

    # Extract house groups for backward-compatible buildings output
    building_groups = [g for g in all_groups if g.class_id == 0]

    # 5. Pixel-level area map
    label_map = build_pixel_label_map(segs, H, W)
    areas     = area_breakdown(label_map, m_per_pixel)

    # 6. Write YOLO labels + segment crops (if name provided)
    n_yolo = 0
    if yolo_name:
        n_yolo = write_yolo_labels(segs, yolo_name, W, H, image_path,
                                    groups=all_groups)
        save_segment_crops(segs, all_groups, yolo_name, img_np)

    total_s = time.perf_counter() - t0

    # 7. Extract tree canopy outlines from classified segments
    tree_canopy_outlines = _extract_class_outlines(segs, "tree", H, W)

    # Build output — buildings format unchanged for backward compat
    buildings_out = []
    for grp in building_groups:
        buildings_out.append({
            "type":       "primary" if grp.is_primary else "secondary",
            "outline_px": grp.outline or [],
            "area_px":    grp.total_area_px,
            "area_sqm":   round(grp.total_area_px * (m_per_pixel ** 2), 1),
            "n_segments": len(grp.seg_indices),
        })

    # Merged groups summary (new field)
    merged_groups_summary = {}
    for grp in all_groups:
        if len(grp.seg_indices) >= 2:
            key = grp.class_name + "_group"
            merged_groups_summary[key] = merged_groups_summary.get(key, 0) + 1

    return {
        "status":      "ok",
        "image_size":  [W, H],
        "m_per_pixel": m_per_pixel,
        "n_segments":  len(segs),
        "n_accepted":  sum(1 for s in segs if s.accepted),
        "yolo_labels": n_yolo,
        "buildings":   buildings_out,
        "merged_groups": merged_groups_summary,
        "tree_canopies": tree_canopy_outlines,
        "areas": {k.replace(" ", "_") + "_sqm": v for k, v in areas.items()},
        "segments": [
            {"id": s.id, "class": s.class_name, "conf": round(s.confidence, 3),
             "area_px": s.area_px, "accepted": s.accepted}
            for s in segs
        ],
        "timing": {
            "sam_s":             round(dt_sam, 2),
            "gemini_s":          round(dt_gem, 2),
            "secondary_pass_s":  round(dt_sec, 2),
            "total_s":           round(total_s, 2),
        },
    }
