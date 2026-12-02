"""
Cut one crop per annotation into part_crops_17/<part>/ for PatchCore.

  python rebuild_part_crops_17.py                          (uses car_parts_17_coco_final.json)
  python rebuild_part_crops_17.py other.json               (any other COCO file)

  - Annotations WITH a polygon (front_fender, quarter_panel, front_door, rear_door ...):
        the crop is the polygon's bounding box and everything OUTSIDE the polygon is painted BACKGROUND_COLOUR,
        so background and neighbouring parts do not end up inside the crop.
  - Annotations with a box only: a plain rectangle crop, as before.
Choose how polygons are used with POLYGON_MODE below:
    "mask"  = crop to the polygon's bounding box AND paint the outside of the polygon black   (default)
    "tight" = crop to the polygon's bounding box only; the original pixels are kept (no black)
    "box"   = ignore polygons, use the plain labelled rectangle for everything (the old behaviour)
Or give the mode when you run it:  python rebuild_part_crops_17.py file.json tight
"""
import csv
import json
import sys
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(".")
JSON_PATH = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "car_parts_17_coco_final.json"
IMAGE_DIR = ROOT / "car_images"

POLYGON_MODE = sys.argv[2] if len(sys.argv) > 2 else "mask"      # "mask", "tight" or "box" (see above)
BACKGROUND_COLOUR = (0, 0, 0)        # BGR colour painted outside the polygon in "mask" mode (black)
if POLYGON_MODE not in ("mask", "tight", "box"):
    raise ValueError('POLYGON_MODE must be "mask", "tight" or "box"')

# New folder: an existing part_crops_17 remains untouched.
OUTPUT_DIR = ROOT / "part_crops_17"
CSV_PATH = OUTPUT_DIR / "crop_index.csv"

if OUTPUT_DIR.exists():
    raise FileExistsError(
        f"{OUTPUT_DIR} already exists.\n"
        "Rename it or choose a fresh output folder before running again."
    )
if not JSON_PATH.exists():
    raise FileNotFoundError(f"COCO file not found: {JSON_PATH.resolve()}")

with JSON_PATH.open("r", encoding="utf-8") as f:
    coco = json.load(f)

categories = {cat["id"]: cat["name"] for cat in coco["categories"]}

expected_parts = {
    "front_bumper", "rear_bumper", "front_door", "rear_door",
    "front_window", "rear_window", "wheel", "front_fender",
    "quarter_panel", "hood", "trunk_lid", "headlight",
    "taillight", "side_mirror", "windshield_front",
    "windshield_back", "license_plate",
}

if set(categories.values()) != expected_parts:
    raise ValueError("The COCO file does not contain the expected 17 parts.")

images_by_id = {img["id"]: img for img in coco["images"]}


def polygons_of(ann):
    """Polygons of an annotation as a list of float arrays (N, 2). Empty list if it has none (box only)."""
    seg = ann.get("segmentation")
    if not seg or not isinstance(seg, list):
        return []
    polys = []
    for p in seg:
        if isinstance(p, list) and len(p) >= 6 and len(p) % 2 == 0:
            polys.append(np.asarray(p, dtype=np.float64).reshape(-1, 2))
    return polys


OUTPUT_DIR.mkdir(parents=True)
for part in expected_parts:
    (OUTPUT_DIR / part).mkdir()

rows = []
counts = Counter()
masked_counts = Counter()
skipped = []

for ann in coco["annotations"]:
    image_info = images_by_id.get(ann["image_id"])
    if image_info is None:
        skipped.append((ann.get("id"), "unknown image ID"))
        continue

    part = categories.get(ann["category_id"])
    if part is None:
        skipped.append((ann.get("id"), "unknown category ID"))
        continue

    image_name = Path(image_info["file_name"].replace("\\", "/")).name
    image = cv2.imread(str(IMAGE_DIR / image_name))
    if image is None:
        skipped.append((ann.get("id"), f"cannot read {image_name}"))
        continue

    height, width = image.shape[:2]
    bbox = ann.get("bbox", [])
    if len(bbox) != 4:
        skipped.append((ann.get("id"), "invalid bbox format"))
        continue

    polys = polygons_of(ann) if POLYGON_MODE != "box" else []

    if polys:
        # crop = bounding box of the polygon(s), clipped to the image
        all_pts = np.vstack(polys)
        x1 = max(0, int(np.floor(all_pts[:, 0].min())))
        y1 = max(0, int(np.floor(all_pts[:, 1].min())))
        x2 = min(width, int(np.ceil(all_pts[:, 0].max())))
        y2 = min(height, int(np.ceil(all_pts[:, 1].max())))
    else:
        # COCO [x, y, width, height] -> integer pixel bounds
        x, y, box_w, box_h = bbox
        x1 = max(0, int(round(x)))
        y1 = max(0, int(round(y)))
        x2 = min(width, int(round(x + box_w)))
        y2 = min(height, int(round(y + box_h)))

    if x2 <= x1 or y2 <= y1:
        skipped.append((ann.get("id"), "empty crop"))
        continue

    crop = image[y1:y2, x1:x2].copy()

    used_polygon = False
    if polys and POLYGON_MODE == "mask":
        mask = np.zeros(crop.shape[:2], dtype=np.uint8)
        shifted = [np.round(p - [x1, y1]).astype(np.int32) for p in polys]
        cv2.fillPoly(mask, shifted, 255)
        if mask.any():
            crop[mask == 0] = BACKGROUND_COLOUR
            used_polygon = True
        # (an empty mask means the polygon was degenerate: keep the plain rectangle)

    # The annotation ID makes every crop name unique.
    crop_name = f"{Path(image_name).stem}_ann{ann['id']}.jpg"
    crop_path = OUTPUT_DIR / part / crop_name

    if not cv2.imwrite(str(crop_path), crop):
        skipped.append((ann.get("id"), "failed to save crop"))
        continue

    counts[part] += 1
    masked_counts[part] += int(used_polygon)             # counts only black-masked crops
    rows.append({
        "annotation_id": ann["id"],
        "image_id": ann["image_id"],
        "source_image": image_name,
        "part": part,
        "crop_path": str(crop_path),
        "x": x1,
        "y": y1,
        "width": x2 - x1,
        "height": y2 - y1,
        "polygon_masked": int(used_polygon),
    })

with CSV_PATH.open("w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(
        f,
        fieldnames=["annotation_id", "image_id", "source_image", "part",
                    "crop_path", "x", "y", "width", "height", "polygon_masked"],
    )
    writer.writeheader()
    writer.writerows(rows)

print("\nCROP EXTRACTION COMPLETE")
print("COCO file:", JSON_PATH)
print("Master images:", len(coco["images"]))
print("Master annotations:", len(coco["annotations"]))
print("Crops successfully saved:", len(rows))
print("Polygon mode:", POLYGON_MODE)
print("  cut along the polygon:", sum(masked_counts.values()), "| not black-masked:", len(rows) - sum(masked_counts.values()))
print("Skipped annotations:", len(skipped))
print("Output folder:", OUTPUT_DIR)
print("Crop index:", CSV_PATH)

print("\nCrops per part (polygon-cut in brackets):")
for part in sorted(expected_parts):
    print(f"{part}: {counts[part]}  ({masked_counts[part]})")

if skipped:
    print("\nFirst skipped annotations:")
    for item in skipped[:20]:
        print(item)