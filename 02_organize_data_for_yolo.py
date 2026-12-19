"""
Organize Data for YOLO Training and Inference

Copies and structures labeled data from Roboflow exports into YOLOv8 format, 
while simultaneously preparing unlabeled tiles for inference by copying them 
into region-specific subfolders and excluding any tiles already present in the labeled dataset.
"""

import os
import shutil
from pathlib import Path



# --- Configuration ---

# Source folders
ROBOFLOW_DATA_DIR = Path("data/04_labeled_data_from_roboflow")
TILES_SOURCE_DIR = Path("data/03_tiles")

# Destination folder
OUTPUT_DIR = Path("data/05_data_for_yolo_model")

# Subfolder names
INFERENCE_SUBFOLDER = "inference"
KOENIGSLEITEN_SUBFOLDER = "koenigsleiten"
PLATTENKOGEL_SUBFOLDER = "plattenkogel"

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".tif", ".tiff"}



# --- Helpers ---

def get_labeled_stems(roboflow_dir: Path) -> set:
    """
    Extract base names of already-labeled images from Roboflow export.

    Roboflow renames files like:
        tile_0007.png  ->  tile_0007_png.rf.a1b2c3.jpg
    We strip the '.rf.<hash>' part and the trailing '_png' marker to get
    the original base name 'tile_0007'.
    """
    labeled_stems = set()
    
    for split in ["train", "valid"]:
        img_dir = roboflow_dir / split / "images"
        if not img_dir.exists():
            continue

        for img in img_dir.iterdir():
            if not img.is_file() or img.suffix.lower() not in IMAGE_EXTENSIONS:
                continue

            name = img.name
            if ".rf." in name:
                stem = name.split(".rf.")[0]
                # Remove the '_png' / '_jpg' marker Roboflow inserts
                # e.g. 'tile_0007_png' -> 'tile_0007'
                if "_" in stem:
                    stem = stem.rsplit("_", 1)[0]
                labeled_stems.add(stem)
            else:
                labeled_stems.add(img.stem)

    return labeled_stems


def copy_tree_preserving_structure(
    source_dir: Path,
    dest_dir: Path,
    exclude_stems: set = None
) -> tuple:
    """
    Recursively copy image tiles from source_dir to dest_dir, preserving
    any subfolder structure (e.g. village subfolders under plattenkogel/).

    Args:
        source_dir:    Folder containing tiles (may nest subfolders)
        dest_dir:      Destination folder
        exclude_stems: Stems to skip (used for Koenigsleiten)

    Returns:
        (copied_count, skipped_count)
    """
    if exclude_stems is None:
        exclude_stems = set()

    copied = skipped = 0

    for img in source_dir.rglob("*"):
        if not img.is_file() or img.suffix.lower() not in IMAGE_EXTENSIONS:
            continue

        if img.stem in exclude_stems:
            skipped += 1
            continue

        # Preserve relative path under source_dir
        relative_path = img.relative_to(source_dir)
        target_path = dest_dir / relative_path

        target_path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(img, target_path)
        copied += 1

    return copied, skipped



# --- Main ---

def main():
    print("--- Starting Data Preparation for YOLO ---\n")

    # 1. Copy Roboflow labeled data
    print("Step 1: Copying Roboflow labeled data...")
    if not ROBOFLOW_DATA_DIR.exists():
        print(f"  !! Error: {ROBOFLOW_DATA_DIR} not found.")
        return

    if OUTPUT_DIR.exists():
        shutil.rmtree(OUTPUT_DIR)

    shutil.copytree(ROBOFLOW_DATA_DIR, OUTPUT_DIR)
    print(f"  -> Copied {ROBOFLOW_DATA_DIR} -> {OUTPUT_DIR}")

    # 2. Identify labeled tiles
    print("\nStep 2: Identifying labeled tiles...")
    labeled_stems = get_labeled_stems(ROBOFLOW_DATA_DIR)
    print(f"  -> Found {len(labeled_stems)} labeled tiles to exclude")

    # 3. Prepare inference folder
    inference_dir = OUTPUT_DIR / INFERENCE_SUBFOLDER
    inference_dir.mkdir(parents=True, exist_ok=True)

    # 4. Koenigsleiten (exclude labeled)
    print("\nStep 3: Processing Koenigsleiten tiles...")
    koenigsleiten_src = TILES_SOURCE_DIR / KOENIGSLEITEN_SUBFOLDER
    koenigsleiten_dst = inference_dir / KOENIGSLEITEN_SUBFOLDER

    if koenigsleiten_src.exists():
        copied, skipped = copy_tree_preserving_structure(
            koenigsleiten_src, koenigsleiten_dst, exclude_stems=labeled_stems
        )
        print(f"  -> Copied {copied} unlabeled tiles")
        print(f"  -> Skipped {skipped} already-labeled tiles")
    else:
        print(f"  !! Warning: {koenigsleiten_src} not found")

    # 5. Plattenkogel (everything, no exclusions, village subfolders kept)
    print("\nStep 4: Processing Plattenkogel tiles...")
    plattenkogel_src = TILES_SOURCE_DIR / PLATTENKOGEL_SUBFOLDER
    plattenkogel_dst = inference_dir / PLATTENKOGEL_SUBFOLDER

    if plattenkogel_src.exists():
        copied, skipped = copy_tree_preserving_structure(
            plattenkogel_src, plattenkogel_dst
        )
        print(f"  -> Copied {copied} tiles (no exclusions)")
        print(f"  -> Village subfolders preserved")
    else:
        print(f"  !! Warning: {plattenkogel_src} not found")

    # Summary
    print("\n--- Data Preparation Complete ---")
    print(f"Dataset:     {OUTPUT_DIR}")
    print(f"Inference:   {inference_dir}")
    for region_dir in sorted(inference_dir.iterdir()):
        if region_dir.is_dir():
            n_images = sum(1 for _ in region_dir.rglob("*") if _.suffix.lower() in IMAGE_EXTENSIONS)
            print(f"  - {region_dir.name}/  ({n_images} images)")



if __name__ == "__main__":
    main()
