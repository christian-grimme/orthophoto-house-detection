"""
Split clipped GeoTIFFs into smaller tiles for YOLO training.

Reads clipped GeoTIFFs (e.g. from QGIS), extracts RGB, and saves
640x640 pixel tiles with configurable overlap.
"""

import os
import numpy as np
from PIL import Image
import rasterio


# ===================================================================
# CONFIGURATION — tile parameters (same for all runs)
# ===================================================================

TILE_SIZE = 640        # YOLO prefers 640x640 pixel tiles
OVERLAP = 250          # Overlap in pixels (prevents houses at edges from being cut)
FORMAT = "png"         # PNG avoids compression artefacts



# ===================================================================
# SUB-FUNCTIONS
# ===================================================================

def open_geotiff(path):
    """Open a GeoTIFF file and return the rasterio DatasetReader."""
    return rasterio.open(path)


def compute_tile_grid(width, height, tile_size, overlap):
    """
    Compute the x, y grid positions for all tiles.

    Returns:
        List of (x, y, win_width, win_height) tuples.
    """
    step_x = tile_size - overlap
    step_y = tile_size - overlap
    positions = []

    y = 0
    while y < height:
        x = 0
        while x < width:
            win_width = min(tile_size, width - x)
            win_height = min(tile_size, height - y)
            positions.append((x, y, win_width, win_height))
            x += step_x
        y += step_y

    return positions


def read_tile(src, window):
    """Read a tile from the rasterio source and keep only RGB channels."""
    data = src.read(window=window)
    if data.shape[0] > 3:
        data = data[:3, :, :]
    return data


def scale_to_uint8(data):
    """
    Convert image data from 16-bit to 8-bit (0-255) RGB.

    - 16-bit data is min-max scaled to 0-255.
    - 8-bit data is passed through.
    """
    if data.dtype == 'uint16':
        data = ((data - data.min()) / (data.max() - data.min()) * 255).astype('uint8')
    else:
        data = data.astype('uint8')
    return data


def array_to_pil(data):
    """Convert a (C, H, W) numpy array to (H, W, C) and ceate a PIL Image."""
    return Image.fromarray(np.transpose(data, (1, 2, 0)))


def save_tile(img, output_path, fmt='png'):
    """Save a PIL Image to disk."""
    img.save(output_path)



# ===================================================================
# MAIN FUNCTION
# ===================================================================

def split_image_to_tiles(input_path, output_dir, tile_size=640, overlap=50, fmt='png'):
    """
    Split a clipped GeoTIFF into smaller image tiles.

    Args:
        input_path: Path to the input GeoTIFF.
        output_dir: Directory where tiles will be saved.
        tile_size:  Width and height of each tile in pixels.
        overlap:    Overlap in pixels between adjacent tiles.
        fmt:        Output image format.
    """
    print(f"Starting tile extraction from {input_path}...")
    os.makedirs(output_dir, exist_ok=True)

    with open_geotiff(input_path) as src:
        width = src.width
        height = src.height

        print(f"Image size: {width} x {height} pixels")
        print(f"Creating {tile_size}x{tile_size} tiles with {overlap}px overlap...")

        # Compute all tile positions upfront
        positions = compute_tile_grid(width, height, tile_size, overlap)
        tile_count = 0

        for x, y, win_width, win_height in positions:
            window = rasterio.windows.Window(x, y, win_width, win_height)
            tile_filename = f"tile_{tile_count:04d}.{fmt}"
            output_path = os.path.join(output_dir, tile_filename)

            try:
                # Read, process, convert, save
                data = read_tile(src, window)
                data = scale_to_uint8(data)
                img = array_to_pil(data)
                save_tile(img, output_path, fmt)
                tile_count += 1

            except Exception as e:
                print(f"Error creating {tile_filename}: {e}")

    print("=== DONE ===")
    print(f"Saved {tile_count} tiles to '{output_dir}'")



# ===================================================================
# ENTRY POINT — call for each region
# ===================================================================

if __name__ == '__main__':
    
    # --- Königsleiten ---
    split_image_to_tiles(
        input_path='data/02_clipped/koenigsleiten_clipped.tif',
        output_dir='data/03_tiles/koenigsleiten',
        tile_size=TILE_SIZE,
        overlap=OVERLAP,
        fmt=FORMAT,
    )
    
    # --- Duxeralm ---
    split_image_to_tiles(
        input_path='data/02_clipped/duxeralm_clipped.tif',
        output_dir='data/03_tiles/plattenkogel/duxeralm',
        tile_size=TILE_SIZE,
        overlap=OVERLAP,
        fmt=FORMAT,
    )
    
    # --- Hochkrimml ---
    split_image_to_tiles(
        input_path='data/02_clipped/hochkrimml_clipped.tif',
        output_dir='data/03_tiles/plattenkogel/hochkrimml',
        tile_size=TILE_SIZE,
        overlap=OVERLAP,
        fmt=FORMAT,
    )
    
    # --- Silberleiten ---
    split_image_to_tiles(
        input_path='data/02_clipped/silberleiten_clipped.tif',
        output_dir='data/03_tiles/plattenkogel/silberleiten',
        tile_size=TILE_SIZE,
        overlap=OVERLAP,
        fmt=FORMAT,
    )
