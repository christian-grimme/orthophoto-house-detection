# Source Tiles

This folder contains the 4 original TIF tiles that were manually clipped from the larger 14 GB Orthophoto.

## Why are these files not in GitHub?

These files exceed GitHub's file size limit (50 MB). They are provided here for reference and reproducibility.

## How to use this data

If you wish to reproduce the tiling process:
1. Obtain the original 14 GB Orthophoto files.
2. Use a GIS tool (e.g., QGIS) or image editor to manually clip the same regions as these 4 files.
3. Ensure the output resolution and color depth match these files.

## Next Steps

The tiles in this folder are used to generate the smaller image tiles (patches) found in the `../04_data_for_model/` directory. To continue with the training workflow, please refer to that directory.