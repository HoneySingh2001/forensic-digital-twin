# Forensic Digital Twin

Code for the article *"Locating evidence in 3D from routine crime-scene documentation
photographs: masking identical evidence markers and validation against terrestrial laser
scans"* (H. Singh, D. Kumar; submitted to Forensic Science International).

The pipeline detects and reads evidence markers in routine documentation photographs,
reconstructs the scene with structure from motion (COLMAP, SuperPoint, LightGlue) while
masking the markers, locates every inventory item in a metric frame, and validates the
result against terrestrial laser scans.

## Requirements
- Python 3.10+ (`pip install -r requirements.txt`)
- COLMAP 4.1.1 (set its path in `config/default.yaml`, key `colmap_bin`)

## Data
The dataset is **not** included. Download it from its authors:
Daudigny & Grussenmeyer (2024), *A dataset to test AI on forensic scenes*,
ISPRS Archives XLVIII-2/W8-2024, 117–123,
https://doi.org/10.5194/isprs-archives-XLVIII-2-W8-2024-117-2024

Then register the scenes:
```
python scripts/setup_scenes.py --source <path-to-downloaded-dataset>
```

## Reproducing the paper
| Result | Command |
|---|---|
| All scenes, 3 runs each (Table 4) | `python scripts/run_batch.py` |
| One scene | `python scripts/run_scene.py --scene th_0086 --steps ingest markers numbers sparse evidence scanmarkers validate` |
| Figure 3 (camera positions) | `python make_camera_figure.py` |
| Figure 5 (per-marker errors) | `python make_error_figure.py` |

All settings used in the paper are frozen in `config/default.yaml`. The training scene is
th_0082; test scenes are th_0083–th_0100.

## Repository contents
- `fdt/`: the pipeline (ingest, markers, reconstruction, evidence, validation, viewer)
- `scripts/`: command-line entry points
- `config/`: settings and scene list
- `viewer/`: template of the offline investigator viewer
- `data/*/annotations/`: hand labels and verified reference markers used in the paper
- `outputs/batch/`: per-run and summary results behind Tables 2 and 4

The repository also contains event-type reasoning and scenario generation (not part of
this article).

## Citation
See `CITATION.cff`, or cite the article once published.

## Licence
MIT; see `LICENSE`.