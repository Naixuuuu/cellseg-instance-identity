# Third-Party Notices

This repository contains code copied from, or derived from, third-party projects.
The root `LICENSE` (MIT) covers **only** the original code of this project.
The files listed below remain under their own licenses, which take precedence.

## 1. CellBinDB benchmark evaluation code — `cellseg-plan/audit/upstream/`

Source: <https://github.com/STOmics/cs-benchmark>, pinned commit `4f7e50fbfbeeb6b9169c3040419b7da63d6a0004`.

The upstream repository root is MIT (Copyright 2024 BGI Research). However, the
following files carry a **different** license header — the Van Valen Lab
(Caltech) modified Apache License 2.0, which restricts use to
**non-commercial academic purposes only**:

- `src__eval__metrics.py`
- `src__eval__cell_eval_multi.py`
- `src__eval__utils.py`
- `src__eval__cellmorphology__maskanalysis.py`

They are included here as an archived reference for the audit described in the
paper (the audit quotes and reasons about these exact files). They are **not**
relicensed by this repository, and the MIT `LICENSE` at the root does **not**
apply to them. For any use beyond non-commercial academic research, contact the
original rights holders (vanvalenlab@gmail.com).

`_sam2verify/cs_bench_metrics.py` is a copy of the same upstream `metrics.py`
and carries the same restriction.

## 2. SAM2-UNet — `cellseg-plan/vendor/` and `_sam2verify/`

Source: <https://github.com/lslrh/SAM2-UNet> (Apache License 2.0).
The original `LICENSE` is preserved. Files here are used as the segmentation
backbone and as a reproducibility record; they remain under Apache 2.0.

## 3. Segment Anything 2 (SAM2) weights and configuration

Source: <https://github.com/facebookresearch/sam2> (Apache License 2.0).
Model weights are **not** redistributed in this repository; download them from
the upstream release.

## 4. CellBinDB dataset

Source: <https://doi.org/10.1093/gigascience/giaf069> (GigaScience 2025).
Images, semantic masks, and instance masks are **not** redistributed here; see
the original dataset license. Only derived, aggregate audit results
(CSV/JSON) and a small number of figure assets are included.

## 5. Other cited methods

Cellpose, StarDist, Hover-Net and CellSAM are referenced for comparison only.
No code from those projects is redistributed in this repository.

---

If you believe a file has been attributed incorrectly, please open an issue and
it will be corrected or removed.
