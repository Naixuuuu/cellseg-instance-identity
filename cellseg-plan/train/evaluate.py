"""Instance recovery + the two evaluation paths (pinned vs corrected).

WHAT THIS DOES
--------------
Given per-tile probability maps produced by `infer.py`, this script

  1. converts the semantic probability into an instance labelling with a
     marker-controlled watershed by default or with opt-in cell assembly;
  2. scores that labelling twice:
       (a) the *corrected* path: identity is taken from the label values
           (audit/corrected_eval.py);
       (b) the *pinned* path: the same arrays are replaced by their binary
           foreground and re-derived as 8-connected components, which is what
           the official entry point does to both ground truth and prediction.
  3. writes per-image CSV + a summary JSON with image-macro means.

The point of (b) is not to reproduce the upstream numbers exactly -- it is to
measure what changes when instance identity is removed before scoring.

INPUTS
------
--pred-dir   directory of `<tile_id>.npz`, each with `sem` (H,W) in [0,1]
             and optionally `bnd` (H,W) in [0,1]
--manifest   manifest.json produced by build_manifest.py
--split      train|val|test (default test)
--out        output directory

USAGE
-----
    python evaluate.py --pred-dir preds --manifest manifest.json \
        --split test --out results_watershed
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from time import perf_counter
from typing import Dict, List, Optional

import numpy as np
import tifffile
from scipy import ndimage as ndi
from skimage.feature import peak_local_max
from skimage.filters import gaussian
from skimage.segmentation import watershed

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "audit"))
from corrected_eval import ObjectStats, macro_average, object_stats, pixel_stats  # noqa: E402

S8 = ndi.generate_binary_structure(2, 2)
S4 = ndi.generate_binary_structure(2, 1)

# ---------------------------------------------------------------------------
# Fixed post-processing parameters. They live in one place, are set once on the
# validation split, and are shared by every method (paper: "watershed parameters
# fixed once for every method"). Never tune these per image.
# ---------------------------------------------------------------------------
DEFAULT_PARAMS = {
    "fg_thr": 0.50,          # foreground threshold on the semantic probability
    "min_distance": 3,       # peak spacing, in pixels
    "sigma": 1.0,            # smoothing of the distance transform
    "bnd_thr": 0.50,         # boundary threshold, used only for the seed variant
    "seed_mode": "distance",  # "distance" | "boundary"
    "elev": "dist",          # "dist" | "bnd" | "dist_bnd" (watershed surface)
}



def merge_by_pair(labels: np.ndarray, pair: np.ndarray, thr: float) -> np.ndarray:
    """Inference-time grouping operator: merge adjacent watershed regions whose
    predicted same-instance probability (mean over the shared boundary) exceeds
    ``thr``. The pair map is at 1/4 resolution (6 channels = K4 pairs, raster
    order 0 1 / 2 3)."""
    import torch
    import torch.nn.functional as F

    h, w = labels.shape
    p = torch.from_numpy(np.asarray(pair, dtype=np.float32))[None]
    p = F.interpolate(p, size=(h, w), mode="bilinear", align_corners=False)[0].numpy()
    horiz = 0.5 * (p[0] + p[5])          # pairs (0,1) and (2,3)
    vert = 0.5 * (p[1] + p[4])           # pairs (0,2) and (1,3)

    lr, rr = labels[:, :-1], labels[:, 1:]
    m = (lr > 0) & (rr > 0) & (lr != rr)
    ld, rd = labels[:-1, :], labels[1:, :]
    m2 = (ld > 0) & (rd > 0) & (ld != rd)

    a = np.concatenate([lr[m], ld[m2]]).astype(np.int64)
    b = np.concatenate([rr[m], rd[m2]]).astype(np.int64)
    ww = np.concatenate([horiz[:, :-1][m], vert[:-1, :][m2]])
    if a.size == 0:
        return labels
    lo, hi = np.minimum(a, b), np.maximum(a, b)
    n = int(labels.max()) + 1
    key = lo * n + hi
    uk, inv = np.unique(key, return_inverse=True)
    sums = np.zeros(len(uk))
    cnt = np.zeros(len(uk))
    np.add.at(sums, inv, ww)
    np.add.at(cnt, inv, 1)
    mean = sums / np.maximum(cnt, 1)

    parent = np.arange(n, dtype=np.int64)

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for k, val in zip(uk, mean):
        if val >= thr:
            x, y = int(k // n), int(k % n)
            rx, ry = find(x), find(y)
            if rx != ry:
                parent[rx] = ry

    remap = np.zeros(n, dtype=np.int32)
    roots = {}
    for i in range(1, n):
        r = find(i)
        if r not in roots:
            roots[r] = len(roots) + 1
        remap[i] = roots[r]
    return remap[labels]

def watershed_instances(prob: np.ndarray, bnd: Optional[np.ndarray] = None,
                        p: Dict[str, float] = None,
                        ctr: Optional[np.ndarray] = None) -> np.ndarray:
    """Marker-controlled watershed -> int32 instance labels.

    seed_mode="distance"  : peaks of the smoothed distance transform (current default)
    seed_mode="boundary"  : seeds = foreground minus the boundary band, then
                            connected components (the GFB seed path)

    elev controls the *surface* the watershed floods:
      "dist"     : -distance transform (classic; what we report by default)
      "bnd"      : the boundary probability itself (high = ridge to cut along)
      "dist_bnd" : -dist + boundary, i.e. interior low, boundary high
    """
    p = dict(DEFAULT_PARAMS, **(p or {}))
    fg = prob >= p["fg_thr"]
    if not np.any(fg):
        return np.zeros(prob.shape, dtype=np.int32)

    if p["seed_mode"] == "center" and ctr is not None:
        coords = peak_local_max(ctr, min_distance=1, threshold_abs=0.30, labels=fg,
                                exclude_border=False)
        markers = np.zeros(prob.shape, dtype=np.int32)
        if coords.size == 0:
            markers[fg] = 1
        else:
            markers[tuple(coords.T)] = np.arange(1, len(coords) + 1)
        dist = ndi.distance_transform_edt(fg)
        labels = watershed(-gaussian(dist, sigma=p["sigma"], preserve_range=True),
                           markers, mask=fg)
        return labels.astype(np.int32, copy=False)
    if p["seed_mode"] == "boundary" and bnd is not None:
        seed_area = fg & (bnd < p["bnd_thr"])
        if not np.any(seed_area):
            seed_area = fg
        markers, n = ndi.label(seed_area, structure=S4)
        if n == 0:
            return np.zeros(prob.shape, dtype=np.int32)
        labels = watershed(bnd, markers, mask=fg)
    else:
        dist = ndi.distance_transform_edt(fg)
        dist = gaussian(dist, sigma=p["sigma"], preserve_range=True)
        coords = peak_local_max(dist, min_distance=int(p["min_distance"]),
                                labels=fg, exclude_border=False)
        markers = np.zeros(prob.shape, dtype=np.int32)
        if coords.size == 0:
            markers[fg] = 1
        else:
            markers[tuple(coords.T)] = np.arange(1, len(coords) + 1)

        elev = p.get("elev", "dist")
        if elev != "dist" and bnd is not None:
            dist_n = dist / max(float(dist.max()), 1e-6)
            if elev == "bnd":
                surface = bnd
            else:  # dist_bnd
                surface = bnd - dist_n
            labels = watershed(surface, markers, mask=fg)
        else:
            labels = watershed(-dist, markers, mask=fg)
    return labels.astype(np.int32, copy=False)


def _reject_oracle(metadata) -> None:
    if "posterior_origin" in metadata:
        origin = np.asarray(metadata["posterior_origin"]).item()
        if isinstance(origin, bytes):
            origin = origin.decode("utf-8")
        if str(origin).strip().lower() != "model":
            raise ValueError("production evaluation requires posterior_origin=model")
    for key in ("oracle", "is_oracle", "oracle_mode", "oracle_kind"):
        if key in metadata and np.asarray(metadata[key]).item() not in (False, None, "", "false"):
            raise ValueError(f"production evaluation rejects {key} metadata")


def _assembly_inputs(config: dict) -> tuple[dict, dict]:
    if not isinstance(config, dict) or not config:
        raise ValueError("cell assembly requires --assembly-config")
    _reject_oracle(config)
    geometry = config.get("geometry", {"model_hw": [352, 352], "stride": 4})
    if (not isinstance(geometry, dict) or tuple(geometry.get("model_hw", ())) != (352, 352)
            or geometry.get("stride") != 4):
        raise ValueError("Round-03 cell assembly requires model_hw=[352,352], stride=4")
    prior = config.get("prior", config)
    if not isinstance(prior, dict) or not prior:
        raise ValueError("assembly config must contain the training prior")
    _reject_oracle(prior)
    return geometry, prior


def load_assembly_config(path: str) -> dict:
    with open(path, "r", encoding="utf-8-sig") as stream:
        config = json.load(stream)
    _assembly_inputs(config)
    return config


def load_prediction(path, *, assembly: str = "off", assembly_config: dict = None) -> tuple:
    """Read the original arrays and validate production prediction provenance."""
    with np.load(path, allow_pickle=False) as z:
        _reject_oracle(z)
        prob = z["sem"]
        bnd = z["bnd"] if "bnd" in z.files else None
        ctr = np.asarray(z["ctr"], dtype=np.float32) if "ctr" in z.files else None
        pair = z["pair"] if "pair" in z.files else None
        part = None
        if assembly != "off":
            geometry, _ = _assembly_inputs(assembly_config)
            key = "class_prob" if "class_prob" in z.files else "part"
            if key not in z.files:
                raise ValueError(f"{path}: cell assembly requires class_prob or part in the NPZ")
            if "native_hw" in z.files and tuple(z["native_hw"]) != prob.shape:
                raise ValueError(f"{path}: native_hw does not match sem")
            if "model_hw" in z.files and tuple(z["model_hw"]) != tuple(geometry["model_hw"]):
                raise ValueError(f"{path}: model_hw does not match assembly config")
            part = z[key]
    return prob, bnd, pair, ctr, part


_WS_ASSEMBLY_MODES = ("cell-ws", "cell-ws-seeded")


def _watershed_from_full_clusters(bnd: np.ndarray, clusters: np.ndarray,
                                  foreground: np.ndarray) -> np.ndarray:
    """Use the full assembly labels as markers on the native boundary surface.

    Assembly labels every foreground pixel, so all pixels in the mask already
    have fixed markers. The literal watershed leaves the label map unchanged.
    """
    if not np.array_equal(clusters > 0, foreground):
        raise RuntimeError("seeded assembly requires markers at every foreground pixel")
    pred = watershed(bnd, markers=clusters, mask=foreground, connectivity=S8)
    if pred.dtype != clusters.dtype or not np.array_equal(pred, clusters):
        raise RuntimeError("watershed changed the full assembly markers")
    return pred


def _internal_grid_markers(clusters, grid, grid_weights, smoothed_dist):
    """Select one marker for every assembly cluster."""
    height, width = grid_weights.shape
    foreground = clusters > 0
    occupants = {}
    members = {}
    for label, cell in np.unique(np.column_stack((clusters[foreground], grid[foreground])), axis=0).tolist():
        occupants.setdefault(cell, set()).add(label)
        members.setdefault(label, []).append(cell)

    def is_internal(label, cell):
        row, col = divmod(cell, width)
        for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            y, x = row + dr, col + dc
            if 0 <= y < height and 0 <= x < width:
                if any(other != label for other in occupants.get(y * width + x, ())):
                    return False
        return True

    flat_weights = grid_weights.ravel()
    marker_map = np.zeros(clusters.shape, dtype=np.int32)
    fallback_count = 0
    for label, box in enumerate(ndi.find_objects(clusters), start=1):
        if box is None:
            continue
        grid_box = grid[box]
        member_mask = clusters[box] == label
        cells = members[label]
        internal = [cell for cell in cells if is_internal(label, cell)]
        if internal:
            candidate_y, candidate_x = np.nonzero(member_mask & np.isin(grid_box, internal))
            best = int(np.argmax(smoothed_dist[box][candidate_y, candidate_x]))
        else:
            fallback_count += 1
            cell = max(cells, key=lambda cell_id: (flat_weights[cell_id], -cell_id))
            candidate_y, candidate_x = np.nonzero(member_mask & (grid_box == cell))
            cell_y, cell_x = np.nonzero(grid == cell)
            center_y = (cell_y[0] + cell_y[-1]) / 2. - box[0].start
            center_x = (cell_x.min() + cell_x.max()) / 2. - box[1].start
            best = int(np.argmin((candidate_y - center_y) ** 2 + (candidate_x - center_x) ** 2))
        marker_map[box][candidate_y[best], candidate_x[best]] = label
    return marker_map, fallback_count


def _refill_unflooded_labels(labels, foreground):
    """Copy the nearest assigned label into foreground missed during flooding."""
    missing = foreground & (labels == 0)
    count = int(np.count_nonzero(missing))
    if not count:
        return count
    labelled = labels > 0
    if not labelled.any():
        raise RuntimeError("seeded watershed has no labelled pixels for backfill")
    nearest = ndi.distance_transform_edt(~labelled, return_distances=False, return_indices=True)
    missing_y, missing_x = np.nonzero(missing)
    initial_y, initial_x = nearest[:, missing_y, missing_x]
    squared = (missing_y - initial_y) ** 2 + (missing_x - initial_x) ** 2
    # EDT supplies exact nearest distances. Resolve all equal-distance choices
    # explicitly because the EDT implementation does not guarantee raster order.
    from scipy.spatial import cKDTree

    points = np.column_stack(np.nonzero(labelled))
    tree = cKDTree(points)
    queries = np.column_stack((missing_y, missing_x))
    tied = tree.query_ball_point(queries, np.nextafter(np.sqrt(squared), np.inf), return_sorted=True)
    for (y, x), choices, distance2 in zip(queries, tied, squared):
        for index in choices:
            yy, xx = points[index]
            if (y - yy) ** 2 + (x - xx) ** 2 == distance2:
                labels[y, x] = labels[yy, xx]
                break
    return count


def _watershed_from_internal_cells(clusters, foreground, grid_weights, grid):
    if not foreground.any() or not np.array_equal(clusters > 0, foreground):
        raise RuntimeError("seeded watershed requires nonempty assembly clusters covering foreground")
    distance = gaussian(ndi.distance_transform_edt(foreground), sigma=1.0, preserve_range=True)
    markers, fallbacks = _internal_grid_markers(clusters, grid, grid_weights, distance)
    cluster_ids = np.unique(clusters[foreground])
    if not np.array_equal(markers[markers > 0].size, len(cluster_ids)):
        raise RuntimeError("seeded watershed did not produce one marker per cluster")
    components, n_components = ndi.label(foreground, structure=S4)
    seeded_components = np.unique(components[markers > 0]).size
    labels = watershed(-distance, markers=markers, mask=foreground, connectivity=2).astype(np.int32, copy=False)
    filled = _refill_unflooded_labels(labels, foreground)
    if not np.array_equal(labels > 0, foreground):
        raise RuntimeError("seeded watershed changed the foreground support")
    if not np.array_equal(np.unique(labels[foreground]), cluster_ids):
        raise RuntimeError("seeded watershed changed the assembly instance count")
    return labels, {"seeded_n_markers": len(cluster_ids), "seeded_fallback_clusters": fallbacks,
                    "seeded_unseeded_4cc": int(n_components - seeded_components), "seeded_refill_pixels": filled}

def decode_prediction(prob, bnd, pair, ctr, params, merge_thr=0, assembly="off",
                      assembly_config=None, part=None, alpha=0, lam=None):
    """Decode model predictions for the CLI and the paired validation driver."""
    if assembly == "off":
        pred = watershed_instances(prob, bnd, params, ctr=ctr)
        if merge_thr > 0 and pair is not None:
            pred = merge_by_pair(pred, pair, merge_thr)
        return pred, {}

    if assembly not in ("cell-direct", *_WS_ASSEMBLY_MODES):
        raise ValueError(f"unknown assembly mode: {assembly}")
    if merge_thr > 0:
        raise ValueError("--merge-thr > 0 cannot be combined with cell assembly")
    geometry, prior = _assembly_inputs(assembly_config)
    if part is None or bnd is None:
        raise ValueError("cell assembly requires both partition and boundary probabilities")
    if not np.isfinite(alpha) or not -0.5 <= alpha <= 1:
        raise ValueError("alpha must lie in [-0.5, 1]")
    if lam is None:
        lam = 0.25 if assembly in _WS_ASSEMBLY_MODES else 0.0
    if not np.isfinite(lam) or lam < 0 or (assembly == "cell-direct" and lam != 0):
        raise ValueError("lambda must be finite and nonnegative, and zero for cell-direct")

    from instance_assembly import decode_cell

    ws_ref = (watershed_instances(prob, bnd, dict(DEFAULT_PARAMS))
              if assembly in _WS_ASSEMBLY_MODES else None)
    seeded = assembly == "cell-ws-seeded"
    pred, diag = decode_cell(prob, bnd, part, geometry, prior, alpha, lam, ws_ref=ws_ref,
                             return_grid_weights=seeded)
    if ws_ref is not None:
        support = ws_ref > 0
        diag = dict(diag, ws_fg_pixels=int(np.count_nonzero(support)),
                    ws_uncovered_fg_pixels=int(np.count_nonzero((prob >= 0.5) & ~support)))
    if seeded:
        from instance_assembly import native_cell_ids

        grid_weights = diag.pop("grid_weights")
        grid = native_cell_ids(prob.shape, grid_weights.shape)
        pred, seeded_diag = _watershed_from_internal_cells(bnd, pred, prob >= 0.5, grid_weights, grid)
        diag.update(seeded_diag)
    return pred, diag


def _connected(binary: np.ndarray) -> np.ndarray:
    """8-connected components, i.e. what the pinned entry point re-derives."""
    return ndi.label(binary, structure=S8)[0].astype(np.int32, copy=False)


def eval_one(gt: np.ndarray, pred: np.ndarray) -> Dict[str, object]:
    """Score one tile under both paths."""
    gt = np.asarray(gt, dtype=np.int32)
    pred = np.asarray(pred, dtype=np.int32)

    corr: ObjectStats = object_stats(gt, pred)
    pinned: ObjectStats = object_stats(_connected(gt > 0), _connected(pred > 0))
    pix = pixel_stats(gt, pred)

    return {
        "pq_corrected": corr.pq, "rq_corrected": corr.rq, "sq_corrected": corr.sq,
        "tp_corrected": corr.tp, "n_gt": corr.n_true, "n_pred": corr.n_pred,
        "merge_corrected": corr.merge_events, "split_corrected": corr.split_events,
        "pq_pinned": pinned.pq, "rq_pinned": pinned.rq, "sq_pinned": pinned.sq,
        "tp_pinned": pinned.tp, "n_gt_pinned": pinned.n_true, "n_pred_pinned": pinned.n_pred,
        "dice": pix["dice"], "iou": pix["iou"],
        "precision": pix["precision"], "recall": pix["recall"],
    }


def _load_split(manifest_path: str, split: str) -> List[dict]:
    with open(manifest_path, "r", encoding="utf-8") as f:
        m = json.load(f)
    entries = m["entries"] if isinstance(m, dict) and "entries" in m else m
    return [e for e in entries if e.get("split") == split]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred-dir", required=True)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--split", default="test")
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed-mode", default="distance", choices=["distance", "boundary", "center"])
    ap.add_argument("--elev", default="dist", choices=["dist", "bnd", "dist_bnd"])
    ap.add_argument("--merge-thr", type=float, default=0.0,
                    help=">0 enables the region-merging grouping operator")
    ap.add_argument("--min-distance", type=int, default=DEFAULT_PARAMS["min_distance"])
    ap.add_argument("--fg-thr", type=float, default=DEFAULT_PARAMS["fg_thr"])
    ap.add_argument("--assembly", choices=("off", "cell-direct", *_WS_ASSEMBLY_MODES), default="off")
    ap.add_argument("--assembly-config", help="JSON training prior and optional model geometry")
    ap.add_argument("--alpha", type=float, default=0.0, help="partition-prior correction strength")
    ap.add_argument("--lam", type=float, help="watershed prior strength (cell-ws default: 0.25)")
    args = ap.parse_args()

    params = dict(DEFAULT_PARAMS, seed_mode=args.seed_mode,
                  min_distance=args.min_distance, fg_thr=args.fg_thr, elev=args.elev)
    assembly_config = None
    if args.assembly != "off":
        if not args.assembly_config:
            ap.error("cell assembly requires --assembly-config")
        if args.merge_thr > 0:
            ap.error("--merge-thr > 0 cannot be combined with cell assembly")
        if params != DEFAULT_PARAMS:
            ap.error("cell assembly requires the fixed watershed parameters")
        try:
            assembly_config = load_assembly_config(args.assembly_config)
        except (OSError, ValueError) as exc:
            ap.error(str(exc))
    entries = _load_split(args.manifest, args.split)
    if not entries:
        raise SystemExit("no tiles for split %r in %s" % (args.split, args.manifest))
    os.makedirs(args.out, exist_ok=True)

    rows: List[dict] = []
    missing = 0
    for e in entries:
        tid = e["tile_id"]
        npz_path = os.path.join(args.pred_dir, tid.replace("/", "__") + ".npz")
        if not os.path.exists(npz_path):
            missing += 1
            continue
        prob, bnd, pair, ctr, part = load_prediction(npz_path, assembly=args.assembly,
                                                     assembly_config=assembly_config)
        before_decode = perf_counter() if args.assembly != "off" else None
        pred, diag = decode_prediction(prob, bnd, pair, ctr, params, merge_thr=args.merge_thr,
                                       assembly=args.assembly, assembly_config=assembly_config,
                                       part=part, alpha=args.alpha, lam=args.lam)
        decode_elapsed = perf_counter() - before_decode if before_decode is not None else None
        gt = tifffile.imread(e["instancemask"]).astype(np.int32)
        r = eval_one(gt, pred)
        if args.assembly != "off":
            r["decode_s"] = decode_elapsed
            r["assembly_diag"] = json.dumps(diag, ensure_ascii=False, sort_keys=True)
        r["tile_id"] = tid
        r["stain"] = e.get("stain", "?")
        rows.append(r)

    if missing:
        print("WARNING: %d tiles had no prediction file" % missing)

    csv_path = os.path.join(args.out, "per_image.csv")
    keys = ["tile_id", "stain"] + sorted(k for k in rows[0] if k not in ("tile_id", "stain"))
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)

    # image-macro means over the tiles that exist
    macro = macro_average([{k: v for k, v in r.items() if k not in ("tile_id", "stain")}
                           for r in rows])
    summary = {
        "split": args.split,
        "n_tiles_scored": len(rows),
        "n_tiles_missing": missing,
        "params": params,
        "macro": macro,
    }
    if args.assembly != "off":
        default_lam = 0.25 if args.assembly == "cell-ws" else 0.0
        summary.update(assembly=args.assembly, alpha=args.alpha,
                       lam=default_lam if args.lam is None else args.lam)
    with open(os.path.join(args.out, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print("tiles scored: %d (missing %d)" % (len(rows), missing))
    for k in ("pq_corrected", "pq_pinned", "rq_corrected", "rq_pinned",
              "sq_corrected", "sq_pinned", "dice"):
        v = macro.get(k)
        print("  %-14s %s" % (k, "n/a" if v is None else "%.4f" % v))
    print("wrote", csv_path)


if __name__ == "__main__":
    main()
