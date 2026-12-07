"""Decode native instances using joint partitions of the feature grid."""
from __future__ import annotations

from dataclasses import dataclass
from heapq import heappop, heappush
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
from scipy import ndimage as ndi
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.special import logsumexp

AUDIT = str(Path(__file__).resolve().parents[1] / "audit")
if AUDIT not in sys.path:
    sys.path.insert(0, AUDIT)
from gfb_partitions import ALL_PAIRS, PARTITIONS  # noqa: E402

T = np.array([[labels[a] == labels[b] for a, b in ALL_PAIRS] for labels in PARTITIONS])
BITS = 1 << np.arange(len(ALL_PAIRS))
EPS = 1e-10
S8 = np.ones((3, 3), dtype=bool)
OFFSETS_8 = ((0, 1), (1, 0), (1, 1), (1, -1))


def _window_table():
    tables = {}
    for mask in range(16):
        active = np.array([bool(mask & (1 << a) and mask & (1 << b)) for a, b in ALL_PAIRS])
        if not active.any():
            continue
        relationships, indices = np.unique(T[:, active], axis=0, return_index=True)
        codes = (T[indices] * active * BITS).sum(axis=1)
        dist = (relationships[:, None, :] != T[None, :, active]).sum(axis=2)
        log_kernel = -np.log(4.) * dist
        # Center against the uniform posterior. The additive log(15) cancels
        # in all gains, and makes a uniform posterior's scores zero.
        center = logsumexp(log_kernel, axis=1) - np.log(len(PARTITIONS))
        tables[mask] = codes, log_kernel, center
    return tables


WINDOW_TABLE = _window_table()


def _validate_probs(values, shape, name):
    values = np.asarray(values)
    if (values.shape != shape or not np.isfinite(values).all()
            or np.any(values < 0) or np.any(values > 1)):
        raise ValueError(f"{name} must have shape {shape} and finite probabilities in [0,1]")
    return values


def calibrated_log_probs(part, prior, alpha):
    """Normalize the 15-way posterior after Laplace-smoothed prior correction."""
    if not np.isfinite(alpha) or not -0.5 <= alpha <= 1:
        raise ValueError("alpha must lie in [-0.5, 1]")
    if (prior.get("classes_order") != "gfb_partitions.PARTITIONS"
            or not isinstance(prior.get("split_sha256"), str) or not prior["split_sha256"]):
        raise ValueError("prior requires the canonical class order and a split hash")
    counts = np.asarray(prior["counts"], dtype=np.float64)
    if (counts.shape != (len(PARTITIONS),) or not np.isfinite(counts).all()
            or np.any(counts < 0) or np.any(counts != np.floor(counts))
            or counts.sum() <= 0 or counts.sum() != prior.get("n_valid")):
        raise ValueError("prior requires 15 nonnegative integer counts summing to n_valid > 0")
    with np.errstate(divide="ignore"):
        log_probs = np.log(part.astype(np.float64, copy=False))
    log_probs -= alpha * np.log((counts + 1) / (counts.sum() + len(PARTITIONS)))[:, None, None]
    normalizer = logsumexp(log_probs, axis=0, keepdims=True)
    if not np.isfinite(normalizer).all():
        raise ValueError("class_prob has at least one window of zero total probability")
    return log_probs - normalizer


def _neighbor_views(image, dy, dx):
    h, w = image.shape
    return (image[:h-dy, max(0, -dx):w-max(0, dx)],
            image[dy:, max(0, dx):w-max(0, -dx)])


def native_cell_ids(shape, grid_shape):
    h, w = shape
    rows, cols = grid_shape
    gy = ((2 * np.arange(h) + 1) * rows) // (2 * h)
    gx = ((2 * np.arange(w) + 1) * cols) // (2 * w)
    return gy[:, None] * cols + gx


def make_atoms(foreground, grid_shape):
    """Find the native 4-components inside each cell and order by first pixel."""
    rows, cols = grid_shape
    grid = native_cell_ids(foreground.shape, grid_shape)
    locations = np.flatnonzero(foreground)
    n_pixels = len(locations)
    image = np.full(foreground.shape, -1, dtype=np.int32)
    image.ravel()[locations] = np.arange(n_pixels, dtype=np.int32)
    starts, ends = [], []
    for dy, dx in OFFSETS_8[:2]:
        u, v = _neighbor_views(image, dy, dx)
        gu, gv = _neighbor_views(grid, dy, dx)
        keep = (u >= 0) & (v >= 0) & (gu == gv)
        starts.append(u[keep])
        ends.append(v[keep])
    edges = coo_matrix((np.ones(sum(len(x) for x in starts), dtype=np.int8),
                        (np.concatenate(starts), np.concatenate(ends))),
                       shape=(n_pixels, n_pixels)).tocsr()
    n_atoms, atom_ids = connected_components(edges, directed=False)
    first = np.full(n_atoms, foreground.size, dtype=np.int64)
    np.minimum.at(first, atom_ids, locations)
    order = np.argsort(first)
    inverse = np.empty(n_atoms, dtype=np.int32)
    inverse[order] = np.arange(n_atoms, dtype=np.int32)
    atom_ids = inverse[atom_ids]
    image.ravel()[locations] = atom_ids
    sizes = np.bincount(atom_ids, minlength=n_atoms)
    atom_cells = grid.ravel()[first[order]]
    representatives = np.full(rows * cols, -1, dtype=np.int32)
    if n_atoms:
        # In each cell pick the largest atom, then the earliest raster pixel.
        priority = np.lexsort((np.arange(n_atoms), -sizes, atom_cells))
        _, first_in_cell = np.unique(atom_cells[priority], return_index=True)
        winners = priority[first_in_cell]
        representatives[atom_cells[winners]] = winners
    return image, representatives.reshape(grid_shape), sizes, atom_cells, np.bincount(grid.ravel(), minlength=rows * cols)


def physical_edges(atom_map, n_atoms):
    """Return the 8-neighbor atom graph and identify its 4-contact subset."""
    keys = []
    for dy, dx in OFFSETS_8:
        u, v = _neighbor_views(atom_map, dy, dx)
        keep = (u >= 0) & (v >= 0) & (u != v)
        a, b = u[keep].astype(np.int64), v[keep].astype(np.int64)
        keys.append(np.minimum(a, b) * n_atoms + np.maximum(a, b))
    all_edges = np.unique(np.concatenate(keys))
    return (all_edges // n_atoms, all_edges % n_atoms,
            np.isin(all_edges, np.concatenate(keys[:2])))


@dataclass
class Factors:
    atoms: list
    scores: np.ndarray
    weights: list
    windows_by_atom: list
    mutex_pairs: set
    trusted_negative_observations: int
    trusted_windows: int
    partial_windows: int


def build_factors(log_probs, representatives, reliability):
    rep = representatives
    atoms = np.stack((rep[:-1, :-1], rep[:-1, 1:], rep[1:, :-1], rep[1:, 1:]), axis=-1)
    atoms = atoms.reshape(-1, 4)
    present = atoms >= 0
    n_present = present.sum(axis=1)
    use = n_present >= 2
    atoms, present, n_present = atoms[use], present[use], n_present[use]
    logs = log_probs.reshape(len(PARTITIONS), -1)[:, use].T
    # The extra reliability entry maps all absent slots to +inf in the min.
    weights = (n_present / 4.) ** 2 * np.r_[reliability, np.inf][atoms].min(axis=1)
    masks = present @ (1 << np.arange(4))
    scores = np.zeros((len(atoms), 64), dtype=np.float64)
    for mask, (codes, kernel, center) in WINDOW_TABLE.items():
        indices = np.flatnonzero(masks == mask)
        if len(indices):
            scores[np.ix_(indices, codes)] = logsumexp(logs[indices, None, :] + kernel, axis=2) - center
    windows_by_atom = [set() for _ in reliability]
    slot_rows = [tuple(int(a) for a in row) for row in atoms]
    for i, row in enumerate(slot_rows):
        for atom in row:
            if atom >= 0:
                windows_by_atom[atom].add(i)
    # One strong trusted observation cannot erase a contrary trusted observation.
    trusted = (n_present == 4) & (weights >= 0.5)
    psame = np.exp(logs[trusted]) @ T
    mutex_agreement = {}
    for row, score in zip(atoms[trusted].tolist(), psame.tolist()):
        for (a, b), p_same in zip(ALL_PAIRS, score):
            edge = tuple(sorted((row[a], row[b])))
            mutex_agreement[edge] = mutex_agreement.get(edge, True) and (1. - p_same >= 0.95)
    mutex_pairs = {key for key, agreed in mutex_agreement.items() if agreed}
    return Factors(slot_rows, scores, weights.tolist(), windows_by_atom, mutex_pairs,
                   int(np.count_nonzero(1. - psame >= 0.95)), int(trusted.sum()), int((n_present < 4).sum()))


def _ws_per_atom(atom_map, sizes, watershed):
    take = atom_map >= 0
    ids, ws = atom_map[take], watershed[take]
    low = np.full(len(sizes), np.iinfo(np.int64).max, dtype=np.int64)
    high = np.zeros(len(sizes), dtype=np.int64)
    np.minimum.at(low, ids, ws)
    np.maximum.at(high, ids, ws)
    return np.where(low == high, high, 0)


def make_graph(atom_map, sizes, lam, ws_ref):
    starts, ends, orthogonal = physical_edges(atom_map, len(sizes))
    contacts = np.bincount(np.r_[starts, ends], minlength=len(sizes))
    graph = [dict() for _ in sizes]
    ws_atoms = None
    if ws_ref is not None:
        ws_atoms = _ws_per_atom(atom_map, sizes, ws_ref)
        meaningful = orthogonal & (ws_atoms[starts] > 0) & (ws_atoms[ends] > 0)
        sign = np.where(ws_atoms[starts] == ws_atoms[ends], 1., -1.)
        prior_gain = lam * np.where(meaningful, sign, 0.) / np.maximum(contacts[starts], contacts[ends])
    else:
        prior_gain = np.zeros(len(starts))
    for a, b, score in zip(starts.tolist(), ends.tolist(), prior_gain.tolist()):
        graph[a][b] = graph[b][a] = score
    return graph, ws_atoms


class Agglomerator:
    """Versioned heap for exactly re-scored affected physical root links."""

    def __init__(self, graph, factors, full_scan=False):
        self.graph = graph
        self.factors = factors
        self.full_scan = full_scan
        self.parent = list(range(len(graph)))
        self.factor_roots = [list(row) for row in factors.atoms]
        self.factor_codes = [0] * len(self.factor_roots)
        self.mutex = [set() for _ in graph]
        for a, b in factors.mutex_pairs:
            self.mutex[a].add(b)
            self.mutex[b].add(a)
        self.heap = []
        self.versions = {}
        self.version = 0
        self.merges = 0
        self.ws_only = 0
        self.hard_rejection_checks = 0
        self.rejected_atom_root_pairs = set()
        self.merge_history = [] if full_scan else None

    def root(self, atom):
        while self.parent[atom] != atom:
            self.parent[atom] = self.parent[self.parent[atom]]
            atom = self.parent[atom]
        return atom

    @staticmethod
    def relation_code(roots):
        a, b, c, d = roots
        return ((1 if a >= 0 and a == b else 0) | (2 if a >= 0 and a == c else 0)
                | (4 if a >= 0 and a == d else 0) | (8 if b >= 0 and b == c else 0)
                | (16 if b >= 0 and b == d else 0) | (32 if c >= 0 and c == d else 0))

    def gain(self, a, b):
        ids = self.factors.windows_by_atom[a] & self.factors.windows_by_atom[b]
        joint = 0.
        for i in sorted(ids):
            roots = self.factor_roots[i]
            joined = [a if r == b else r for r in roots]
            values = self.factors.scores[i]
            joint += self.factors.weights[i] * (values[self.relation_code(joined)] - values[self.factor_codes[i]])
        return joint + self.graph[a][b], not ids

    def candidate(self, a, b):
        if b in self.mutex[a]:
            self.hard_rejection_checks += 1
            self.rejected_atom_root_pairs.add((a, b))
            return None
        gain, ws_only = self.gain(a, b)
        if gain > EPS:
            return (-gain, a, b, ws_only)
        return None

    def refresh(self, a, b):
        self.version += 1
        self.versions[(a, b)] = self.version
        record = self.candidate(a, b)
        if record is not None:
            heappush(self.heap, (*record, self.version))

    def combine(self, a, b):
        # a < b. Roots therefore always identify the earliest atom in a cluster.
        self.parent[b] = a
        self.graph[a].pop(b)
        self.graph[b].pop(a)
        for k, value in self.graph[b].items():
            merged = self.graph[a].get(k, 0.) + value
            self.graph[a][k] = self.graph[k][a] = merged
            del self.graph[k][b]
        self.graph[b].clear()
        for k in self.mutex[b]:
            self.mutex[k].remove(b)
            self.mutex[k].add(a)
            self.mutex[a].add(k)
        self.mutex[b].clear()
        changed = self.factors.windows_by_atom[b]
        self.factors.windows_by_atom[a].update(changed)
        affected = {tuple(sorted((a, k))) for k in self.graph[a]}
        for i in changed:
            row = self.factor_roots[i]
            row[:] = [a if x == b else x for x in row]
            self.factor_codes[i] = self.relation_code(row)
            # A third-party edge also changes when the window's current
            # relationship pattern changes, even if neither endpoint moved.
            for ia, ib in ALL_PAIRS:
                u, v = row[ia], row[ib]
                if u >= 0 and v >= 0 and v in self.graph[u]:
                    affected.add((min(u, v), max(u, v)))
        changed.clear()
        return affected

    def _edges(self):
        return ((a, b) for a, neighbors in enumerate(self.graph) for b in neighbors if a < b)

    def run(self):
        if not self.full_scan:
            for a, b in self._edges():
                self.refresh(a, b)
        while True:
            if self.full_scan:
                records = (self.candidate(a, b) for a, b in self._edges())
                item = min((r for r in records if r is not None), default=None)
                if item is None:
                    break
                _, a, b, ws_only = item
                self.merge_history.append((a, b))
            else:
                if not self.heap:
                    break
                _, a, b, ws_only, version = heappop(self.heap)
                if b not in self.graph[a] or self.versions.get((a, b)) != version:
                    continue
            self.merges += 1
            self.ws_only += ws_only
            affected = self.combine(a, b)
            if not self.full_scan:
                for u, v in sorted(affected):
                    self.refresh(u, v)
        return np.array([self.root(a) for a in range(len(self.parent))], dtype=np.int32)


def _check_labels(labels, foreground, atom_roots, mutex_pairs):
    if labels.dtype != np.int32 or not np.array_equal(labels > 0, foreground):
        raise RuntimeError("assembly changed the foreground support or output dtype")
    if any(atom_roots[a] == atom_roots[b] for a, b in mutex_pairs):
        raise RuntimeError("assembly violated a hard different-instance constraint")
    for label, box in enumerate(ndi.find_objects(labels), 1):
        if ndi.label(labels[box] == label, structure=S8)[1] != 1:
            raise RuntimeError(f"assembly produced non-8-connected instance {label}")


def decode_cell(sem, bnd, class_prob, geometry, prior, alpha, lam, ws_ref=None, *, return_grid_weights=False):
    """Decode only from the model arrays, fixed geometry/prior, and optional W."""
    start = perf_counter()
    sem = np.asarray(sem)
    if sem.ndim != 2 or not sem.size:
        raise ValueError("sem must be a nonempty 2D array")
    _validate_probs(sem, sem.shape, "sem")
    bnd = _validate_probs(bnd, sem.shape, "bnd")
    stride = geometry.get("stride", 4)
    sy, sx = geometry["model_hw"]
    if stride != 4 or any(not isinstance(s, (int, np.integer)) or s < 8 or s % 4 for s in (sy, sx)):
        raise ValueError("model_hw must hold two multiples of four >= 8 with stride=4")
    if geometry.get("posterior_origin", "model") != "model":
        raise ValueError("production assembly requires model posteriors")
    if "native_hw" in geometry and tuple(geometry["native_hw"]) != sem.shape:
        raise ValueError("geometry native_hw differs from sem")
    grid_shape = sy // stride, sx // stride
    part = _validate_probs(class_prob, (len(PARTITIONS), grid_shape[0]-1, grid_shape[1]-1), "class_prob")
    log_probs = calibrated_log_probs(part, prior, alpha)
    foreground = sem >= 0.5
    if not np.isfinite(lam) or lam < 0 or (lam > 0 and ws_ref is None):
        raise ValueError("lam must be finite and nonnegative, and positive lam requires ws_ref")
    if ws_ref is not None:
        ws_ref = np.asarray(ws_ref)
        if (ws_ref.shape != sem.shape or ws_ref.dtype.kind not in "iu"
                or np.any(ws_ref < 0) or np.any((ws_ref > 0) & ~foreground)):
            raise ValueError("ws_ref must be nonnegative integer labels within the predicted foreground")

    atom_map, reps, sizes, atom_cells, pixel_counts = make_atoms(foreground, grid_shape)
    if len(sizes):
        bnd_sum = np.bincount(atom_map[foreground], weights=bnd[foreground], minlength=len(sizes))
        reliability = sizes / pixel_counts[atom_cells] * (1. - 0.5 * bnd_sum / sizes)
    else:
        reliability = np.empty(0)
    factors = build_factors(log_probs, reps, reliability)
    graph, ws_atoms = make_graph(atom_map, sizes, lam, ws_ref)
    n_edges = sum(len(nbrs) for nbrs in graph) // 2
    solver = Agglomerator(graph, factors)
    roots = solver.run()
    clusters, inverse = np.unique(roots, return_inverse=True)
    labels = np.zeros(sem.shape, dtype=np.int32)
    labels[foreground] = inverse[atom_map[foreground]] + 1
    _check_labels(labels, foreground, roots, factors.mutex_pairs)
    diag = {
        "n_atoms": len(sizes), "n_clusters": len(clusters), "n_edges": n_edges,
        "n_windows": len(factors.atoms), "n_partial_windows": factors.partial_windows,
        "n_trusted_windows": factors.trusted_windows,
        "n_hard_observations": factors.trusted_negative_observations,
        "n_hard_pairs": len(factors.mutex_pairs), "n_hard_rejected": len(solver.rejected_atom_root_pairs),
        "n_hard_rejection_checks": solver.hard_rejection_checks,
        "n_merges": solver.merges, "n_ws_only": solver.ws_only,
        "ws_unlabelled_foreground_px": None, "n_cross_ws_clusters": None, "n_split_ws_basins": None,
        "decode_elapsed_s": perf_counter() - start,
    }
    if ws_atoms is not None:
        support = (ws_ref > 0) & foreground
        overlap = np.unique(np.column_stack((ws_ref[support], labels[support])), axis=0)
        _, w_counts = np.unique(overlap[:, 0], return_counts=True)
        _, l_counts = np.unique(overlap[:, 1], return_counts=True)
        diag.update(ws_unlabelled_foreground_px=int(np.count_nonzero(foreground & ~support)),
                    n_cross_ws_clusters=int(np.count_nonzero(l_counts > 1)),
                    n_split_ws_basins=int(np.count_nonzero(w_counts > 1)))
    if return_grid_weights:
        occupied = reps >= 0
        window_used = (occupied[:-1, :-1].astype(np.int8) + occupied[:-1, 1:]
                       + occupied[1:, :-1] + occupied[1:, 1:]) >= 2
        window_weights = np.zeros(window_used.shape, dtype=np.float64)
        window_weights[window_used] = factors.weights
        grid_weights = np.zeros(grid_shape, dtype=np.float64)
        for rows, cols in ((slice(None, -1), slice(None, -1)), (slice(None, -1), slice(1, None)),
                           (slice(1, None), slice(None, -1)), (slice(1, None), slice(1, None))):
            view = grid_weights[rows, cols]
            np.maximum(view, window_weights, out=view)
        diag["grid_weights"] = grid_weights
    return labels, diag
