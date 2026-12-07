"""Synthetic regression tests for the Round-03 decoder and evaluator dispatch."""
from __future__ import annotations

import copy
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

import evaluate
import instance_assembly as ia

GEOMETRY = {"model_hw": [8, 12], "stride": 4}
PRIOR = {"counts": [986, *([1] * 14)], "n_valid": 1000,
         "classes_order": "gfb_partitions.PARTITIONS", "split_sha256": "synthetic"}


def simple_tile(geometry=GEOMETRY):
    h, w = geometry["model_hw"]
    sem = np.ones((h, w), dtype=np.float32)
    part = np.zeros((len(ia.PARTITIONS), h//4-1, w//4-1), dtype=np.float64)
    part[0] = 1.
    return sem, np.zeros_like(sem), part


def decode(sem, bnd, part, *, geometry=GEOMETRY, prior=PRIOR, alpha=0., lam=0., ws_ref=None):
    return ia.decode_cell(sem, bnd, part, geometry, prior, alpha, lam, ws_ref)


class AssemblyTests(unittest.TestCase):
    def test_alpha_zero_ignores_prior_and_repeats(self):
        rng = np.random.default_rng(1031)
        sem, bnd, part = simple_tile()
        part = rng.dirichlet(np.ones(15), size=part.shape[1:]).transpose(2, 0, 1)
        uniform = dict(PRIOR, counts=[1] * 15, n_valid=15)
        a, d = decode(sem, bnd, part)
        b, e = decode(sem, bnd, part, prior=uniform)
        np.testing.assert_array_equal(a, b)
        for values in (d, e):
            values.pop("decode_elapsed_s")
        self.assertEqual(d, e)
        self.assertEqual(a.dtype, np.int32)

    def test_empty_single_pixel_nonsquare_and_disconnected_in_cell(self):
        sem, bnd, part = simple_tile()
        sem.fill(0)
        out, stats = decode(sem, bnd, part)
        self.assertEqual(stats["n_atoms"], 0)
        self.assertEqual(np.count_nonzero(out), 0)
        sem[1, 1] = 1
        out, stats = decode(sem, bnd, part)
        self.assertEqual(stats["n_atoms"], 1)
        self.assertEqual(out[1, 1], 1)
        sem[2, 2] = 1
        out, stats = decode(sem, bnd, part)
        self.assertEqual(stats["n_atoms"], 2)
        self.assertEqual(stats["n_edges"], 1)
        self.assertNotEqual(out[1, 1], out[2, 2])
        atom_map, representatives, sizes, _, _ = ia.make_atoms(sem > 0, (2, 3))
        self.assertEqual(representatives[0, 0], atom_map[1, 1])
        np.testing.assert_array_equal(sizes, [1, 1])
        np.testing.assert_array_equal(out > 0, sem > 0)

    def test_representative_and_oracle_origin(self):
        sem, bnd, part = simple_tile()
        sem[:4, :4] = 0
        sem[0, 0] = 1
        sem[2:4, 2:4] = 1
        atom_map, reps, _, _, _ = ia.make_atoms(sem > 0, (2, 3))
        self.assertEqual(reps[0, 0], atom_map[2, 2])
        with self.assertRaisesRegex(ValueError, "model posteriors"):
            decode(sem, bnd, part, geometry=dict(GEOMETRY, posterior_origin="oracle"))
        with self.assertRaisesRegex(ValueError, "shape"):
            decode(sem, bnd, part[:, :, :1])
        part[:, 0, 0] = 0
        with self.assertRaisesRegex(ValueError, "zero total probability"):
            decode(sem, bnd, part)

    def test_joint_potential_and_uniform_reference(self):
        sem, bnd, _ = simple_tile()
        reps = np.arange(4).reshape(2, 2)
        rel = np.ones(4)
        p = np.zeros(15)
        p[[0, -1]] = 0.5
        q = np.array([0.25 if max(counts) == 3 else 0. for counts in
                      (np.bincount(row) for row in ia.PARTITIONS)])
        np.testing.assert_array_equal(p @ ia.T, q @ ia.T)
        with np.errstate(divide="ignore"):
            s1 = ia.build_factors(np.log(p[:, None, None]), reps, rel).scores
            s2 = ia.build_factors(np.log(q[:, None, None]), reps, rel).scores
        self.assertTrue(np.isfinite(s1).all() and np.isfinite(s2).all())
        self.assertFalse(np.allclose(s1, s2))
        uniform = ia.build_factors(np.full((15, 1, 1), -np.log(15.)), reps, rel)
        np.testing.assert_allclose(uniform.scores, 0., atol=1e-14)

    def test_hard_mutex_uses_calibration_and_all_trusted_views(self):
        sem, bnd, part = simple_tile()
        part[0] = .9
        part[-1] = .1
        _, nominal = decode(sem, bnd, part)
        _, calibrated = decode(sem, bnd, part, alpha=1.)
        self.assertEqual(nominal["n_hard_pairs"], 0)
        self.assertGreater(calibrated["n_hard_pairs"], 0)
        # The two full windows share a vertical edge and disagree on it.
        part.fill(0.)
        part[-1, 0, 0] = part[0, 0, 1] = 1.
        logp = ia.calibrated_log_probs(part, PRIOR, 0.)
        reps = np.arange(6).reshape(2, 3)
        result = ia.build_factors(logp, reps, np.ones(6))
        self.assertEqual(result.trusted_negative_observations, 6)
        self.assertEqual(len(result.mutex_pairs), 5)
        self.assertNotIn((1, 4), result.mutex_pairs)
        weak = ia.build_factors(logp, reps, np.full(6, 0.49))
        self.assertFalse(weak.mutex_pairs)

    def test_mutex_prevents_long_chain(self):
        graph = [dict() for _ in range(8)]
        for i in range(7):
            graph[i][i+1] = graph[i+1][i] = 1.
        factors = ia.Factors([], np.empty((0, 64)), [], [set() for _ in graph], {(0, 7)}, 1, 0, 0)
        solver = ia.Agglomerator(graph, factors)
        roots = solver.run()
        np.testing.assert_array_equal(roots, [0, 0, 0, 0, 0, 0, 0, 7])
        self.assertEqual(solver.merges, 6)
        self.assertGreater(solver.hard_rejection_checks, 0)

    def test_heap_agrees_with_full_rescan(self):
        rng = np.random.default_rng(1031)
        for _ in range(12):
            fg = rng.random((12, 12)) > .2
            cells = (3, 3)
            atom_map, reps, sizes, _, _ = ia.make_atoms(fg, cells)
            geometry = {"model_hw": [12, 12]}
            part = rng.dirichlet(np.ones(15), size=(2, 2)).transpose(2, 0, 1)
            rel = rng.random(len(sizes))
            factors = ia.build_factors(ia.calibrated_log_probs(part, PRIOR, .5), reps, rel)
            graph, _ = ia.make_graph(atom_map, sizes, .25, fg.astype(np.int32))
            exact = ia.Agglomerator(copy.deepcopy(graph), copy.deepcopy(factors), full_scan=True).run()
            heap = ia.Agglomerator(graph, factors).run()
            np.testing.assert_array_equal(heap, exact)

    def test_off_dispatch_matches_original_eval_and_pair(self):
        sem = np.zeros((24, 26), dtype=np.float32)
        sem[4:20, 3:23] = 1
        bnd = np.zeros_like(sem)
        params = evaluate.DEFAULT_PARAMS
        w = evaluate.watershed_instances(sem, bnd, params, ctr=None)
        pair = np.ones((6, 3, 3), dtype=np.float16)
        for thr in (0., .95):
            expected = w if thr == 0 else evaluate.merge_by_pair(w, pair, thr)
            observed, _ = evaluate.decode_prediction(sem, bnd, pair, None, params, merge_thr=thr)
            self.assertTrue(np.array_equal(expected, observed))
            self.assertEqual(evaluate.eval_one(w, expected), evaluate.eval_one(w, observed))

    def test_direct_dispatch_never_calls_watershed_or_gt_reader(self):
        geometry = {"model_hw": [352, 352], "stride": 4}
        sem, bnd, part = simple_tile(geometry)
        sem[8:, :] = 0.
        sem[:, 12:] = 0.
        config = {"geometry": geometry, "prior": PRIOR}
        with (patch.object(evaluate, "watershed_instances", side_effect=AssertionError("watershed called")),
              patch.object(evaluate.tifffile, "imread", side_effect=AssertionError("GT read")),
              patch("builtins.open", side_effect=AssertionError("read attempted"))):
            observed, _ = evaluate.decode_prediction(sem, bnd, None, None, evaluate.DEFAULT_PARAMS,
                assembly="cell-direct", assembly_config=config, part=part, lam=0.)
        np.testing.assert_array_equal(observed, sem.astype(np.int32))

    def test_no_seed_support_is_counted_and_foreground_preserved(self):
        sem, bnd, part = simple_tile()
        sem[:4, :4] = 0
        sem[1, 1] = 1
        watershed = (sem > 0).astype(np.int32)
        watershed[1, 1] = 0
        observed, diag = decode(sem, bnd, part, lam=.25, ws_ref=watershed)
        self.assertEqual(diag["ws_unlabelled_foreground_px"], 1)
        np.testing.assert_array_equal(observed > 0, sem > 0)


if __name__ == "__main__":
    unittest.main()
