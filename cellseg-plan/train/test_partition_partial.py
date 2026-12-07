"""Round-04 synthetic checks; real Hiera/GPU training is a separate smoke run."""
from __future__ import annotations

import copy
import importlib.util
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch
import unittest
from contextlib import nullcontext

import numpy as np
import torch
import torch.nn.functional as F

import evaluate
import losses
import targets
import train
from test_model import _DummyBackbone
from wrap_model import SAM2UNetGFB
from gfb_partitions import ALL_PAIRS, PARTITIONS


def mask_from_slots(slots):
    mask = torch.zeros((8, 8), dtype=torch.long)
    for i, values in enumerate(slots):
        y, x = (i // 2) * 4, (i % 2) * 4
        if len(values) == 1:
            mask[y:y+4, x:x+4] = values[0]
        else:
            for j, value in enumerate(values):
                mask[y + j//4, x + j%4] = value
    return mask


def oracle_slots(slots):
    supports = [set(slot) for slot in slots]
    known, same = [], []
    for a, b in ALL_PAIRS:
        s, t = supports[a], supports[b]
        known.append(bool(s and t and (len(s) == len(t) == 1 or not (s & t))))
        same.append(len(s) == len(t) == 1 and s == t)
    allowed = [all(not known[k] or (p[a] == p[b]) == same[k]
                   for k, (a, b) in enumerate(ALL_PAIRS)) for p in PARTITIONS]
    return tuple(torch.tensor(v, dtype=torch.bool) for v in (known, same, allowed))


def make_model():
    return SAM2UNetGFB(backbone=_DummyBackbone(), mode="partition", feedback=False,
                       hidden=16, finetune_encoder=True)


def sample_batch():
    inst = torch.zeros((1, 32, 32), dtype=torch.int32)
    inst[:, :22, :16] = 15
    inst[:, 8:22, 16:22] = 402
    inst[:, 5:7, 13:17] = 57
    return {"image": torch.randn(1, 3, 32, 32), "inst": inst, "valid": torch.ones_like(inst, dtype=torch.bool)}


class TargetsTests(unittest.TestCase):
    def test_canonical_constraints(self):
        cases = [((2,), (2,), (2,), (2,)), ((2,), (101,), (), ()),
                 ((2, 5), (17, 91), (), ()), ((2, 5), (5, 91), (), ()),
                 ((91,), (), (), ()), ((), (), (), ()), ((9,), (9,), (19,), (19,))]
        masks = torch.stack([mask_from_slots(case) for case in cases])
        full, known, same, allowed = targets.partition_constraint_masks(masks)
        old, _ = targets.instance_to_window_class(masks)
        self.assertTrue(torch.equal(full, old))
        for i, case in enumerate(cases):
            for got, want in zip((known, same, allowed), oracle_slots(case)):
                self.assertTrue(torch.equal(got[i, :, 0, 0], want), case)
        self.assertEqual(torch.where(allowed[0, :, 0, 0])[0].tolist(), [0])
        self.assertFalse(bool(allowed[1, 0, 0, 0]))
        self.assertFalse(bool(known[3].any()))
        self.assertTrue(bool(allowed[4:].any(dim=1).all()))

    def test_padding_mask_and_id_permutation(self):
        mask = mask_from_slots(((11, 700), (11,), (91,), ()))
        valid = torch.ones((1, 1, 8, 8), dtype=torch.bool)
        valid[..., 0, 1] = False
        full = targets.partition_constraint_masks(mask, valid)
        explicit = mask.clone()
        explicit[0, 1] = 0
        relabel = torch.zeros_like(explicit)
        for old, new in ((11, 2099), (700, 19), (91, 5545)):
            relabel[explicit == old] = new
        for returned in (targets.partition_constraint_masks(explicit), targets.partition_constraint_masks(relabel)):
            self.assertTrue(all(torch.equal(a, b) for a, b in zip(full, returned)))
        empty = targets.partition_constraint_masks(torch.zeros((4, 7), dtype=torch.long))
        self.assertEqual(empty[3].shape, (1, 15, 0, 0))

    def test_d4_spatial_and_channel_mapping(self):
        fixture = torch.tensor([[2, 2, 7, 15], [2, 3, 7, 0], [9, 3, 0, 15], [2, 2, 9, 15]])
        source = fixture.repeat_interleave(4, 0).repeat_interleave(4, 1)
        source[5, 6] = 9
        base = targets.partition_constraint_masks(source)
        all_pairs = list(ALL_PAIRS)
        for flip in (False, True):
            for rot in range(4):
                def transform(t):
                    return torch.rot90(t.flip(-1) if flip else t, rot, dims=(-2, -1))
                slot_map = transform(torch.arange(4).reshape(2, 2)).flatten().tolist()
                pair_map = [all_pairs.index(tuple(sorted((slot_map[a], slot_map[b])))) for a, b in all_pairs]
                got = targets.partition_constraint_masks(transform(source))
                for idx in (1, 2):
                    self.assertTrue(torch.equal(got[idx], transform(base[idx])[:, pair_map]))
                new_to_old = []
                for partition in PARTITIONS:
                    reordered = [partition[slot_map.index(i)] for i in range(4)]
                    renumber = {v: i for i, v in enumerate(dict.fromkeys(reordered))}
                    new_to_old.append(PARTITIONS.index(tuple(renumber[v] for v in reordered)))
                self.assertTrue(torch.equal(got[3], transform(base[3])[:, new_to_old]))


class LossTests(unittest.TestCase):
    def test_weighted_and_partial_formula(self):
        x = torch.stack([mask_from_slots(slots) for slots in (
            ((2,), (2,), (2,), (2,)), ((2,), (2,), (5,), (5,)),
            ((2,), (2,), (), ()), ((2, 5), (9, 13), (), ()), ((), (), (), ())
        )])
        full, known, same, allowed = targets.partition_constraint_masks(x)
        torch.manual_seed(1031)
        logits = (torch.randn((5, 15, 1, 1)) * 10).requires_grad_()
        lz = logits[:, :, 0, 0]
        l_f = F.cross_entropy(lz[:2], full[:2, 0, 0], reduction="none")
        expect_f = (l_f[0] + 4 * l_f[1]) / 5
        d = []
        for i in (2, 3):
            d.append(torch.logsumexp(lz[i], 0) - torch.logsumexp(lz[i][allowed[i, :, 0, 0]], 0))
        expect_d = (d[0] + 4 * d[1]) / 5
        weighted, weighted_stats = losses.weighted_partition_loss(logits, full)
        self.assertTrue(torch.equal(weighted, expect_f))
        self.assertEqual(weighted_stats["n_D"].item(), 0)
        for coef in (0.5, 0.25):
            partial, stats = losses.partial_partition_loss(logits, full, known, same, allowed, d_coef=coef)
            torch.testing.assert_close(partial, (expect_f + coef * expect_d) / (1 + coef))
            self.assertEqual((int(stats["n_F"]), int(stats["n_D"])), (2, 2))
            torch.testing.assert_close(stats["sumw_D"], torch.tensor(5 / 6))
        partial.backward()
        self.assertTrue(bool(logits.grad.isfinite().all()))
        self.assertEqual(int(torch.count_nonzero(logits.grad[-1])), 0)
        single, _ = losses.partial_partition_loss(logits[2:4], full[2:4], known[2:4], same[2:4], allowed[2:4])
        torch.testing.assert_close(single, expect_d)

    def test_empty_returns_connected_zero_and_rejects_impossible_targets(self):
        logits = torch.randn(1, 15, 1, 1, requires_grad=True)
        full, known, same, allowed = targets.partition_constraint_masks(torch.zeros(8, 8, dtype=torch.long))
        zero, _ = losses.partial_partition_loss(logits, full, known, same, allowed)
        zero.backward()
        self.assertEqual(zero.item(), 0.)
        self.assertEqual(int(torch.count_nonzero(logits.grad)), 0)
        known[:, 0] = True
        with self.assertRaisesRegex(ValueError, "no allowed partition"):
            losses.partial_partition_loss(logits, full, known, same, ~allowed)


class PipelineTests(unittest.TestCase):
    def test_strict_a2ft_loss_and_gradients_are_equal(self):
        torch.manual_seed(1031)
        baseline = make_model().train()
        modern = copy.deepcopy(baseline).train()
        batch = sample_batch()
        optimizer = torch.optim.SGD(modern.parameters(), lr=0.)
        class Scaler:
            @staticmethod
            def scale(loss):
                observed_losses.append(loss.detach().clone())
                return loss

            @staticmethod
            def unscale_(optimizer):
                observed_grads.extend(None if p.grad is None else p.grad.clone() for p in modern.parameters())

            @staticmethod
            def step(optimizer):
                optimizer.step()

            @staticmethod
            def update():
                pass

        old_output = baseline(batch["image"])
        sem, _, _, bnd, aux = old_output
        gt, _ = targets.instance_to_window_class(batch["inst"])
        reference = (losses.semantic_loss(sem.float(), (batch["inst"] > 0).float().unsqueeze(1))
                     + 0.5 * losses.boundary_loss(bnd.float(), targets.instance_to_boundary(batch["inst"], stride=4), pos_weight=10.)
                     + 0.2 * F.nll_loss(torch.log(aux["class_prob"].clamp_min(1e-8)), gt, ignore_index=-100))
        reference.backward()
        captured, observed_losses, observed_grads = [], [], []
        hook = modern.register_forward_hook(lambda _module, _args, output: captured.append(output))
        with (patch.object(targets, "partition_constraint_masks", side_effect=AssertionError("strict built new target")),
              patch.object(train.torch, "autocast", lambda *a, **k: nullcontext())):
            train.epoch_pass(modern, [batch], torch.device("cpu"), optimizer, Scaler(),
                             dict(train.CFG["A2"], partition_supervision="strict"), True)
        hook.remove()
        self.assertTrue(torch.equal(reference, observed_losses[0]))
        for expected, observed in zip(old_output[:4], captured[0][:4]):
            self.assertTrue(torch.equal(expected, observed))
        self.assertEqual(set(aux), set(captured[0][-1]))
        for key in aux:
            self.assertTrue(torch.equal(aux[key], captured[0][-1][key]))
        for param, new_grad in zip(baseline.parameters(), observed_grads):
            self.assertTrue((param.grad is None and new_grad is None) or torch.equal(param.grad, new_grad))

    def test_logits_mode_and_cpu_training_step(self):
        torch.manual_seed(1031)
        model = make_model()
        batch = sample_batch()
        params = set(model.state_dict())
        for mode in ("weighted", "partial"):
            model.train()
            model.gfb_head.return_class_logits = True
            prob = model(batch["image"])[-1]
            self.assertTrue(torch.equal(F.softmax(prob["class_logits"], 1), prob["class_prob"]))
            optimizer = torch.optim.AdamW(model.parameters(), lr=5e-5)
            scaler = torch.cuda.amp.GradScaler(enabled=False)
            cfg = dict(train.CFG["A2"], partition_supervision=mode)
            with patch.object(train.torch, "autocast", lambda *a, **k: nullcontext()):
                value, stats = train.epoch_pass(model, [batch], torch.device("cpu"), optimizer, scaler, cfg, True)
                self.assertTrue(np.isfinite(value))
                self.assertGreater(stats["n_F"], 0)
                self.assertEqual(stats["n_D"] > 0, mode == "partial")
                with patch.object(targets, "partition_constraint_masks", side_effect=AssertionError("val built new target")):
                    val, _ = train.epoch_pass(model, [batch], torch.device("cpu"), None, scaler, cfg, False)
                self.assertTrue(np.isfinite(val))
            print(f"cpu {mode} train_loss={value:.6f} val_loss={val:.6f} n_F={stats['n_F']} n_D={stats['n_D']}")
        self.assertEqual(params, set(model.state_dict()))
        model.eval()
        model.gfb_head.return_class_logits = True
        self.assertNotIn("class_logits", model(batch["image"])[-1])

    def test_infer_export_does_not_load_gt(self):
        spec = importlib.util.spec_from_file_location("round04_infer_test", Path(__file__).with_name("infer.py"))
        infer = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(infer)
        class Trap(dict):
            def __getitem__(self, key):
                if key in {"instancemask", "mask", "inst", "valid", "gt", "allowed", "known"}:
                    raise AssertionError("inference accessed ground truth")
                return super().__getitem__(key)

        def mock_img(path):
            self.assertEqual(path, "image-only")
            return np.zeros((20, 24, 3), dtype=np.float32)

        def model(img):
            sem = torch.full((1, 1, 352, 352), -1.)
            part = torch.zeros((1, 15, 87, 87))
            part[:, 0] = 1.
            return sem, None, None, sem, {"class_prob": part, "pair_prob": torch.ones((1, 6, 87, 87))}

        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            manifest = root / "manifest.json"
            manifest.write_text("[]", encoding="utf-8")
            entries = [Trap(split="val", tile_id="fake", img="image-only", instancemask="missing")] 
            argv = ["infer.py", "--manifest", str(manifest), "--out", tmp, "--ckpt", "stub", "--split", "val", "--export-part"]
            with (patch.object(infer, "build_from_ckpt", return_value=(model, {"size": 352}, {})),
                  patch.object(infer.json, "load", return_value=entries), patch.object(sys, "argv", argv),
                  patch.object(infer, "load_image", side_effect=mock_img),
                  patch.object(evaluate.tifffile, "imread", side_effect=AssertionError("GT read")),
                  patch.object(infer.torch.cuda, "is_available", return_value=False)):
                infer.main()
            with np.load(root / "fake.npz") as export:
                self.assertEqual(set(export.files), {"sem", "bnd", "part", "pair"})
                self.assertEqual(export["part"].shape, (15, 87, 87))
                self.assertTrue(all(np.isfinite(export[key]).all() for key in export.files))

    def test_seeded_decode_is_finite_with_no_gt_access(self):
        sem = np.zeros((32, 32), dtype=np.float32)
        sem[2:14, 3:20] = .9
        bnd = np.full_like(sem, .5)
        part = np.zeros((15, 87, 87), dtype=np.float32)
        part[0] = 1.
        config = {"geometry": {"model_hw": [352, 352], "stride": 4}, "prior": {
            "counts": [1] * 15, "n_valid": 15, "classes_order": "gfb_partitions.PARTITIONS", "split_sha256": "synthetic"}}
        with patch.object(evaluate.tifffile, "imread", side_effect=AssertionError("GT read")):
            usual, _ = evaluate.decode_prediction(sem, bnd, None, None, evaluate.DEFAULT_PARAMS,
                assembly="cell-ws", assembly_config=config, part=part)
            seeded, _ = evaluate.decode_prediction(sem, bnd, None, None, evaluate.DEFAULT_PARAMS,
                assembly="cell-ws-seeded", assembly_config=config, part=part)
        self.assertTrue(np.isfinite(seeded).all())
        self.assertEqual(seeded.dtype, np.int32)
        np.testing.assert_array_equal(seeded > 0, sem >= .5)
        np.testing.assert_array_equal(evaluate._watershed_from_full_clusters(bnd, usual, sem >= .5), usual)

    def test_two_adjacent_clusters_and_single_cell_fallback(self):
        cells = np.array([[1, 1, 2, 2], [1, 1, 2, 2], [1, 1, 2, 3]], dtype=np.int32)
        clusters = cells.repeat(2, 0).repeat(2, 1)
        from instance_assembly import native_cell_ids

        weights = np.ones(cells.shape)
        grid = native_cell_ids(clusters.shape, weights.shape)
        markers, parents, fallbacks, extra = evaluate._internal_grid_markers(clusters, grid, weights)
        self.assertTrue(np.all(markers[:, :2] > 0))
        self.assertTrue(np.all(markers[:, 2:6] == 0))
        self.assertEqual((fallbacks, extra), (1, 0))
        self.assertEqual(set(parents), {0, 1, 2, 3})
        self.assertTrue(np.all(markers[clusters == 3] > 0))
        boundary = np.zeros_like(markers, dtype=np.float32)
        out, diag = evaluate._watershed_from_internal_cells(boundary, clusters, clusters > 0, weights, grid)
        self.assertTrue(np.array_equal(out[markers > 0], markers[markers > 0]))
        self.assertEqual(int(out.max()), diag["seeded_n_markers"])

    def test_seeded_watershed_covers_diagonal_foreground_islands(self):
        clusters = np.zeros((4, 4), dtype=np.int32)
        clusters[1, 1] = clusters[2, 2] = 1
        clusters[0, 1] = 2
        grid = np.arange(16).reshape(4, 4)
        weights = np.ones(grid.shape)
        bnd = np.zeros(grid.shape, dtype=np.float32)
        out, diag = evaluate._watershed_from_internal_cells(bnd, clusters, clusters > 0, weights, grid)
        np.testing.assert_array_equal(out > 0, clusters > 0)
        self.assertGreaterEqual(diag["seeded_n_markers"], 2)


if __name__ == "__main__":
    torch.set_num_threads(2)
    unittest.main()
