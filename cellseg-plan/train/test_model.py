"""CPU 自测:GFB 接线 + 目标构造 + 损失 + 包装器(不需要 SAM2、不需要 GPU)。

覆盖的断言(对应任务书)
-----------------------
1. 边界头输出形状 (B,1,H/4,W/4);
2. `class_prob` 每个窗口 15 类之和为 1;
3. 无效窗口被 `ignore_index=-100` 忽略(改标签/改无效窗口处的预测都不改变 loss);
4. 一致性损失在"两个重叠窗口完全一致"时为 0,且**对角对冗余=1 因而不受约束**;
5. 全链路可反传(梯度非 None),含 `GFBHead` 单独链路与"假骨干 + GFB"整条链路。

另外保留了上游 `audit/gfb_module.py` 的回归测试(前向成功、形状、feedback 两遍不同),
以及 `freeze_encoder` / `build_model` 的开关测试。

远程运行(本机 Windows 与 Linux GPU 机器命令相同)
--------------------------------------------------
    cd cellseg-plan
    python -m py_compile train/gfb_side.py train/targets.py train/losses.py \
                             train/wrap_model.py train/test_model.py
    python train/test_model.py            # 纯 CPU,约 1 分钟,退出码 0 = 全过

需要真骨干时(另需 sam2 + hydra + sam2_hiera_large.pt):
    python -c "import sys; sys.path[:0]=['train','audit']; import wrap_model as W; \
m = W.build_model({'hiera_ckpt':'/data/sam2_hiera_large.pt','mode':'partition', \
'feedback':True,'boundary':True,'finetune_encoder':True}); print(m.gfb_head, m.finetune_encoder)"

    # 单 tile 前向形状(把 <tile> 换成真实 256x256 输入):
    # sem,o1,o2,bl,aux = m(torch.randn(1,3,256,256)); 预期
    #   sem (1,1,256,256) / o1,o2 (1,1,256,256) /
    #   bl (1,1,64,64) / aux['class_prob'] (1,15,63,63)

注意:边界头在 1/4 尺度,`targets.instance_to_boundary(inst, stride=4)` 直接产出
同尺度的离散边界带;**不要**对边界带做双线性插值。
"""
from __future__ import annotations

import sys
import traceback
from pathlib import Path

import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
AUDIT = HERE.parent / "audit"
for _p in (str(HERE), str(AUDIT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import gfb_module  # noqa: E402
import losses as L  # noqa: E402
import targets as T  # noqa: E402
import wrap_model as W  # noqa: E402
from gfb_side import N_CLASSES, GFBHead  # noqa: E402

_FAILED = []


def _check(cond, msg: str) -> None:
    if not bool(cond):
        raise AssertionError(msg)


def _f(t: torch.Tensor) -> float:
    """标量张量 -> float(先 detach,避免 requires_grad 警告)。"""
    return float(t.detach())


def _two_halves(n: int = 16, a: int = 5, b: int = 7) -> torch.Tensor:
    """n×n 两张图:左半 a、右半 b,全前景、无混合格。"""
    inst = torch.zeros(1, n, n, dtype=torch.long)
    inst[:, :, : n // 2] = a
    inst[:, :, n // 2 :] = b
    return inst


# ---------------------------------------------------------------- 1. upstream
def test_upstream_gfb_regression() -> None:
    """audit/gfb_module.py 的回归测试(此前 3 处缺陷的守门测试)。"""
    torch.manual_seed(0)
    b, c, h, w = 2, 16, 32, 32
    for mode in ("edge", "partition"):
        for fb in (False, True):
            m = gfb_module.GFB(c, hidden=32, mode=mode, feedback=fb)
            x = torch.randn(b, c, h, w, requires_grad=True)
            o = m(x)
            _check(tuple(o["class_prob"].shape) == (b, N_CLASSES, h - 1, w - 1),
                   "class_prob shape %r" % (tuple(o["class_prob"].shape),))
            _check(tuple(o["pair_prob"].shape) == (b, 6, h - 1, w - 1),
                   "pair_prob shape %r" % (tuple(o["pair_prob"].shape),))
            s = o["class_prob"].sum(1)
            _check(torch.allclose(s, torch.ones_like(s), atol=1e-5),
                   "class_prob does not sum to 1")
            if fb:
                _check("class_prob_pass1" in o, "feedback=True must expose pass1")
                _check(not torch.allclose(o["class_prob"], o["class_prob_pass1"]),
                       "feedback had no effect")
            (o["class_prob"].sum() + o["pair_prob"].sum()).backward()
            _check(x.grad is not None and bool(torch.isfinite(x.grad).all()),
                   "no finite grad through GFB (%s, fb=%r)" % (mode, fb))
    print("  upstream GFB: 4 combos forward+backward OK")


# ---------------------------------------------------------------- 2. GFBHead
def test_gfb_head() -> None:
    torch.manual_seed(0)
    b, c, h, w = 2, 64, 64, 64
    x = torch.randn(b, c, h, w)
    for mode in ("partition", "edge"):
        for fb in (True, False):
            head = GFBHead(in_ch=c, hidden=32, mode=mode, feedback=fb, ctx=1).eval()
            out = head(x)
            bl = out["boundary_logits"]
            # 断言 1:边界头输出形状 (B,1,H/4,W/4)
            _check(tuple(bl.shape) == (b, 1, h, w),
                   "boundary_logits shape %r" % (tuple(bl.shape),))
            aux = out["aux"]
            _check(tuple(aux["class_prob"].shape) == (b, N_CLASSES, h - 1, w - 1),
                   "class_prob shape %r" % (tuple(aux["class_prob"].shape),))
            _check(tuple(aux["pair_prob"].shape) == (b, 6, h - 1, w - 1),
                   "pair_prob shape %r" % (tuple(aux["pair_prob"].shape),))
            # 断言 2:每个窗口 15 类之和为 1
            s = aux["class_prob"].sum(1)
            _check(torch.allclose(s, torch.ones_like(s), atol=1e-5),
                   "class_prob does not sum to 1 (%s, fb=%r)" % (mode, fb))
            _check(_f(aux["pair_prob"].min()) >= 0.0 and _f(aux["pair_prob"].max()) <= 1.0,
                   "pair_prob out of [0,1]")
            if fb:
                _check("class_prob_pass1" in aux and "pair_prob_pass1" in aux,
                       "feedback=True must expose pass1 in aux")
                _check(not torch.allclose(aux["class_prob"], aux["class_prob_pass1"]),
                       "feedback did not change the second pass")
                _check(not torch.allclose(out["feat_out"], x),
                       "feat_out must be the re-averaged feature when feedback=True")
            else:
                _check("class_prob_pass1" not in aux,
                       "feedback=False must not invent a pass1")
                _check(out["feat_out"] is x,
                       "feedback=False must return the input feature as feat_out")
    print("  boundary (2,1,64,64) / class_prob (2,15,63,63), sum-to-1 OK (4 combos)")

    head = GFBHead(in_ch=c, hidden=16, feedback=False, boundary=False)
    _check(head(x)["boundary_logits"] is None, "boundary=False must return None")
    _check(head(x)["aux"]["class_prob"].shape[1] == 15, "aux class_prob missing")
    try:
        head(torch.randn(b, 32, h, w))
    except ValueError:
        pass
    else:
        raise AssertionError("wrong channel count must raise")
    try:
        GFBHead(in_ch=c, boundary_ch=2)
        raise AssertionError("C_b != 1 must raise (口径 §空缺3)")
    except ValueError:
        pass
    print("  boundary=False / wrong-channels / C_b!=1 guards OK")


# ---------------------------------------------------------------- 3. targets
def test_targets_semantic_boundary() -> None:
    # 8×8 全实例 5,中间挖 2×2 背景洞
    inst = torch.full((1, 8, 8), 5, dtype=torch.long)
    inst[:, 3:5, 3:5] = 0

    sem = T.instance_to_semantic(inst)
    _check(tuple(sem.shape) == (1, 1, 8, 8), "semantic shape %r" % (tuple(sem.shape),))
    _check(sem.dtype == torch.float32, "semantic dtype %r" % (sem.dtype,))
    _check(_f(sem.sum()) == 60.0, "semantic sum %r" % _f(sem.sum()))
    _check(_f(sem[0, 0, 3, 3]) == 0.0 and _f(sem[0, 0, 0, 0]) == 1.0, "semantic values")

    bd = T.instance_to_boundary(inst)
    _check(tuple(bd.shape) == (1, 1, 8, 8), "boundary shape %r" % (tuple(bd.shape),))
    # 洞的 4 邻域一圈 = rows{2,5}×cols{2..5}(8) + rows{3,4}×cols{2,5}(4) = 12
    _check(_f(bd.sum()) == 12.0, "boundary width=1 sum %r != 12" % _f(bd.sum()))
    # 关系对称:洞两侧像素都算边界
    _check(_f(bd[0, 0, 2, 3]) == 1.0 and _f(bd[0, 0, 3, 2]) == 1.0, "boundary not symmetric")
    bd2 = T.instance_to_boundary(inst, width=2)
    _check(_f(bd2.sum()) == 32.0, "boundary width=2 sum %r != 32" % _f(bd2.sum()))
    # 不含背景轮廓 -> 这里没有实例-实例接触 => 全 0
    _check(_f(T.instance_to_boundary(inst, include_background=False).sum()) == 0.0,
           "include_background=False must drop the outer contour")
    # stride=4 -> 1/4 尺度(边界头用)
    bds = T.instance_to_boundary(inst, stride=4)
    _check(tuple(bds.shape) == (1, 1, 2, 2), "boundary stride=4 shape %r" % (tuple(bds.shape),))

    # stride 下采样在两张图的界面上:16×16 两半 -> 边界在 col 7,8 -> 1/4 后在 block col 1,2
    bds2 = T.instance_to_boundary(_two_halves(), stride=4)
    _check(bds2[0, 0].tolist() == [[0, 1, 1, 0]] * 4,
           "boundary stride=4 content %r" % (bds2[0, 0].tolist(),))

    # 8 邻域把"角上相接"也标出来:4×4 全 5,只有 (1,1) 是 7
    corner = torch.full((1, 4, 4), 5, dtype=torch.long)
    corner[0, 1, 1] = 7
    b4 = T.instance_to_boundary(corner)
    b8 = T.instance_to_boundary(corner, connectivity=8)
    _check(_f(b4.sum()) == 5.0, "4-conn corner sum %r != 5" % _f(b4.sum()))
    _check(_f(b8.sum()) == 9.0, "8-conn corner sum %r != 9" % _f(b8.sum()))
    _check(_f(b8[0, 0, 0, 0]) == 1.0 and _f(b4[0, 0, 0, 0]) == 0.0,
           "8-conn must mark the diagonal corner pixel")
    print("  semantic/boundary OK (hole ring=12, width=2 -> 32, stride=4 -> 1/4, "
          "4-conn 5 vs 8-conn 9 at a corner contact)")


def test_targets_window_class() -> None:
    inst = _two_halves()
    cell, mixed = T.instance_to_cell_labels(inst)
    _check(tuple(cell.shape) == (1, 4, 4), "cell shape %r" % (tuple(cell.shape),))
    _check(not bool(mixed.any()), "no cell should be mixed")
    _check(cell[0].tolist() == [[5, 5, 7, 7]] * 4, "cell majority %r" % (cell[0].tolist(),))

    cls, valid = T.instance_to_window_class(inst)
    _check(tuple(cls.shape) == (1, 3, 3), "window class shape %r" % (tuple(cls.shape),))
    _check(tuple(valid.shape) == (1, 3, 3), "window valid shape %r" % (tuple(valid.shape),))
    _check(cls.dtype == torch.long, "cls dtype %r" % (cls.dtype,))
    _check(valid.dtype == torch.bool, "valid dtype %r" % (valid.dtype,))
    _check(bool(valid.all()), "all windows of the toy should be valid")
    _check(cls[0].tolist() == [[0, 6, 0]] * 3, "window classes %r" % (cls[0].tolist(),))

    # 类别下标必须来自 gfb_module.PARTITIONS 的顺序:用 label tuple 暴力反查
    parts = list(gfb_module.PARTITIONS)
    for r in range(3):
        for c in range(3):
            vals = [cell[0, r, c].item(), cell[0, r, c + 1].item(),
                    cell[0, r + 1, c].item(), cell[0, r + 1, c + 1].item()]
            seen: dict = {}
            canon = tuple(seen.setdefault(v, len(seen)) for v in vals)
            _check(parts.index(canon) == cls[0, r, c].item(),
                   "class index mismatch at (%d,%d): %r -> %d vs %d"
                   % (r, c, canon, parts.index(canon), cls[0, r, c].item()))
    print("  window classes [[0,6,0]]*3, indices verified against PARTITIONS")

    # min_instances=2 只留信息性窗口
    cls2, valid2 = T.instance_to_window_class(inst, min_instances=2)
    _check(cls2[0, 0, 0].item() == -100 and not bool(valid2[0, 0, 0]),
           "min_instances=2 must drop all-same windows")
    _check(cls2[0, 0, 1].item() == 6 and bool(valid2[0, 0, 1]), "straddling window kept")

    # 背景格 -> 不可用
    blank = inst.clone()
    blank[:, :4, :4] = 0
    cls3, valid3 = T.instance_to_window_class(blank)
    _check(cls3[0, 0, 0].item() == -100 and not bool(valid3[0, 0, 0]),
           "background cell must invalidate the window")
    _check(bool(valid3[0, 2, 2]) and cls3[0, 2, 2].item() == 0, "far window still valid")

    # 混合格 -> 不可用
    mixed_inst = inst.clone()
    mixed_inst[:, :4, 0:2] = 11
    mixed_inst[:, :4, 2:4] = 13
    cellm, mixedm = T.instance_to_cell_labels(mixed_inst)
    _check(bool(mixedm[0, 0, 0]), "cell (0,0) should be mixed")
    _check(not bool(mixedm[0, 3, 3]), "cell (3,3) should not be mixed")
    clsm, validm = T.instance_to_window_class(mixed_inst)
    _check(not bool(validm[0, 0, 0]), "mixed cell must invalidate the window")
    _check(bool(validm[0, 0, 1]), "window (0,1) unaffected")

    # 无效窗口的"标签"无所谓:把同一个混合格换成别的两个实例 ID,类别表必须逐位相同
    variant = inst.clone()
    variant[:, :4, 0:2] = 21
    variant[:, :4, 2:4] = 23
    clsv, validv = T.instance_to_window_class(variant)
    _check(torch.equal(clsv, clsm),
           "labels inside invalid windows must not change any class")
    _check(torch.equal(validv, validm), "valid mask must not change")
    print("  background/mixed -> -100; relabelling an invalid window changes nothing")

    # 实例 ID 任意重编号(含把 ID 放到很大)必须逐位不变
    relabel = inst * 997 + 3
    _check(torch.equal(T.instance_to_window_class(relabel)[0], cls),
           "window classes must be invariant to instance-ID relabelling")
    _check(torch.equal(T.instance_to_boundary(relabel), T.instance_to_boundary(inst)),
           "boundary must be invariant to instance-ID relabelling")
    print("  relabel invariance (x997+3) OK")


# ---------------------------------------------------------------- 4. losses
def test_losses_semantic_boundary() -> None:
    torch.manual_seed(0)
    logits = torch.randn(2, 1, 16, 16, requires_grad=True)
    target = (torch.rand(2, 1, 16, 16) > 0.5).to(torch.float32)
    s = L.semantic_loss(logits, target)
    _check(s.dim() == 0 and bool(torch.isfinite(s)), "semantic_loss not a finite scalar")
    s.backward()
    _check(logits.grad is not None and bool(torch.isfinite(logits.grad).all()),
           "semantic_loss grad")
    total, parts = L.semantic_loss(logits.detach(), target, return_parts=True)
    _check(set(parts) == {"bce", "dice"}, "semantic_loss parts %r" % (sorted(parts),))
    _check(torch.allclose(total, parts["bce"] + parts["dice"], atol=1e-6),
           "semantic_loss total != bce + dice")

    # 3D 形式 + pos_weight + reduction
    l3 = torch.randn(2, 16, 16)
    t3 = (torch.rand(2, 16, 16) > 0.7).to(torch.float32)
    b0 = L.boundary_loss(l3, t3)
    b1 = L.boundary_loss(l3, t3, pos_weight=4.0)
    _check(_f(b0) > 0 and _f(b1) > 0 and not torch.allclose(b0, b1),
           "pos_weight must change boundary_loss")
    _check(_f(L.boundary_loss(l3, t3, pos_weight=torch.tensor(2.0))) > 0,
           "tensor pos_weight")
    _check(L.boundary_loss(l3, t3, reduction="none").shape == (2, 16, 16),
           "reduction='none' shape")
    print("  semantic (BCE+Dice) / boundary (BCE + pos_weight) OK")


def test_losses_partition_ignore() -> None:
    torch.manual_seed(0)
    b, h, w = 2, 4, 4
    cp = torch.softmax(torch.randn(b, N_CLASSES, h, w), 1).requires_grad_(True)
    gt = torch.randint(0, N_CLASSES, (b, h, w))
    gt[0, 0, 0] = -100
    gt[1, 2, 3] = -100

    loss = L.partition_loss(cp, gt)
    valid = gt != -100
    # 手算:只在有效位置上取 -log p
    logp = torch.log(cp.clamp_min(1e-8))
    sel = logp.permute(0, 2, 3, 1)[valid]                     # (N,15)
    manual = -sel.gather(1, gt[valid].unsqueeze(1)).mean()
    _check(torch.allclose(loss, manual, atol=1e-6),
           "partition_loss != manual CE over valid windows")

    # 断言 3a:无效窗口处的**预测**随便改,loss 不变(该窗口被忽略)
    cp2 = cp.detach().clone()
    other = torch.softmax(torch.randn(b, N_CLASSES, h, w), 1)
    inv = (~valid).nonzero(as_tuple=False)
    _check(inv.shape[0] == 2, "expected exactly 2 ignored windows")
    for bi, hi, wi in inv.tolist():
        cp2[bi, :, hi, wi] = other[bi, :, hi, wi]
    _check(torch.allclose(L.partition_loss(cp2, gt), loss, atol=1e-6),
           "predictions at ignored windows changed the loss")

    # 有效标签改了 -> loss 必须变
    gt3 = gt.clone()
    gt3[0, 1, 1] = (int(gt3[0, 1, 1]) + 1) % N_CLASSES
    _check(not torch.allclose(L.partition_loss(cp, gt3), loss),
           "changing a VALID label must change the loss")

    # 断言 3b:整张图都没有有效窗口 -> 恰好 0,且与计算图相连
    z = L.partition_loss(cp, torch.full_like(gt, -100))
    _check(_f(z) == 0.0, "all-ignored sample must give exactly 0")
    _check(z.grad_fn is not None, "zero loss must stay attached to the graph")
    z.backward()
    _check(cp.grad is not None and bool(torch.isfinite(cp.grad).all()),
           "backward through the all-ignored zero loss")

    # 形状/类型守卫
    for bad in (gt.to(torch.float32), gt[:, :3, :]):
        try:
            L.partition_loss(cp, bad)
            raise AssertionError("bad gt must raise: %r" % (tuple(bad.shape),))
        except (TypeError, ValueError):
            pass
    print("  partition_loss: ignore_index=2 windows ignored, all-ignored -> 0 (grad-safe)")


def test_losses_consistency() -> None:
    b, wr, wc = 2, 5, 6
    g = torch.Generator().manual_seed(0)
    hr = torch.rand(b, wr + 1, wc, generator=g)
    vr = torch.rand(b, wr, wc + 1, generator=g)
    pp = torch.zeros(b, 6, wr, wc)
    # 让重叠窗口对共享格子对给出**完全相同**的同组概率
    pp[:, L.K_HORIZ_TOP] = hr[:, :-1, :]
    pp[:, L.K_HORIZ_BOT] = hr[:, 1:, :]
    pp[:, L.K_VERT_LEFT] = vr[:, :, :-1]
    pp[:, L.K_VERT_RIGHT] = vr[:, :, 1:]
    pp[:, L.K_DIAG_A] = torch.rand(b, wr, wc, generator=g)
    pp[:, L.K_DIAG_B] = torch.rand(b, wr, wc, generator=g)

    # 断言 4:两个窗口完全一致 -> 0
    c0 = L.consistency_loss(None, pp)
    _check(_f(c0.abs()) < 1e-7, "consistent windows must give 0, got %r" % _f(c0))

    # 对角对冗余=1 => 改对角 pair 的概率对损失没有任何影响
    pp_d = pp.clone()
    pp_d[:, L.K_DIAG_A] = 1.0 - pp_d[:, L.K_DIAG_A]
    pp_d[:, L.K_DIAG_B] = 1.0 - pp_d[:, L.K_DIAG_B]
    _check(torch.allclose(L.consistency_loss(None, pp_d), c0),
           "diagonal pairs must not be constrained (redundancy = 1)")

    # 改一个水平共享对 -> 精确等于 (delta^2/2)/N(只动 batch 0 的那一个窗口)
    pp_h = pp.clone()
    pp_h[0, L.K_HORIZ_TOP, 2, 1] += 0.3
    c_h = L.consistency_loss(None, pp_h)
    n_terms = b * ((wr - 1) * wc + wr * (wc - 1))
    expect = (0.3 ** 2 / 2.0) / n_terms
    _check(torch.allclose(c_h, torch.tensor(expect), atol=1e-7),
           "single-window perturbation %r != %r" % (_f(c_h), expect))
    _check(_f(c_h) > 0, "perturbed consistency must be > 0")

    # 随机图 -> > 0 且可反传
    rnd = torch.rand(b, 6, wr, wc, requires_grad=True)
    cr = L.consistency_loss(None, rnd)
    _check(_f(cr) > 0, "random pair_prob should violate consistency")
    cr.backward()
    _check(rnd.grad is not None and bool(torch.isfinite(rnd.grad).all()),
           "consistency grad")

    # 全部 mask 掉 -> 0
    vm0 = torch.zeros(b, wr, wc, dtype=torch.bool)
    _check(_f(L.consistency_loss(None, pp, valid_win=vm0)) == 0.0,
           "fully masked consistency must be 0")
    vm1 = torch.ones(b, wr, wc, dtype=torch.bool)
    _check(torch.allclose(L.consistency_loss(None, pp, valid_win=vm1), c0),
           "all-valid mask must reproduce the unmasked value")

    # 只对一个 pass 生效是默认;include_pass1 时取两遍平均
    c_both = L.consistency_loss(pp, pp_h, include_pass1=True)
    expect_both = (c0 + c_h) / 2.0
    _check(torch.allclose(c_both, expect_both, atol=1e-7),
           "include_pass1 average %r != %r" % (_f(c_both), _f(expect_both)))
    print("   consistency: 0 when windows agree, invariant to diagonal pairs, exact 1/N law")


# ---------------------------------------------------------------- 5. chains
def test_consistency_geometry() -> None:
    """用"窗口 -> 格子坐标"的直接枚举,独立验证 consistency_loss 的配对与冗余度。

    这是本文件里最该被怀疑的一段下标运算:它假定
      * 窗口 (r,c) 的 4 个格子是 (r,c),(r,c+1),(r+1,c),(r+1,c+1);
      * 水平相邻对由窗口 (r,c) 的 TOP 与窗口 (r-1,c) 的 BOT 同时给出;
      * 垂直相邻对由窗口 (r,c) 的 LEFT 与窗口 (r,c-1) 的 RIGHT 同时给出。
    这里不依赖这三条假定,而是直接枚举所有 (窗口, pair) -> 格子对,再按格子对
    分组算方差,与 `consistency_loss` 比数值。
    """
    pairs = gfb_module.ALL_PAIRS
    offs = gfb_module.WINDOW_OFFSETS
    b, wr, wc = 2, 4, 5
    cells = (wr + 1, wc + 1)

    buckets = {}
    for r in range(wr):
        for c in range(wc):
            for k, (i, j) in enumerate(pairs):
                p1 = (r + offs[i][0], c + offs[i][1])
                p2 = (r + offs[j][0], c + offs[j][1])
                key = tuple(sorted((p1, p2)))
                buckets.setdefault(key, []).append((r, c, k))

    n_diag = n_axis = n_axis_pair = 0
    for (r1, c1), (r2, c2) in buckets:
        if r1 < 0 or c1 < 0 or r2 >= cells[0] or c2 >= cells[1]:  # pragma: no cover
            raise AssertionError("window geometry escaped the cell grid")
        diag = (r1 != r2) and (c1 != c2)
        occ = len(buckets[((r1, c1), (r2, c2))])
        if diag:
            n_diag += 1
            _check(occ == 1, "diagonal cell pair %r covered by %d windows (must be 1)"
                   % (((r1, c1), (r2, c2)), occ))
        else:
            n_axis += 1
            _check(occ in (1, 2), "axis cell pair covered by %d windows" % occ)
            if occ == 2:
                n_axis_pair += 1
    _check(n_diag > 0 and n_axis > 0, "geometry enumeration produced nothing")

    torch.manual_seed(0)
    pp = torch.rand(b, 6, wr, wc)
    total = torch.zeros(())
    n_terms = 0
    for lst in buckets.values():
        if len(lst) < 2:
            continue
        vals = torch.stack([pp[:, k, r, c] for (r, c, k) in lst], dim=0)  # (m,B)
        mean = vals.mean(dim=0)
        total = total + ((vals - mean) ** 2).sum()
        # 口径:每(格子对, 样本)算一个 term(对窗口求和),再对这些 term 取平均
        # => 分母是 batch 数,不是窗口值的个数
        n_terms += vals.shape[1]
    brute = total / n_terms
    _check(torch.allclose(L.consistency_loss(None, pp), brute, atol=1e-7),
           "consistency_loss %r != brute-force %r"
           % (_f(L.consistency_loss(None, pp)), _f(brute)))
    print("  geometry verified: %d diagonal pairs (redundancy 1), %d axis pairs "
          "(%d with redundancy 2); value matches brute force"
          % (n_diag, n_axis, n_axis_pair))


def test_gfb_head_chain_backward() -> None:
    torch.manual_seed(0)
    b, c, h, w = 2, 64, 64, 64
    head = GFBHead(in_ch=c, hidden=32, mode="partition", feedback=True)
    feat = torch.randn(b, c, h, w, requires_grad=True)
    out = head(feat)
    aux = out["aux"]

    inst = torch.zeros(b, 256, 256, dtype=torch.long)
    for k in range(4):
        inst[:, :, k * 64 : (k + 1) * 64] = k + 1
    gt_cls, valid = T.instance_to_window_class(inst)          # (2,63,63)
    _check(tuple(gt_cls.shape) == (b, h - 1, w - 1),
           "gt window shape %r" % (tuple(gt_cls.shape),))
    b_t = T.instance_to_boundary(inst, stride=4)              # (2,1,64,64)
    _check(tuple(b_t.shape) == (b, 1, h, w), "gt boundary shape %r" % (tuple(b_t.shape),))

    pl = L.partition_loss_from_aux(aux, gt_cls)
    bl = L.boundary_loss(out["boundary_logits"], b_t)
    cl = L.consistency_loss(aux["pair_prob_pass1"], aux["pair_prob"], valid_win=valid)
    total = pl + bl + cl
    _check(bool(torch.isfinite(total)), "total loss not finite")
    total.backward()

    # 断言 5:全链路梯度非 None
    _check(feat.grad is not None and bool(torch.isfinite(feat.grad).all()),
           "feat grad missing")
    for name, p in list(head.gfb.scorer.named_parameters()) + \
            list(head.gfb.fuse.named_parameters()) + \
            list(head.boundary_head.named_parameters()):
        _check(p.grad is not None, "no grad for %s" % name)
        _check(bool(torch.isfinite(p.grad).all()), "non-finite grad for %s" % name)
    print("  GFBHead chain: partition %.4f + boundary %.4f + consistency %.6f, grads OK"
          % (_f(pl), _f(bl), _f(cl)))


# ---------------------------------------------------------------- dummy backbone
class _DummyBlock(torch.nn.Module):
    """只为了测试 freeze 策略:含一个可训的 prompt_learn(Adapter 的替身)。"""

    def __init__(self, ch: int = 8) -> None:
        super().__init__()
        self.proj = torch.nn.Linear(ch, ch)
        self.prompt_learn = torch.nn.Linear(ch, ch)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, h, w = x.shape
        y = x.flatten(2).transpose(1, 2)
        y = self.proj(y) + self.prompt_learn(y)
        return y.transpose(1, 2).reshape(b, c, h, w)


class _DummyEncoder(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.patch_embed = torch.nn.Conv2d(3, 8, kernel_size=4, stride=4)
        self.blocks = torch.nn.ModuleList([_DummyBlock(8)])

    def forward(self, x: torch.Tensor):
        x1 = self.blocks[0](self.patch_embed(x))               # 1/4
        x2 = F.avg_pool2d(x1, 2)                               # 1/8
        x3 = F.avg_pool2d(x2, 2)                               # 1/16
        x4 = F.avg_pool2d(x3, 2)                               # 1/32
        return x1, x2, x3, x4


class _DummyUp(torch.nn.Module):
    def __init__(self, in_ch: int, out_ch: int = 64) -> None:
        super().__init__()
        self.conv = torch.nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1)

    def forward(self, x1: torch.Tensor, x2: torch.Tensor) -> torch.Tensor:
        x1 = F.interpolate(x1, size=x2.shape[-2:], mode="bilinear", align_corners=False)
        return self.conv(torch.cat([x2, x1], dim=1))


class _DummyBackbone(torch.nn.Module):
    """与 SAM2UNet 同接口的最小骨干(shape 与上游一致,但没有 Hiera/sam2)。"""

    def __init__(self) -> None:
        super().__init__()
        self.encoder = _DummyEncoder()
        self.rfb1 = torch.nn.Identity()
        self.rfb2 = torch.nn.Identity()
        self.rfb3 = torch.nn.Identity()
        self.rfb4 = torch.nn.Identity()
        self.up1 = _DummyUp(16)          # x3(8) + up(x4)(8)
        self.up2 = _DummyUp(72)          # x2(8) + up1(64)
        self.up3 = _DummyUp(72)          # x1(8) + up2(64)
        self.side1 = torch.nn.Conv2d(64, 1, kernel_size=1)
        self.side2 = torch.nn.Conv2d(64, 1, kernel_size=1)
        self.head = torch.nn.Conv2d(64, 1, kernel_size=1)


def test_wrapper_and_freeze() -> None:
    torch.manual_seed(0)
    b, h, w = 2, 64, 64
    model = W.SAM2UNetGFB(backbone=_DummyBackbone(), mode="partition", feedback=True,
                          hidden=32, finetune_encoder=True)
    x = torch.randn(b, 3, h, w)
    sem, o1, o2, bl, aux = model(x)
    _check(tuple(sem.shape) == (b, 1, h, w), "sem_logits %r" % (tuple(sem.shape),))
    _check(tuple(o1.shape) == (b, 1, h, w), "out1 %r" % (tuple(o1.shape),))
    _check(tuple(o2.shape) == (b, 1, h, w), "out2 %r" % (tuple(o2.shape),))
    _check(tuple(bl.shape) == (b, 1, h // 4, w // 4), "boundary %r" % (tuple(bl.shape),))
    _check(tuple(aux["class_prob"].shape) == (b, 15, h // 4 - 1, w // 4 - 1),
           "aux class_prob %r" % (tuple(aux["class_prob"].shape),))

    # 整条链路(骨干 + GFB + 三个头)反传
    inst = torch.zeros(b, h, w, dtype=torch.long)
    for k in range(4):
        inst[:, :, k * (w // 4) : (k + 1) * (w // 4)] = k + 1
    inst[:, :, 3 * (w // 4):] = 0                              # 最后一列留背景
    sem_t = T.instance_to_semantic(inst)
    b_t = T.instance_to_boundary(inst, stride=4)
    gt_cls, valid = T.instance_to_window_class(inst)
    loss = (L.semantic_loss(sem, sem_t)
            + L.boundary_loss(bl, b_t, pos_weight=2.0)
            + L.partition_loss_from_aux(aux, gt_cls)
            + L.consistency_loss(aux["pair_prob_pass1"], aux["pair_prob"], valid_win=valid))
    loss.backward()
    _check(model.backbone.encoder.patch_embed.weight.grad is not None,
           "no grad on the encoder patch_embed")
    for name, p in model.gfb_head.named_parameters():
        _check(p.grad is not None, "no grad for gfb_head.%s" % name)
    print("  wrapper forward (sem/out1/out2/boundary/aux) + full backward OK, loss=%.4f"
          % _f(loss))

    # freeze 策略:上游默认只训 adapter(prompt_learn),finetune 时全训
    enc = model.backbone.encoder
    n_prompt = sum(p.numel() for n, p in enc.named_parameters() if "prompt_learn" in n)
    n_all = sum(p.numel() for p in enc.parameters())
    _check(n_prompt > 0 and n_all > n_prompt, "dummy encoder freeze accounting")
    _check(model.freeze_encoder(True) == n_prompt,
           "freeze_encoder(True) must keep exactly the prompt_learn params")
    _check(all(p.requires_grad for n, p in enc.named_parameters() if "prompt_learn" in n),
           "adapter must stay trainable under the upstream default")
    _check(not any(p.requires_grad for n, p in enc.named_parameters()
                   if "prompt_learn" not in n),
           "Hiera trunk must be frozen under the upstream default")
    _check(model.finetune_encoder is False, "finetune_encoder flag not updated")
    _check(model.freeze_encoder(False) == n_all, "freeze_encoder(False) must train all")
    _check(all(p.requires_grad for p in enc.parameters()), "all encoder params trainable")
    _check(model.finetune_encoder is True, "finetune_encoder flag not updated")
    print("  freeze_encoder: default keeps %d adapter params, full fine-tune %d params"
          % (n_prompt, n_all))


def test_build_model() -> None:
    orig = W.build_sam2unet
    W.build_sam2unet = lambda ckpt=None, vendor_dir=None: _DummyBackbone()  # noqa: ARG005
    try:
        m = W.build_model({
            "hiera_ckpt": "/nonexistent/sam2_hiera_large.pt",
            "mode": "edge",
            "feedback": False,
            "boundary": True,
            "finetune_encoder": True,
        })
        _check(m.gfb_head.mode == "edge", "cfg mode not applied")
        _check(m.gfb_head.feedback is False, "cfg feedback not applied")
        _check(m.finetune_encoder is True, "cfg finetune_encoder not applied")
        _check(all(p.requires_grad for p in m.backbone.encoder.parameters()),
               "finetune_encoder=True must unfreeze the encoder")

        m2 = W.build_model({})                                  # 全默认
        _check(m2.gfb_head.mode == "partition" and m2.gfb_head.feedback is True,
               "defaults not applied")
        _check(m2.finetune_encoder is False, "default must be the upstream freeze")
        _check(m2.gfb_head.boundary_head is not None, "boundary default should be True")

        m3 = W.build_model({"boundary": False})
        _check(m3.gfb_head.boundary_head is None, "cfg boundary=False not applied")

        for bad in ({"typo_key": 1}, {"mode": "bogus"}):
            try:
                W.build_model(bad)
                raise AssertionError("bad cfg must raise: %r" % (bad,))
            except ValueError:
                pass
        for bad_type in ([], "x"):
            try:
                W.build_model(bad_type)
                raise AssertionError("non-dict cfg must raise")
            except TypeError:
                pass
    finally:
        W.build_sam2unet = orig
    print("  build_model: cfg keys applied, unknown key / bad mode rejected")


def test_train_py_call_sites() -> None:
    """按 `train.py` 的两处调用原样走一遍,确认形状/类型对得上。

    train.py 里写的是:
        bnd_t  = L.instance_to_boundary_batch(inst);  boundary_loss(bnd, bnd_t.unsqueeze(1))
        gt_cls = L.instance_to_window_class_batch(inst); partition_loss(cp, gt_cls)
    """
    torch.manual_seed(0)
    b, h, w = 2, 64, 64
    inst = torch.zeros(b, h, w, dtype=torch.long)
    for k in range(4):
        inst[:, :, k * (w // 4):(k + 1) * (w // 4)] = k + 1

    bnd_t = L.instance_to_boundary_batch(inst)
    _check(tuple(bnd_t.shape) == (b, h // 4, w // 4),
           "instance_to_boundary_batch shape %r" % (tuple(bnd_t.shape),))
    _check(torch.equal(bnd_t, T.instance_to_boundary(inst, stride=4).squeeze(1)),
           "batch alias must equal instance_to_boundary(..., stride=4).squeeze(1)")
    bnd = torch.randn(b, 1, h // 4, w // 4, requires_grad=True)
    lb = L.boundary_loss(bnd, bnd_t.unsqueeze(1))
    _check(bool(torch.isfinite(lb)) and _f(lb) > 0, "boundary_loss via train.py shapes")

    gt_cls = L.instance_to_window_class_batch(inst)
    _check(tuple(gt_cls.shape) == (b, h // 4 - 1, w // 4 - 1),
           "instance_to_window_class_batch shape %r" % (tuple(gt_cls.shape),))
    _check(gt_cls.dtype == torch.long, "gt_cls dtype %r" % (gt_cls.dtype,))
    cp = torch.softmax(torch.randn(b, 15, h // 4 - 1, w // 4 - 1), 1)
    lp = L.partition_loss(cp, gt_cls)
    _check(bool(torch.isfinite(lp)) and _f(lp) > 0, "partition_loss via train.py shapes")
    _check(L.instance_to_boundary_batch is T.instance_to_boundary_batch,
           "losses must forward to targets, not duplicate it")
    print("  train.py call sites: boundary (B,H/4,W/4) + window class (B,H/4-1,W/4-1) OK")


# ---------------------------------------------------------------- harness
def main() -> int:
    print("=" * 78)
    print("GFB wiring + losses -- CPU self-test (torch %s)" % torch.__version__)
    print("=" * 78)
    tests = [
        ("upstream GFB regression", test_upstream_gfb_regression),
        ("GFBHead shapes/switches", test_gfb_head),
        ("targets: semantic/boundary", test_targets_semantic_boundary),
        ("targets: window classes", test_targets_window_class),
        ("losses: semantic/boundary", test_losses_semantic_boundary),
        ("losses: partition ignore", test_losses_partition_ignore),
        ("losses: consistency", test_losses_consistency),
        ("consistency geometry (brute force)", test_consistency_geometry),
        ("GFBHead backward chain", test_gfb_head_chain_backward),
        ("wrapper + freeze", test_wrapper_and_freeze),
        ("build_model cfg", test_build_model),
        ("train.py call sites", test_train_py_call_sites),
    ]
    for name, fn in tests:
        print("\n[%s]" % name)
        try:
            fn()
            print("  -> PASS")
        except Exception:  # noqa: BLE001 - report and continue
            traceback.print_exc()
            print("  -> FAIL")
            _FAILED.append(name)

    print("\n" + "=" * 78)
    if _FAILED:
        print("FAILED (%d/%d): %s" % (len(_FAILED), len(tests), ", ".join(_FAILED)))
        return 1
    print("ALL %d TESTS PASSED" % len(tests))
    return 0


if __name__ == "__main__":
    sys.exit(main())
