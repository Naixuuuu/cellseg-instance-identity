"""Round-02 A2FT/Haar contract tests; no dataset, downloads, or saved project files.

    python -B train/test_haar_round02.py --device cpu
    python -B train/test_haar_round02.py --ops-only
    # Already provisioned CUDA/BF16 host; use ONLY local vendor code and weights:
    python -B train/test_haar_round02.py --device cuda --vendor --hiera /path/to/local.pt

Default: two real AdamW/EMA steps on synthetic 4 x 3 x 352 x 352 inputs. Only
build_sam2unet is replaced in fake-backbone mode. Checkpoints are trusted test
fixtures in a temporary directory, never taken from user-supplied pickle files.
This is an interface test, not PQ evidence or a fake-to-Hiera VRAM extrapolation.
"""
from __future__ import annotations

import argparse
import gc
import inspect
import math
import os
import sys
import tempfile
import time
from contextlib import nullcontext
from pathlib import Path
from unittest.mock import patch

import torch
import torch.nn as nn
import torch.nn.functional as F


def require(condition, message):
    if not condition:
        raise AssertionError(message)


def wavelet_checks():
    from haar import dwt2, idwt2

    # Independent signed basis. Columns are TL, TR, BL, BR; rows LL, LH, HL, HH.
    dtype = torch.float64
    basis = torch.tensor([[1, 1, 1, 1], [1, -1, 1, -1], [1, 1, -1, -1],
                          [1, -1, -1, 1]], dtype=dtype) / 2

    # Recover the analysis matrix from the implementation, not the oracle:
    # each batch element is one phase impulse, with the output bands as rows.
    eye4 = torch.eye(4, dtype=dtype)
    impulse_ll, impulse_d = dwt2(eye4.reshape(4, 1, 2, 2))
    analysis = torch.cat((impulse_ll, impulse_d), dim=1).reshape(4, 4).T
    gram_error = (analysis.T @ analysis - eye4).abs().max().item()
    require(gram_error <= 1e-10, f'DWT impulse Gram max_abs_error={gram_error} exceeds 1e-10')
    print(f'PASS float64 measured 2x2 impulse Gram max_abs_error={gram_error} abs_threshold=1e-10')

    def oracle(x):
        b, c, h, w = x.shape
        px = F.pixel_unshuffle(x, 2).reshape(b, c, 4, h // 2, w // 2)
        bands = torch.einsum('jp,bcpys->bjcys', basis, px)
        return bands[:, 0], bands[:, 1:].flatten(1, 2)  # band-major, then RGB

    rgb = torch.tensor([1., -2., 4.], dtype=dtype).view(1, 3, 1, 1)
    constant = rgb.expand(1, 3, 8, 12).contiguous()
    check_pattern = 1 - 2 * ((torch.arange(8)[:, None] + torch.arange(12)) % 2)
    checker = constant * check_pattern
    # Exercise every parity at BOTH levels, away from the origin. Nonuniform
    # RGB catches a channel-major instead of band-major details layout.
    impulses = torch.zeros(16, 3, 8, 12, dtype=dtype)
    for pos in range(16):
        y, x = divmod(pos, 4)
        impulses[pos, :, 4 + y, 4 + x] = rgb.flatten()
    for name, x in [('constant', constant), ('checker', checker), ('impulses', impulses)]:
        cur, pairs = x, []
        for lev in (1, 2):
            expected = oracle(cur)
            ll, details = dwt2(cur)
            for band, actual, ref in zip(('ll', 'details'), (ll, details), expected):
                require(actual.dtype == dtype and torch.equal(actual, ref),
                        f'{name} level {lev}: {band} phase/order/value/dtype')
            pairs.append(details)
            cur = ll
        for d in reversed(pairs):
            cur = idwt2(cur, d)
        require(torch.equal(cur, x), f'{name}: exact two-level synthesis failed')

    rng = torch.Generator().manual_seed(73)
    def coeff(x):
        l1, d1 = dwt2(x)
        l2, d2 = dwt2(l1)
        rec = idwt2(idwt2(l2, d2), d1)
        torch.testing.assert_close(rec, x, rtol=1e-13, atol=1e-13)
        return torch.cat([z.flatten() for z in (l2, d2, d1)]), (rec - x).abs().max().item()

    x, y = (torch.randn(2, 3, 20, 28, generator=rng, dtype=dtype) for _ in range(2))
    cx, ex = coeff(x)
    cy, ey = coeff(y)
    for a, b, ca, cb in ((x, x, cx, cx), (x, y, cx, cy)):
        torch.testing.assert_close(ca @ cb, a.flatten() @ b.flatten(), rtol=1e-13, atol=1e-13)
    print(f'PASS float64 2-level DWT/IWT: constant, chessboard, 16 impulse phases, '
          f'Parseval and inner product; max reconstruction error={max(ex, ey):.3g}')


def msc_check():
    from haar import _local_top2

    # Distinct local K/V for each cell, including exact all-equal and cut-off
    # ties. Reference enumerates neighbours in raster order without unfolding.
    q = torch.ones(1, 2, 2, 3)
    k = torch.zeros(1, 2, 4, 6)
    v = torch.arange(48, dtype=q.dtype).reshape_as(k)
    expected = torch.empty_like(q)
    patterns = ((3., 3., 3., 3.), (-1., 0., 2., 5.), (4., 2., 2., 2.))
    for r in range(2):
        for c in range(3):
            scores = patterns[(r + c) % 3]
            vals = []
            for i, s in enumerate(scores):
                yy, xx = 2 * r + i // 2, 2 * c + i % 2
                k[0, 0, yy, xx] = s
                vals.append(v[0, :, yy, xx])
            i, j = sorted(range(4), key=lambda p: -scores[p])[:2]
            w = torch.softmax(torch.tensor([scores[i], scores[j]]) / math.sqrt(2), 0)
            expected[0, :, r, c] = w[0] * vals[i] + w[1] * vals[j]
    torch.testing.assert_close(_local_top2(q, k, v), expected, rtol=1e-6, atol=1e-5)
    print('PASS MSC: rectangular aligned 2x2 windows, scaled top-2, stable raster ties')


WIDTHS = (144, 288, 576, 1152)


class ShapeBackbone(nn.Module):
    """Native Hiera-L tap dimensions; *not* Hiera layers or a memory proxy."""
    def __init__(self):
        super().__init__()
        from test_model import _DummyEncoder, _DummyUp

        class Encoder(_DummyEncoder):
            def __init__(self):
                super().__init__()
                self.taps = nn.ModuleList(nn.Conv2d(8, w, 1) for w in WIDTHS)

            def forward(self, x):
                return tuple(proj(t) for proj, t in zip(self.taps, super().forward(x)))

        self.encoder = Encoder()
        for i, width in enumerate(WIDTHS, 1):
            setattr(self, f'rfb{i}', nn.Conv2d(width, 64, 1))
        self.up1, self.up2, self.up3 = (_DummyUp(128, 64) for _ in range(3))
        self.side1, self.side2, self.head = (nn.Conv2d(64, 1, 1) for _ in range(3))


class LegacyA2(nn.Module):
    """Pre-Haar namespace/wiring oracle, not a baseline made by the new factory."""
    def __init__(self, backbone):
        super().__init__()
        from gfb_side import GFBHead
        self.backbone = backbone
        self.gfb_head = GFBHead(in_ch=64, mode='partition', feedback=False, boundary=True)

    def forward(self, x):
        b = self.backbone
        x1, x2, x3, x4 = [getattr(b, f'rfb{i}')(t) for i, t in enumerate(b.encoder(x), 1)]
        u1 = b.up1(x4, x3)
        u2 = b.up2(u1, x2)
        f = b.up3(u2, x1)
        side = self.gfb_head(f)
        def up(t, k):
            return F.interpolate(t, scale_factor=k, mode='bilinear', align_corners=False)
        return up(b.head(f), 4), up(b.side1(u1), 16), up(b.side2(u2), 8), side['boundary_logits'], side['aux']


def outputs(model, image):
    """Single-image inference. Include *all* leaves and validate A2's schema."""
    with torch.no_grad():
        out = model.eval()(image)
    require(isinstance(out, tuple) and len(out) == 5, 'expected a 5-item A2 output tuple')
    sem, o1, o2, bnd, aux = out
    require(isinstance(aux, dict) and set(aux) == {'class_prob', 'pair_prob'},
            f'not A2 single-pass partition outputs: {list(aux)}')
    leaves = dict(sem=sem, out1=o1, out2=o2, bnd=bnd, **aux)
    b, _, h, w = image.shape
    targets = [(b, 1, h, w)] * 3 + [(b, 1, h // 4, w // 4),
               (b, 15, h // 4 - 1, w // 4 - 1), (b, 6, h // 4 - 1, w // 4 - 1)]
    for key, shape in zip(('sem', 'out1', 'out2', 'bnd', 'class_prob', 'pair_prob'), targets):
        require(tuple(leaves[key].shape) == shape, f'{key}: {leaves[key].shape} != {shape}')
        require(bool(torch.isfinite(leaves[key]).all()), f'{key}: nonfinite output')
    return {k: t.detach().cpu() for k, t in leaves.items()}


def compare(ref, got, name):
    require(ref.keys() == got.keys(), f'{name}: output keys differ')
    for k in ref:
        a, b = ref[k], got[k]
        diff = (a.float() - b.float()).abs().max().item()
        equal = a.dtype == b.dtype and torch.equal(a, b)
        print(f'{name} {k} {tuple(b.shape)} torch.equal={equal} max_abs_diff={diff}')
        require(equal, f'{name}: {k} mismatch (max_abs_diff={diff})')


def legacy_load_kwarg_adapter():
    # Test only, for the trusted fixtures we create ourselves. Never swallow a
    # loader error or downgrade weights_only=True; current PyTorch is untouched.
    if 'weights_only' in inspect.signature(torch.load).parameters:
        return nullcontext()
    orig = torch.load
    def compat(*args, **kw):
        if 'weights_only' in kw and kw['weights_only'] is False:
            del kw['weights_only']
        return orig(*args, **kw)
    print('COMPAT older torch.load: test adapter drops only weights_only=False for trusted fixtures')
    return patch.object(torch, 'load', compat)


def cpu_fp32_context(device):
    # PyTorch 1.12 queries the *current GPU* when constructing a CUDA BF16
    # autocast context even if enabled=False. CPU must stay FP32 with CUDA
    # hidden. Do not alter any enabled context, or any newer/CUDA execution.
    if device.type != 'cpu' or not torch.__version__.startswith('1.12.'):
        return nullcontext()
    orig = torch.autocast
    def compat(device_type, *args, **kwargs):
        if device_type == 'cuda' and not args and kwargs == {'dtype': torch.bfloat16, 'enabled': False}:
            return nullcontext()
        return orig(device_type, *args, **kwargs)
    print('COMPAT torch 1.12 CPU only: explicitly disabled CUDA BF16 autocast is a no-op; FP32 training')
    return patch.object(torch, 'autocast', compat)


def cpu_peak_mib():
    """OS process lifetime high-water RSS/working set (includes previous tests)."""
    if sys.platform == 'win32':
        import ctypes as ct
        from ctypes import wintypes as wt
        class Counters(ct.Structure):
            _fields_ = [('cb', wt.DWORD), ('faults', wt.DWORD)] + [
                (k, ct.c_size_t) for k in ('peak_ws', 'ws', 'peak_paged', 'paged',
                                           'peak_nonpaged', 'nonpaged', 'page', 'peak_page')]
        ctr = Counters()
        ctr.cb = ct.sizeof(ctr)
        get_mem = ct.WinDLL('psapi', use_last_error=True).GetProcessMemoryInfo
        get_mem.argtypes = (wt.HANDLE, ct.POINTER(Counters), wt.DWORD)
        get_mem.restype = wt.BOOL
        if not get_mem(wt.HANDLE(-1), ct.byref(ctr), ctr.cb):
            raise ct.WinError(ct.get_last_error())
        return ctr.peak_ws / (1024 ** 2)
    import resource
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return peak / (1024 ** 2 if sys.platform == 'darwin' else 1024)


def synthetic(bs, size, seed):
    rng = torch.Generator().manual_seed(seed)
    image = torch.randn(bs, 3, size, size, generator=rng)
    # Whole 4x4 cells with heterogeneous, adjacent instances and genuine background.
    block = torch.div(torch.arange(size), 16, rounding_mode='floor')
    row, col = block[:, None], block[None, :]
    labels = 1 + row * size + col
    inst = torch.stack([labels * ((row + 2 * col + i) % 5 != 0) for i in range(bs)])
    return dict(image=image, inst=inst.int())


def train_two_steps(model, cfg, device, args):
    import train
    params = dict(model.haar.named_parameters())
    gates = {k: p for k, p in params.items() if p.numel() == 1}
    internal = {k: p for k, p in params.items() if k not in gates}
    require(len(gates) == 5 and internal, f'unexpected gate inventory: {list(gates)}')
    require(all(p.requires_grad for p in params.values()), 'frozen Haar parameters')
    require(all(p.item() == 0 for p in gates.values()), 'gates must start at exactly zero')
    require(all(torch.count_nonzero(p).item() for p in internal.values()), 'zero-initialised projection')

    opt = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=5e-5, weight_decay=5e-4)
    # Same scaler policy as train.py; use the older spelling only on old PyTorch.
    if hasattr(torch, 'amp') and hasattr(torch.amp, 'GradScaler'):
        scaler = torch.amp.GradScaler('cuda', enabled=(device.type == 'cuda'))
    else:
        scaler = torch.cuda.amp.GradScaler(enabled=(device.type == 'cuda'))
    ema = {k: p.detach().clone().float() for k, p in model.named_parameters() if p.requires_grad}
    for step in (1, 2):
        batch = synthetic(args.bs, args.size, args.seed + step)
        if device.type == 'cuda':
            torch.cuda.synchronize(device)
            torch.cuda.reset_peak_memory_stats(device)
        start = time.perf_counter()
        loss, parts = train.epoch_pass(model, [batch], device, opt, scaler, cfg, True,
                                       ema=ema, ema_decay=0.999)
        if device.type == 'cuda':
            torch.cuda.synchronize(device)
        sec = time.perf_counter() - start
        if device.type == 'cuda':
            mem = ('CUDA peak allocated=%.2f MiB reserved=%.2f MiB' %
                   (torch.cuda.max_memory_allocated(device) / 2**20, torch.cuda.max_memory_reserved(device) / 2**20))
        else:
            mem = 'CPU process lifetime peak RSS/working set=%.2f MiB; CUDA VRAM=N/A' % cpu_peak_mib()
        print(f'epoch_pass step={step} bs={args.bs} size={args.size} sec={sec:.3f} {mem}; '
              f'loss={loss:.7g} parts={parts}', flush=True)
        require(set(parts) == {'sem', 'bnd', 'part'} and all(math.isfinite(v) and v > 0
                for v in [loss, *parts.values()]), 'missing/nonfinite/empty A2 losses')
        gmax = {}
        for k, p in params.items():
            require(p.grad is not None, f'step {step}: disconnected haar.{k}')
            gmax[k] = p.grad.detach().abs().max().item()  # after real unscale/clip, before next zero_grad
            require(math.isfinite(gmax[k]), f'step {step}: nonfinite grad haar.{k}')
        for k, p in gates.items():
            grad, val, avg = p.grad.item(), p.item(), ema['haar.' + k].item()
            print(f'  {k}: grad={grad:+.7e} updated={val:+.7e} EMA={avg:+.7e}')
            require(all(math.isfinite(x) and x != 0 for x in (grad, val, avg)), f'inactive {k}')
        print('  internal grad absmax: ' + ' '.join(f'{k}={gmax[k]:.3e}' for k in internal))
        for k in internal:
            require((gmax[k] == 0) == (step == 1), f'step {step}: wrong internal grad haar.{k}={gmax[k]}')
    # Match the production save representation: EMA trainables + current buffers.
    with torch.no_grad():
        for k, p in model.named_parameters():
            if k in ema:
                p.copy_(ema[k])


def integrated(args, device, tmp):
    import infer
    import train
    import wrap_model as W
    from haar import HaarBypass

    torch.manual_seed(args.seed)
    cfg = dict(train.CFG['A2'])
    shared = dict(hiera_ckpt=args.hiera, mode=cfg['mode'], feedback=cfg['feedback'],
                  boundary=cfg['boundary'], finetune_encoder=True)
    old_args = dict(cfg='A2', hiera=args.hiera, finetune_encoder=True, size=args.size)
    probe = synthetic(1, args.size, args.seed)['image'].to(device)
    old = LegacyA2(W.build_sam2unet(args.hiera)).to(device)
    ref = outputs(old, probe)
    legacy = {k: v.cpu() for k, v in old.state_dict().items()}
    del old
    legacy_path = tmp / 'old_a2_no_arch.pth'
    torch.save(dict(model=legacy, cfg=cfg, args=old_args, epoch=1), legacy_path)

    for tag, opts in [('default', {}), ('explicit-baseline', {'arch': 'baseline'})]:
        m = W.build_model(dict(shared, **opts))
        require(m.state_dict().keys() == legacy.keys(), f'{tag}: legacy key set changed')
        m.load_state_dict(legacy, strict=True)
        base_total = sum(p.numel() for p in m.parameters())
        base_train = sum(p.numel() for p in m.parameters() if p.requires_grad)
        baseline_leaves = outputs(m.to(device), probe)  # last iteration = explicit baseline
        compare(ref, baseline_leaves, tag)
        del m
    with legacy_load_kwarg_adapter():
        old_reloaded, _, _ = infer.build_from_ckpt(str(legacy_path), device)
    compare(ref, outputs(old_reloaded, probe), 'infer:no-arch-legacy')
    del old_reloaded

    m = W.build_model(dict(shared, arch='haar'))
    require(isinstance(m.haar, HaarBypass), 'arch=haar did not build HaarBypass')
    combined = m.state_dict()
    new_keys = combined.keys() - legacy.keys()
    require(legacy.keys() <= combined.keys() and new_keys and all(k.startswith('haar.') for k in new_keys),
            'non-Haar changes to common state_dict keys')
    combined.update(legacy)  # paired initial weights (incl. buffers), not approximate seeding
    m.load_state_dict(combined, strict=True)
    del combined, legacy
    haar_total = sum(p.numel() for p in m.parameters())
    haar_train = sum(p.numel() for p in m.parameters() if p.requires_grad)
    branch = sum(p.numel() for p in m.haar.parameters() if p.requires_grad)
    print(f'parameters total: baseline={base_total} haar={haar_total} delta={haar_total-base_total}; '
          f'trainable: baseline={base_train} haar={haar_train} delta={haar_train-base_train}; branch={branch}')
    require(haar_total - base_total == haar_train - base_train == branch == 8791,
            'must add exactly 8,791 trainable parameters')
    m.to(device)
    haar_leaves = outputs(m, probe)
    compare(ref, haar_leaves, 'first-forward:zero-haar')
    compare(baseline_leaves, haar_leaves, 'first-forward:haar-vs-baseline')
    del ref, baseline_leaves, haar_leaves
    gc.collect()
    if device.type == 'cuda':
        torch.cuda.empty_cache()  # do not count cached compatibility-probe models as training VRAM
    with cpu_fp32_context(device):
        train_two_steps(m, dict(cfg, arch='haar'), device, args)

    # Gates have really moved via AdamW + EMA, not manually assigned sentinels.
    taps = {}
    def stash(key, tensor):
        taps[key] = tensor.detach()
    hooks = [m.backbone.up3.register_forward_hook(lambda mod, ins, out: stash('F', out)),
             m.gfb_head.register_forward_pre_hook(lambda mod, ins: stash('GFB', ins[0])),
             m.backbone.head.register_forward_pre_hook(lambda mod, ins: stash('head', ins[0]))]
    try:
        active = outputs(m, probe)
    finally:
        for hook in hooks:
            hook.remove()
    require(torch.equal(taps['GFB'], taps['head']), 'semantic and GFB heads did not see the same feature')
    delta = (taps['GFB'] - taps['F']).float()
    ratio = float(delta.norm() / taps['F'].float().norm().clamp_min(1e-12))
    require(math.isfinite(ratio) and ratio > 0, 'active gamma4 did not change the shared feature')
    print(f'active EMA shared F-prime: ||F-prime-F||/||F||={ratio:.7e}, '
          f'range=[{taps["GFB"].min().item():.6g},{taps["GFB"].max().item():.6g}]')
    del delta, taps
    gp = {k: p for k, p in m.haar.named_parameters() if p.numel() == 1}
    values = {k: p.detach().clone() for k, p in gp.items()}
    with torch.no_grad():
        for p in gp.values():
            p.zero_()
        disabled = outputs(m, probe)
        for k, p in gp.items():
            p.copy_(values[k])
    effect = (active['sem'] - disabled['sem']).abs().max().item()
    require(effect > 0, 'active EMA gates had no observable semantic effect on probe')
    print(f'active EMA vs same model gates disabled: sem max_abs_diff={effect:.9g}')
    active_path = tmp / 'active_haar_ema.pth'
    torch.save(dict(model=m.state_dict(), cfg=dict(cfg, arch='haar'), args=dict(old_args, arch='haar'), epoch=1), active_path)
    del m, gp
    with legacy_load_kwarg_adapter():
        reloaded, _, _ = infer.build_from_ckpt(str(active_path), device)
    require(isinstance(reloaded.haar, HaarBypass), 'infer did not restore Haar architecture')
    restored = dict(reloaded.haar.named_parameters())
    require(all(torch.equal(restored[k].detach(), v) and v.item() != 0 for k, v in values.items()),
            'infer did not restore active gate values exactly')
    compare(active, outputs(reloaded, probe), 'infer:active-haar-EMA')


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--device', choices=('cpu', 'cuda'), default='cpu')
    ap.add_argument('--vendor', action='store_true', help='use local real Hiera-L (vendored builder requires CUDA)')
    ap.add_argument('--hiera', help='optional local Hiera checkpoint in --vendor mode; otherwise random init')
    ap.add_argument('--bs', type=int, default=4)
    ap.add_argument('--size', type=int, default=352)
    ap.add_argument('--seed', type=int, default=1031)
    ap.add_argument('--threads', type=int, default=4, help='CPU intra-op threads')
    ap.add_argument('--ops-only', action='store_true', help='only check fixed transform and local top-2')
    args = ap.parse_args()
    if args.bs < 1 or args.size < 64 or args.size % 32 or args.threads < 1:
        ap.error('bs/threads must be positive, size a multiple of 32 and >=64')
    if args.hiera and (not args.vendor or not Path(args.hiera).is_file()):
        ap.error('--hiera requires --vendor and an existing local checkpoint')
    if args.device == 'cpu':
        os.environ['CUDA_VISIBLE_DEVICES'] = '-1'  # before any CUDA query; epoch_pass uses is_available()
    if args.vendor and args.device != 'cuda':
        ap.error('vendor/build_sam2 constructs the backbone on CUDA; use --device cuda for --vendor')
    device = torch.device(args.device)
    if torch.cuda.is_available() != (device.type == 'cuda'):
        ap.error('device/visibility mismatch; for CPU start fresh with CUDA_VISIBLE_DEVICES=-1')
    if device.type == 'cuda' and not torch.cuda.is_bf16_supported():
        ap.error('production epoch_pass uses CUDA BF16; BF16-capable device required')
    torch.set_num_threads(args.threads)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    print(f'torch={torch.__version__} device={device} '
          f'name={torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU"} '
          f'backbone={"real-vendor" if args.vendor else "shape-fake"} seed={args.seed} '
          f'size={args.size} bs={args.bs} threads={torch.get_num_threads()}', flush=True)
    wavelet_checks()
    msc_check()
    if args.ops_only:
        print('PASS operators only; wrapper, training and checkpoint tests NOT run')
        return
    import wrap_model as W
    ctx = nullcontext() if args.vendor else patch.object(W, 'build_sam2unet', lambda *a, **kw: ShapeBackbone())
    with ctx, tempfile.TemporaryDirectory(prefix='round02-haar-test-') as tmp:
        integrated(args, device, Path(tmp))
    print('PASS all operator, A2 first-forward, strict legacy, gradient, AdamW/EMA and checkpoint checks')


if __name__ == '__main__':
    main()
