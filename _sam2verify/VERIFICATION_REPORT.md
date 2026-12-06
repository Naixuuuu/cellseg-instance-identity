# Source-code verification report: SAM2 Hiera normalization + SAM2-UNet training config

Method: raw files fetched over HTTPS with `curl` and read with line numbers. Papers read via
`read_arxiv_paper` (arXiv 2408.08870) and `read_by_doi` (10.1007/s44267-025-00106-w), read in
full (all character slices). No code was executed.

## Provenance (what was inspected)

| Item | Value |
|---|---|
| Repo 1 | https://github.com/facebookresearch/sam2 — branch `main`, HEAD at fetch time `2b90b9f5ceec907a1c18123530e92e794ad901a4` |
| File 1 | https://raw.githubusercontent.com/facebookresearch/sam2/main/sam2/modeling/backbones/hieradet.py — HTTP 200, 10,003 bytes, 317 lines, SHA-256 `03785581CA304D0451AE0DF7A08EE0BF1E1DBE66FAD285066E6B9FFC0D88D64F` |
| Last commit touching file 1 | `aa9b8722d0585b661ded4b3dff1bd103540554ae` (2024-09-28) — file unchanged since then |
| Repo 2 | https://github.com/WZH0120/SAM2-UNet — branch `main`, HEAD at fetch time `01598e5e9912ffb23f965ecbebf4d1dfecbaa56e` |
| File 2 | https://raw.githubusercontent.com/WZH0120/SAM2-UNet/main/sam2/modeling/backbones/hieradet.py — HTTP 200, 9,131 bytes, 295 lines, SHA-256 `4853711BA496B79957B2C73862443FC72246534160061110422BD7DC45669028` |
| Last commit touching file 2 | `51847eda2db0937164720a9a5dcd757445e7fa3d` (2024-08-18) |
| Also inspected | `train.py`, `train.sh`, `test.sh`, `eval.sh`, `SAM2UNet.py`, `dataset.py`, `README.md`, `sam2_configs/sam2_hiera_l.yaml`, `sam2/build_sam.py`, `sam2/modeling/backbones/image_encoder.py` (all from WZH0120/SAM2-UNet); `sam2/configs/sam2/sam2_hiera_l.yaml`, `sam2/build_sam.py`, `sam2/modeling/backbones/utils.py`, `sam2/modeling/backbones/image_encoder.py` (from facebookresearch/sam2) |

**Both repositories were reachable.** Nothing in this report is inferred from memory of these codebases.

---

# FACT 1 — Hiera encoder normalization

## 1(a) LayerNorm rather than BatchNorm — **CONFIRMED (yes)**

`facebookresearch/sam2`, `sam2/modeling/backbones/hieradet.py`:

```python
104:        self.norm1 = norm_layer(dim)
...
122:        self.norm2 = norm_layer(dim_out)
```

and the resolution of `norm_layer`:

```python
 99:        if isinstance(norm_layer, str):
100:            norm_layer = partial(getattr(nn, norm_layer), eps=1e-6)
```

Used in `forward`:

```python
136:        x = self.norm1(x)
...
165:        x = x + self.drop_path(self.mlp(self.norm2(x)))
```

Evidence:
- `grep -c BatchNorm` over the whole 317-line file: **0 matches**. The substring `LayerNorm`
  occurs **exactly once**, at line 92 (the default value).
- `getattr(nn, "LayerNorm")` → `nn.LayerNorm`, so the default resolves to `torch.nn.LayerNorm`.
- Note the effective epsilon is **1e-6**, not PyTorch's `nn.LayerNorm` default of 1e-5, because
  `partial(..., eps=1e-6)` overrides it.
- `PatchEmbed` (imported from `sam2.modeling.backbones.utils`) is a plain strided convolution
  with no normalization, so it does not introduce BatchNorm either.

Same conclusion for the vendored copy in `WZH0120/SAM2-UNet`: `grep BatchNorm` → 0 matches;
`LayerNorm` appears once, at line 94; `norm1` at line 106, `norm2` at line 124.

## 1(b) Is the normalization layer exposed as a replaceable module? — **PARTLY: yes at block level, NO at Hiera level**

This is the part where a bare "yes" would be wrong.

**Yes, at the block level.** `MultiScaleBlock.__init__` exposes it as a constructor argument
(facebookresearch/sam2, L85–L96):

```python
 84: class MultiScaleBlock(nn.Module):
 85:     def __init__(
 86:         self,
 87:         dim: int,
 88:         dim_out: int,
 89:         num_heads: int,
 90:         mlp_ratio: float = 4.0,
 91:         drop_path: float = 0.0,
 92:         norm_layer: Union[nn.Module, str] = "LayerNorm",
 93:         q_stride: Tuple[int, int] = None,
 94:         act_layer: nn.Module = nn.GELU,
 95:         window_size: int = 0,
 96:     ):
```

It accepts either a string (resolved via `getattr(nn, ...)`, L99–L100) or an `nn.Module`/factory.
So `MultiScaleBlock(..., norm_layer="BatchNorm2d")` would construct BatchNorm layers — the
mechanism exists.

**No, at the `Hiera` level.** `Hiera.__init__` (L174–L200) has **no `norm_layer` parameter**, and
the block construction site passes nothing for it (L250–L257):

```python
250:            block = MultiScaleBlock(
251:                dim=embed_dim,
252:                dim_out=dim_out,
253:                num_heads=num_heads,
254:                drop_path=dpr[i],
255:                q_stride=self.q_stride if i in self.q_pool_blocks else None,
256:                window_size=window_size,
257:            )
```

Consequences:
- Every Hiera block in SAM2 is built with the hardcoded default `"LayerNorm"`. There is no
  supported way to substitute another normalization through the model definition.
- Config-level replacement is also impossible: upstream
  `sam2/configs/sam2/sam2_hiera_l.yaml` instantiates `Hiera` with only
  `embed_dim: 144`, `num_heads: 2`, `stages: [2, 6, 36, 4]`, `global_att_blocks: [23, 33, 43]`,
  `window_pos_embed_bkg_spatial_size: [7, 7]`, `window_spec: [8, 4, 16, 8]` — there is **no
  `norm_layer` key**, and `build_sam.py` contains no `norm_layer`/`LayerNorm`/`BatchNorm`
  reference at all (grep: 0 matches).
- Practical upshot: replacing the norm requires monkey-patching or editing the source, not a
  constructor/config argument. And if you do pass a string, the `eps=1e-6` override at L100
  applies to it too.

The vendored SAM2-UNet copy is identical here: `norm_layer` parameter at L94, same L101–L102
resolution, same no-`norm_layer` `Hiera.__init__` (L176–L201), same call site L251–L258.

## 1(c) Lines around L92–122 — verbatim

`facebookresearch/sam2`, `sam2/modeling/backbones/hieradet.py`, lines 92–122 exactly as fetched:

```python
 92:         norm_layer: Union[nn.Module, str] = "LayerNorm",
 93:         q_stride: Tuple[int, int] = None,
 94:         act_layer: nn.Module = nn.GELU,
 95:         window_size: int = 0,
 96:     ):
 97:         super().__init__()
 98: 
 99:         if isinstance(norm_layer, str):
100:             norm_layer = partial(getattr(nn, norm_layer), eps=1e-6)
101: 
102:         self.dim = dim
103:         self.dim_out = dim_out
104:         self.norm1 = norm_layer(dim)
105: 
106:         self.window_size = window_size
107: 
108:         self.pool, self.q_stride = None, q_stride
109:         if self.q_stride:
110:             self.pool = nn.MaxPool2d(
111:                 kernel_size=q_stride, stride=q_stride, ceil_mode=False
112:             )
113: 
114:         self.attn = MultiScaleAttention(
115:             dim,
116:             dim_out,
117:             num_heads=num_heads,
118:             q_pool=self.pool,
119:         )
120:         self.drop_path = DropPath(drop_path) if drop_path > 0.0 else nn.Identity()
121: 
122:         self.norm2 = norm_layer(dim_out)
```

So L92–122 is the tail of the `MultiScaleBlock.__init__` signature plus the body through the
two norm constructions (`norm1` at 104, `norm2` at 122) — i.e. exactly the region that answers
1(a) and 1(b).

In the vendored SAM2-UNet copy the same content sits at **L94–L124** (offset +2).

## Does either paper version state that Hiera uses LayerNorm? — **NO**

- **arXiv:2408.08870v1** ("SAM2-UNet: Segment Anything 2 Makes Strong Encoder for Natural and
  Medical Image Segmentation", 16 Aug 2024, 12 pages, 28,339 characters — read in full):
  the string **`LayerNorm` does not appear anywhere**. Nor does `BatchNorm`. The only
  normalization statement concerns the *decoder*: "It consists of three decoder blocks, each
  containing two 'Conv-BN-ReLU' combinations, where 'Conv' denotes a 3 × 3 convolution layer and
  'BN' represents batch normalization." Figure 1 shows a box labelled "Norm" inside the Hiera
  block, but the text never names the normalization type for Hiera. The "BN" reference is
  explicitly about the decoder and must not be transferred to the Hiera block.
- **Published version, DOI 10.1007/s44267-025-00106-w** — Xiong et al., *Visual Intelligence*
  **4**:2 (2026), article number 2, ISSN 2097-3330 / 2731-9008, published online 2026-01-13,
  received 2025-11-14 / accepted 2025-12-24, 9 pages, 49,779 characters — read in full
  (slices 0–14k, 14k–36k, 35.8k–40.3k, 40k–49.8k): **`LayerNorm` does not appear anywhere**.
  Only `BN` for the decoder, identically worded.

**Conclusion:** the "Hiera uses LayerNorm" claim is verifiable from the SAM2 source code only.
Neither the preprint nor the published paper states it. If a citation is needed for it, the
paper is not the right citation; `hieradet.py` L92/L104/L122 is.

---

# FACT 2 — SAM2-UNet training configuration

## Important structural finding: there is no `configs/` directory

The repository tree (GitHub git-tree API, recursive) contains **no `configs/` directory**. The
only YAML files are:

```
sam2_configs/__init__.py
sam2_configs/sam2_hiera_b+.yaml
sam2_configs/sam2_hiera_l.yaml
sam2_configs/sam2_hiera_s.yaml
sam2_configs/sam2_hiera_t.yaml
```

These are **model-architecture** configs (Hydra/OmegaConf `_target_` specs consumed by
`sam2.build_sam.build_sam2`), **not training-hyperparameter configs**. There is no YAML anywhere
in the repo that specifies epochs, batch size, optimizer, or LR. Those live exclusively in
`train.sh` (shell flags) and `train.py` (argparse defaults).

### `sam2_configs/sam2_hiera_l.yaml` — the model-side entries that matter, verbatim

```yaml
model:
  _target_: sam2.modeling.sam2_base.SAM2Base
  image_encoder:
    _target_: sam2.modeling.backbones.image_encoder.ImageEncoder
    scalp: 1
    trunk:
      _target_: sam2.modeling.backbones.hieradet.Hiera
      embed_dim: 144
      num_heads: 2
      stages: [2, 6, 36, 4]
      global_att_blocks: [23, 33, 43]
      window_pos_embed_bkg_spatial_size: [7, 7]
      window_spec: [8, 4, 16, 8]
```

(No training hyperparameters; no `norm_layer` key.) `SAM2UNet.py` L127 hardcodes
`model_cfg = "sam2_hiera_l.yaml"`, so Hiera-L is the only encoder actually used by the shipped
code, regardless of the other three YAMLs.

## The actual training configuration — `train.sh` verbatim (complete file, 9 lines)

```bash
CUDA_VISIBLE_DEVICES="0" \
python train.py \
--hiera_path "<set your pretrained hiera path here>" \
--train_image_path "<set your training image dir here>" \
--train_mask_path "<set your training mask dir here>" \
--save_path "<set your checkpoint saving dir here>" \
--epoch 20 \
--lr 0.001 \
--batch_size 12
```

## `train.py` verbatim, the relevant lines

```python
23: parser.add_argument("--epoch", type=int, default=20, 
24:                     help="training epochs")
25: parser.add_argument("--lr", type=float, default=0.001, help="learning rate")
26: parser.add_argument("--batch_size", default=12, type=int)
27: parser.add_argument("--weight_decay", default=5e-4, type=float)
...
43:     dataset = FullDataset(args.train_image_path, args.train_mask_path, 352, mode='train')
44:     dataloader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True, num_workers=8)
45:     device = torch.device("cuda")
46:     model = SAM2UNet(args.hiera_path)
47:     model.to(device)
48:     optim = opt.AdamW([{"params":model.parameters(), "initia_lr": args.lr}], lr=args.lr, weight_decay=args.weight_decay)
49:     scheduler = CosineAnnealingLR(optim, args.epoch, eta_min=1.0e-7)
...
57:             optim.zero_grad()
58:             pred0, pred1, pred2 = model(x)
59:             loss0 = structure_loss(pred0, target)
60:             loss1 = structure_loss(pred1, target)
61:             loss2 = structure_loss(pred2, target)
62:             loss = loss0 + loss1 + loss2
63:             loss.backward()
64:             optim.step()
...
68:         scheduler.step()
69:         if (epoch+1) % 5 == 0 or (epoch+1) == args.epoch:
70:             torch.save(model.state_dict(), os.path.join(args.save_path, 'SAM2-UNet-%d.pth' % (epoch + 1)))
```

Note: `initia_lr` on L48 is a typo in the repository (an extra, unused key in the param group);
it is harmless because `lr=args.lr` is also passed.

## Answers in the requested fields

| Field | Repo value (source) | Paper value |
|---|---|---|
| Input image size | **352 × 352** — `train.py` L43 `FullDataset(..., 352, mode='train')`; `dataset.py` L75/L83 `Resize((size, size))`; also `SAM2UNet.py` L179 `torch.randn(1, 3, 352, 352)` | "All input images are resized to 352 × 352" |
| Batch size | **12** — `train.sh --batch_size 12`, `train.py` L26 default 12 | "with a batch size of 12" |
| Number of GPUs | **1** — `train.sh` L1 `CUDA_VISIBLE_DEVICES="0"`; no `DataParallel`/`DistributedDataParallel` anywhere in `train.py`; `device = torch.device("cuda")` (L45) | "trained on a single NVIDIA RTX 4090 GPU with 24 GB of memory" |
| Optimizer | **AdamW** (`torch.optim.AdamW`), `lr=0.001`, `weight_decay=5e-4` — `train.py` L27, L48 | "AdamW optimizer with an initial learning rate of 0.001" |
| LR schedule | **CosineAnnealingLR**, `T_max = args.epoch`, `eta_min = 1.0e-7`, stepped once per epoch — `train.py` L49 + L68 | "applying cosine decay" |
| Epochs | **20** (both `train.sh` and the `train.py` default) | **50** for COD and SOD; **20** for MAS, mirror detection, polyp |
| Iterations | **not stated anywhere** | **not stated anywhere** |
| Encoder frozen? | **YES — frozen, adapters-only** (see below) | "we freeze the parameters of Hiera and insert adapters before each multi-scale block of Hiera" |
| GPU memory | repo says **nothing** | **24 GB** (RTX 4090); no peak-VRAM measurement reported |

### Encoder frozen vs. fully fine-tuned — **FROZEN + adapters, not full fine-tuning**

`SAM2UNet.py` L140–L151, verbatim:

```python
140:         self.encoder = model.image_encoder.trunk
141: 
142:         for param in self.encoder.parameters():
143:             param.requires_grad = False
144:         blocks = []
145:         for block in self.encoder.blocks:
146:             blocks.append(
147:                 Adapter(block)
148:             )
149:         self.encoder.blocks = nn.Sequential(
150:             *blocks
151:         )
```

with the adapter definition (L51–L67):

```python
51: class Adapter(nn.Module):
52:     def __init__(self, blk) -> None:
53:         super(Adapter, self).__init__()
54:         self.block = blk
55:         dim = blk.attn.qkv.in_features
56:         self.prompt_learn = nn.Sequential(
57:             nn.Linear(dim, 32),
58:             nn.GELU(),
59:             nn.Linear(32, dim),
60:             nn.GELU()
61:         )
62: 
63:     def forward(self, x):
64:         prompt = self.prompt_learn(x)
65:         promped = x + prompt
66:         net = self.block(promped)
67:         return net
```

The adapter is a 32-dimensional bottleneck MLP inserted **before** each Hiera multi-scale block
(input + prompt, then the frozen block). The decoder side (`rfb1..rfb4`, `up1..up4`, `side1`,
`side2`, `head`, L152–L162) is created after the freeze loop and is therefore trainable.

Two nuances that matter if this is written up:
1. `Adapter.__init__` runs *after* the freeze loop, so `prompt_learn` keeps the default
   `requires_grad=True`. That is precisely the mechanism by which the adapters get trained. If
   the ordering were reversed, the adapters would also be frozen.
2. `train.py` L48 builds the optimizer over **`model.parameters()`**, which includes the frozen
   encoder tensors. They receive no gradient (`requires_grad=False` ⇒ `grad is None`), so
   `AdamW.step()` skips them. The *effective* behaviour is adapters + decoder only, but the
   param groups are **not filtered** — so `len(optim.param_groups[0]['params'])` counts frozen
   tensors too. Anyone reporting "trainable parameter count" from the optimizer would overcount.
   (This is my reading of the source plus standard PyTorch semantics; I did not execute the code.)

Reinforcing evidence from the published paper, Table 7 (parameters excluding the decoder):
Hiera-L total **213.8M**, learnable **1.7M**; Hiera-Base+ 69.3M / 0.6M; Hiera-Small 34.3M / 0.4M;
Hiera-Tiny 27.1M / 0.3M. Table 8 ("Impact of PEFT design") reports that removing the adapter and
freezing the encoder entirely drops MAS3K mIoU from 0.799 to 0.746 ("the mIoU decreased by 5.3%").
The archived preprint text says "214M for Hiera-L" and the published body text says "212 million
for Hiera-L" while its own Table 7 says 213.8M — a minor internal inconsistency in the paper,
not something I can resolve.

### Loss and augmentation
- Loss: `structure_loss` = weighted BCE + weighted IoU (`train.py` L31–L39), summed over the
  three heads (`loss = loss0 + loss1 + loss2`, L62). Matches the paper's
  `L_total = Σ_{i=1..3} L(G, S_i)` with `L = L_wIoU + L_wBCE`.
- Augmentation (`dataset.py` L74–L80, train mode): `Resize((size,size))` →
  `RandomHorizontalFlip(p=0.5)` → `RandomVerticalFlip(p=0.5)` → `ToTensor()` →
  `Normalize([0.485,0.456,0.406], [0.229,0.224,0.225])`. Matches the paper's "random vertical
  and horizontal flips".
- `DataLoader(..., shuffle=True, num_workers=8)` (`train.py` L44).
- Checkpoints saved at epochs 5, 10, 15, and 20 (`train.py` L69–L71).

### Iterations — arithmetic only, clearly flagged as MY computation

**No iteration count is stated in the repository or in either paper version.** It is a function
of the training-set size, which the repo's `train.sh` does not pin down (dataset paths are
placeholders). Using the published Table 1 training-set sizes and `iterations/epoch =
ceil(N_train / 12)`:

| Task / dataset | N_train (published Table 1) | iters/epoch | epochs | total iters |
|---|---|---|---|---|
| COD (CAMO + COD10K combined) | 1000 + 3040 = 4040 | 337 | 50 | 16,850 |
| SOD (DUTS) | 10,553 | 880 | 50 | 44,000 |
| MAS (MAS3K) | 1,769 | 148 | 20 | 2,960 |
| MAS (RMAS) | 2,514 | 210 | 20 | 4,200 |
| Mirror (MSD) | 3,063 | 256 | 20 | 5,120 |
| Mirror (PMD) | 5,096 | 425 | 20 | 8,500 |
| Polyp (Kvasir-SEG + CVC-ClinicDB combined) | 900 + 550 = 1450 | 121 | 20 | 2,420 |

These are **my calculations on the paper's numbers, not values reported by any source.** The
combined-training-set note is from the *published* version's Table 1 caption ("For camouflaged
object detection, the training set is obtained by combining CAMO [42] and COD10K [43]. For polyp
segmentation, the training set is obtained by combining Kvasir-SEG [44] and CVC-ClinicDB [45]");
the arXiv v1 table lists the same rows without that caption.

### GPU memory
- **Reported:** the published paper states "trained on a single NVIDIA RTX 4090 GPU with 24 GB of
  memory". That is a hardware statement, not a measurement of peak memory use.
- **Implied, not measured:** the paper claims the design allows training "even on memory-limited
  devices" (abstract/intro; published version: "allowing the model to be trained even on
  memory-limited devices"), and the 1.7M learnable parameters for Hiera-L (plus the decoder)
  make that plausible.
- **No peak-VRAM figure is given anywhere.** I could not verify an actual memory requirement.

---

# What I could NOT verify

1. **No training YAML exists.** The request assumed `.yaml` files in `configs/`; that directory
   does not exist. `sam2_configs/*.yaml` are model-architecture configs and contain no training
   hyperparameters. All training settings come from `train.sh` / `train.py`. If a `.yaml` quote
   is needed for a manuscript, there is nothing to quote.
2. **The 50-epoch COD/SOD setting is not in the repo.** `train.sh` and `train.py` both specify 20.
   Any claim that the repo trains COD/SOD for 50 epochs is unsupported by this commit; the paper
   is the only source for 50.
3. **Multi-scale training for polyp `{1, 1.25}` is not implemented in the shipped code.**
   `dataset.py` only does `Resize((size, size))`; there is no scale randomisation. The paper's
   statement ("For polyp segmentation, we also adopt a multi-scale training strategy {1, 1.25}")
   is therefore not reproducible from commit `01598e5`. This is a genuine reproducibility gap and
   is worth flagging to anyone building on this repo.
4. **Iteration counts** are not reported by any source (table above is my arithmetic).
5. **Actual peak GPU memory** is not reported; only the GPU model/capacity.
6. **Which exact code commit produced the released checkpoints** — the README links Google Drive
   checkpoints with no commit pin, so I cannot confirm they were trained with this `train.sh`.
7. **The LayerNorm claim is not stated in either paper version** (arXiv v1 or the published
   Visual Intelligence article); I verified this by reading the complete text of both, not by
   searching a truncated abstract.
8. I did **not execute** any of this code, so the `requires_grad` / optimizer interaction in
   FACT 2 is a source-reading conclusion plus standard PyTorch semantics, not an observed run.
9. Minor provenance note, not asked: the vendored `sam2_configs/sam2_hiera_l.yaml` sets the
   memory-attention `feat_sizes: [32, 32]`, whereas current `facebookresearch/sam2` `main` has
   `[64, 64]` — consistent with the README's instruction to use SAM2 (not SAM2.1). It is moot for
   SAM2-UNet because `SAM2UNet.py` L132–L138 deletes the memory modules.

## Local artifacts
Raw fetched files and this report: `_sam2verify\`
(`sam2_hieradet.py`, `sam2unet_hieradet.py`, `u_train.sh`, `u_train.py`, `u_SAM2UNet.py`,
`u_dataset.py`, `u_README.md`, `cfg_sam2_hiera_l.yaml`, `upstream_sam2_hiera_l.yaml`,
`upstream_build_sam.py`, `upstream_utils.py`, `upstream_image_encoder.py`, `u_test.sh`,
`u_eval.sh`, `VERIFICATION_REPORT.md`)
