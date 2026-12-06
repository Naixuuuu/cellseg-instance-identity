"""Make the official Hiera importable without installing all of SAM2.

The official backbone module imports exactly five names from two SAM2 modules:
PatchEmbed, window_partition, window_unpartition from
sam2.modeling.backbones.utils, and DropPath, MLP from sam2.modeling.sam2_utils.

Both source files were fetched verbatim from the SAM2 repository. This creates a
minimal `sam2` package on sys.path that re-exports those five names, so the
backbone runs unmodified. Nothing is reimplemented here.
"""
from __future__ import annotations

import os
import sys
import types

UP = r"cellseg-plan/audit\upstream"


def install() -> None:
    if "sam2" in sys.modules:
        return

    sys.path.insert(0, UP)

    import importlib.util

    def load(name, path):
        spec = importlib.util.spec_from_file_location(name, path)
        mod = importlib.util.module_from_spec(spec)
        sys.modules[name] = mod
        spec.loader.exec_module(mod)
        return mod

    bu = load("_sam2_backbones_utils", os.path.join(UP, "sam2_backbones_utils.py"))

    # sam2_utils.py cannot be imported wholesale: it pulls sam2.utils.misc, which
    # in turn needs the compiled _C extension. DropPath and MLP are self-contained
    # however, so their source lines are executed verbatim in a namespace holding
    # only torch. They are not reimplemented here.
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    src = open(os.path.join(UP, "sam2_utils.py"), encoding="utf-8").read().splitlines()
    # DropPath: line 92 -> 107 ; MLP: line 112 -> 135  (1-based, inclusive)
    block = "\n".join(src[91:107] + ["", ""] + src[111:136])
    ns = {"torch": torch, "nn": nn, "F": F}
    exec(compile(block, "sam2_utils_excerpt", "exec"), ns)
    DropPath, MLP = ns["DropPath"], ns["MLP"]

    sam2 = types.ModuleType("sam2")
    modeling = types.ModuleType("sam2.modeling")
    backbones = types.ModuleType("sam2.modeling.backbones")

    utils_mod = types.ModuleType("sam2.modeling.backbones.utils")
    utils_mod.PatchEmbed = bu.PatchEmbed
    utils_mod.window_partition = bu.window_partition
    utils_mod.window_unpartition = bu.window_unpartition

    sam2_utils = types.ModuleType("sam2.modeling.sam2_utils")
    sam2_utils.DropPath = DropPath
    sam2_utils.MLP = MLP

    for name, mod in (
        ("sam2", sam2),
        ("sam2.modeling", modeling),
        ("sam2.modeling.backbones", backbones),
        ("sam2.modeling.backbones.utils", utils_mod),
        ("sam2.modeling.sam2_utils", sam2_utils),
    ):
        sys.modules[name] = mod

    modeling.backbones = backbones
    backbones.utils = utils_mod
    sam2.modeling = modeling
    print("installed a minimal sam2 shim re-exporting the real helpers")
