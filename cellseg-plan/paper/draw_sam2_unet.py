#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Draw an editable, flat SVG using only the Python standard library.
Usage: python draw_sam2_unet.py [output.svg]
The reference RFB uses a 3x3 fusion convolution; up4 is declared but unused.
"""
from pathlib import Path
from html import escape
import sys
import xml.etree.ElementTree as ET

W, H = 2160, 1440
TEXT = {
    "title": "SAM2-UNet with group feedback and a boundary head",
    "subtitle": "Reference configuration + this work | Hiera encoder / U-shaped decoder",
    "encoder": "Hiera encoder (SAM2 backbone)",
    "decoder": "Decoder: RFB features + Up fusion",
    "freeze": "Upstream default: original encoder frozen; Adapters + RFBs + decoder + heads trainable.",
    "finetune": "this work: full encoder fine-tuning; Adapters retained",
    "input": "Input image",
    "input_shape": "3 @ 1/1",
    "e1": "Stage 1 + Adapters",
    "e1_shape": "144 @ 1/4",
    "e2": "Stage 2 + Adapters",
    "e2_shape": "288 @ 1/8",
    "e3": "Stage 3 + Adapters",
    "e3_shape": "576 @ 1/16",
    "e4": "Stage 4 / bottleneck",
    "e4_shape": "1152 @ 1/32",
    "r1": "RFB_modified(144, 64)",
    "r1_shape": "64 @ 1/4",
    "r2": "RFB_modified(288, 64)",
    "r2_shape": "64 @ 1/8",
    "r3": "RFB_modified(576, 64)",
    "r3_shape": "64 @ 1/16",
    "r4": "RFB_modified(1152, 64)",
    "r4_shape": "64 @ 1/32",
    "skip1": "skip / RFB",
    "skip2": "skip / RFB",
    "skip3": "skip / RFB",
    "seed": "decoder seed",
    "u3": "up3: Up(128, 64)",
    "u3_shape": "64 @ 1/4",
    "u2": "up2: Up(128, 64)",
    "u2_shape": "64 @ 1/8",
    "u1": "up1: Up(128, 64)",
    "u1_shape": "64 @ 1/16",
    "bottleneck": "RFB4 feature",
    "bottleneck_shape": "64 @ 1/32",
    "up_arrow1": "bilinear ×2",
    "up_arrow2": "bilinear ×2",
    "up_arrow3": "bilinear ×2",
    "gfb": "★ GFB (this work)",
    "gfb_shape": "64 @ 1/4",
    "gfb_note": "group feedback",
    "semantic": "head: semantic",
    "semantic_conv": "1×1 conv; 1 @ 1/4",
    "semantic_out": "bilinear ×4 → 1 @ 1/1",
    "boundary": "Boundary (this work)",
    "boundary_conv": "1×1 conv; C_b @ 1/4",
    "boundary_note": "C_b / output resize: unspecified",
    "side2": "side2: 1×1 conv",
    "side2_shape": "1 @ 1/8",
    "side2_out": "bilinear ×8 → 1 @ 1/1",
    "side1": "side1: 1×1 conv",
    "side1_shape": "1 @ 1/16",
    "side1_out": "bilinear ×16 → 1 @ 1/1",
    "unused": "up4: Up(128, 64) — declared, not called in forward()",
    "unused_note": "No connected feature tensor / resolution; no fourth upsampling step.",
    "heads_note": "Reference heads tap up1, up2 and up3 at their respective scales.",
    "adapter_title": "Adapter around EVERY encoder block",
    "adapter1": "dim = block.attn.qkv.in_features",
    "adapter2": "p(x) = Linear(dim, 32) → GELU",
    "adapter3": "         → Linear(32, dim) → GELU",
    "adapter4": "output = original_block(x + p(x))",
    "up_title": "Up(128, 64): two-input fusion",
    "up1_detail": "decoder 64 → bilinear ×2 → size alignment (F.pad)",
    "up2_detail": "concat with RFB skip 64 → 128 channels",
    "up3_detail": "DoubleConv(128, 64, mid=64)",
    "up4_detail": "(3×3 conv + BN + ReLU) × 2",
    "rfb_title": "RFB_modified(C, 64): four parallel branches",
    "rfb_input": "C ∈ {144, 288, 576, 1152}; spatial scale unchanged",
    "branch0": "B0: 1×1",
    "branch1": "B1: 1×1 → 1×3 → 3×1 → 3×3 (dilation 3)",
    "branch2": "B2: 1×1 → 1×5 → 5×1 → 3×3 (dilation 5)",
    "branch3": "B3: 1×1 → 1×7 → 7×1 → 3×3 (dilation 7)",
    "rfb_fusion": "4 × 64 → concat 256 → 3×3 conv + BN → 64",
    "rfb_residual": "+ residual: 1×1 conv + BN (C → 64) → ReLU",
    "rfb_basic": "Each branch step is Conv + BN (BasicConv2d).",
    "rfb_correction": "Source correction: fusion is 3×3; task text stated 1×1.",
    "gfb_title": "★ GFB: group feedback (this work)",
    "gfb1": "Input: decoder feature 64 @ 1/4",
    "gfb2": "Each 2×2 window → 15 joint partition classes (K4)",
    "gfb3": "Re-average features within predicted groups",
    "gfb4": "→ predict again",
    "gfb5": "Consistency self-supervision across overlapping windows",
    "gfb6": "Semantic head and boundary head run in parallel.",
    "gfb7": "Placement shown: both heads read the refined features.",
    "gfb8": "GFB internals / loss weights: not specified.",
    "gfb9": "No extra layers or numerical hyperparameters assumed.",
    "legend_ref": "configuration from the reference implementation",
    "legend_work": "this work (green + dashed outline)",
    "legend_default": "upstream default behaviour / inactive declaration",
    "legend_arrow": "Arrows: feature flow; horizontal arrows: RFB skip connections",
    "legend_scale": "Labels: channels @ spatial scale relative to input; block sizes are schematic.",
    "source": "Source: github.com/WZH0120/SAM2-UNet / main / SAM2UNet.py",
}

INK = "#172635"
BLUE = "#365e81"
BLUE_FILL = "#edf3f9"
GREEN = "#17613d"
GREEN_FILL = "#e6f2e9"
GRAY = "#59616a"
PARTS = []
USED = []


def add(s):
    PARTS.append(s)


def box(x, y, w, h, kind="ref", width=2):
    stroke, fill, dash = {
        "ref": (BLUE, BLUE_FILL, ""),
        "work": (GREEN, GREEN_FILL, ' stroke-dasharray="10 5"'),
        "default": (GRAY, "#f5f5f5", ' stroke-dasharray="3 5"'),
        "panel": (BLUE, "#ffffff", ""),
    }[kind]
    add(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" '
        f'fill="{fill}" stroke="{stroke}" stroke-width="{width}"{dash}/>')


def label(key, x, y, size=20, anchor="start", bold=False, color=INK):
    USED.append(key)
    weight = "700" if bold else "400"
    add(f'<text x="{x}" y="{y}" font-size="{size}" text-anchor="{anchor}" '
        f'font-weight="{weight}" fill="{color}">{escape(TEXT[key])}</text>')


def arrow(points, work=False, end=True):
    color = GREEN if work else BLUE
    marker = "green" if work else "blue"
    coords = " ".join(f"{x},{y}" for x, y in points)
    tip = f' marker-end="url(#{marker})"' if end else ""
    add(f'<polyline points="{coords}" fill="none" stroke="{color}" '
        f'stroke-width="2.5" stroke-linejoin="round"{tip}/>')


def node(x, y, w, h, title, shape, kind="ref", size=20):
    box(x, y, w, h, kind)
    label(title, x + w / 2, y + h / 2 - 7, size, "middle", True)
    label(shape, x + w / 2, y + h / 2 + 22, 22, "middle")


def render():
    PARTS.clear()
    USED.clear()
    add('<?xml version="1.0" encoding="UTF-8"?>')
    add(f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" '
        f'viewBox="0 0 {W} {H}" role="img">')
    add(f'<title>{escape(TEXT["title"])}</title>')
    add('<defs>')
    for ident, color in (("blue", BLUE), ("green", GREEN)):
        add(f'<marker id="{ident}" viewBox="0 0 10 10" refX="9" refY="5" '
            f'markerWidth="8" markerHeight="8" orient="auto-start-reverse">'
            f'<path d="M 0 0 L 10 5 L 0 10 z" fill="{color}"/></marker>')
    add('</defs>')
    add(f'<rect width="{W}" height="{H}" fill="white"/>')
    add('<g font-family="Arial, DejaVu Sans, sans-serif">')
    label("title", 40, 48, 32, bold=True)
    label("subtitle", 40, 83, 21)
    box(40, 104, 2080, 42, "default")
    label("freeze", 58, 132, 21, color=GRAY)
    box(40, 158, 920, 42, "work")
    label("finetune", 58, 187, 22, bold=True, color=GREEN)
    label("encoder", 310, 230, 22, bold=True)
    label("decoder", 1080, 230, 22, bold=True)

    # Connections are drawn behind their feature blocks.
    arrow([(75, 300), (90, 300)])
    enc = [(90, 250, 220, 100), (200, 400, 260, 90),
           (310, 550, 300, 80), (420, 700, 340, 70)]
    dec = [(1430, 250, 175, 100), (1320, 400, 175, 90),
           (1210, 550, 175, 80), (1110, 700, 175, 70)]
    for a, b in zip(enc, enc[1:]):
        x, y, w, h = a
        nx, ny, nw, _ = b
        arrow([(x + w / 2, y + h), (nx + nw / 2, ny)])
    for i, ((x, y, w, h), (dx, dy, dw, dh)) in enumerate(zip(enc, dec)):
        cy = y + h / 2
        arrow([(x + w, cy), (880, cy)])
        arrow([(1095, cy), (dx, cy)])
        if i < 3:
            label(f"skip{i + 1}", 790, cy - 13, 18, "middle")
    for lower, upper, key in ((dec[3], dec[2], "up_arrow1"),
                              (dec[2], dec[1], "up_arrow2"),
                              (dec[1], dec[0], "up_arrow3")):
        x, y, w, _ = lower
        ux, uy, uw, uh = upper
        arrow([(x + w / 2, y), (ux + uw / 2, uy + uh)])
        label(key, x + w / 2 + 52, (y + uy + uh) / 2 + 5, 18)
    arrow([(1605, 300), (1635, 300)], work=True)
    arrow([(1860, 300), (1880, 300), (1880, 245), (1910, 245)], work=True)
    arrow([(1880, 300), (1880, 362), (1910, 362)], work=True)
    arrow([(1495, 445), (1910, 445)])
    arrow([(1385, 590), (1910, 590)])

    # Encoder widths increase with channel count; dimensions are schematic.
    box(8, 255, 67, 90)
    label("input", 41, 278, 11, "middle", True)
    label("input_shape", 41, 306, 15, "middle")
    for i, (x, y, w, h) in enumerate(enc, 1):
        box(x - 5, y - 5, w + 10, h + 10, "work", 2.5)
        node(x, y, w, h, f"e{i}", f"e{i}_shape")
    for i, (_, y, _, h) in enumerate(enc, 1):
        cy = y + h / 2
        node(880, cy - 37, 215, 74, f"r{i}", f"r{i}_shape", size=17)
    for index, (x, y, w, h) in enumerate(dec[:3]):
        n = 3 - index
        node(x, y, w, h, f"u{n}", f"u{n}_shape", size=18)
    node(*dec[3], "bottleneck", "bottleneck_shape", size=20)
    label("seed", 1120, 793, 18)

    box(1635, 250, 225, 100, "work", 3.5)
    label("gfb", 1747, 278, 22, "middle", True, GREEN)
    label("gfb_shape", 1747, 308, 23, "middle", True)
    label("gfb_note", 1747, 333, 18, "middle")
    box(1910, 210, 225, 88)
    label("semantic", 2022, 234, 20, "middle", True)
    label("semantic_conv", 2022, 260, 18, "middle")
    label("semantic_out", 2022, 284, 17, "middle")
    box(1910, 318, 225, 88, "work")
    label("boundary", 2022, 344, 19, "middle", True)
    label("boundary_conv", 2022, 372, 18, "middle")
    label("boundary_note", 1910, 395, 12)
    for y, name in ((423, "side2"), (568, "side1")):
        box(1910, y, 225, 86)
        label(name, 2022, y + 23, 20, "middle", True)
        label(name + "_shape", 2022, y + 49, 21, "middle")
        label(name + "_out", 2022, y + 73, 17, "middle")
    box(1420, 700, 700, 92, "default")
    label("unused", 1435, 730, 20, bold=True, color=GRAY)
    label("unused_note", 1435, 761, 18, color=GRAY)
    label("heads_note", 1420, 825, 18)

    # Technical insets: exact reference operations and the supplied GFB design.
    box(40, 860, 620, 410, "panel")
    label("adapter_title", 58, 892, 23, bold=True)
    for key, y in (("adapter1", 925), ("adapter2", 958),
                   ("adapter3", 988), ("adapter4", 1021)):
        label(key, 58, y, 21)
    add(f'<path d="M 58 1040 H 642" stroke="{BLUE}" fill="none"/>')
    label("up_title", 58, 1072, 23, bold=True)
    for key, y in (("up1_detail", 1106), ("up2_detail", 1143),
                   ("up3_detail", 1180), ("up4_detail", 1217)):
        label(key, 58, y, 20)

    box(680, 860, 760, 410, "panel")
    label("rfb_title", 698, 892, 23, bold=True)
    label("rfb_input", 698, 925, 20)
    for i, y in enumerate((956, 1000, 1044, 1088)):
        box(707, y - 23, 707, 34)
        label(f"branch{i}", 722, y, 20)
    label("rfb_fusion", 698, 1134, 21, bold=True)
    label("rfb_residual", 698, 1171, 21)
    label("rfb_basic", 698, 1208, 20)
    label("rfb_correction", 698, 1245, 20, bold=True)

    box(1460, 860, 660, 410, "work", 3)
    label("gfb_title", 1478, 892, 23, bold=True, color=GREEN)
    for i, y in enumerate((928, 963, 998, 1033, 1068,
                            1103, 1138, 1173, 1208), 1):
        label(f"gfb{i}", 1478, y, 20)

    # Patterns and explicit wording retain meaning in monochrome printing.
    box(40, 1296, 28, 22)
    label("legend_ref", 80, 1314, 19)
    box(680, 1296, 28, 22, "work")
    label("legend_work", 720, 1314, 19)
    box(1260, 1296, 28, 22, "default")
    label("legend_default", 1300, 1314, 19)
    label("legend_arrow", 40, 1350, 19)
    label("legend_scale", 40, 1382, 19)
    label("source", 40, 1415, 18, color=GRAY)
    add('</g></svg>')
    if set(USED) != set(TEXT) or len(USED) != len(TEXT):
        raise RuntimeError("Every visible text entry must be drawn exactly once.")
    svg = "\n".join(PARTS)
    ET.fromstring(svg)  # Verify well-formed XML before writing the file.
    return svg


def main():
    output = Path(sys.argv[1] if len(sys.argv) > 1 else "sam2_unet_u.svg")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(render(), encoding="utf-8")
    print(f"SVG: {output.resolve()}")
    print("Visible text inventory (dictionary order):")
    for i, (key, text) in enumerate(TEXT.items(), 1):
        print(f"{i:02d}. [{key}] {text}")


if __name__ == "__main__":
    main()
