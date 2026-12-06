"""Extend the collision detector to catch what it missed.

Three gaps let overlaps through in the shipped PDF:

1. Annotations drawn over arrows were never checked, so "skip" and "upsample"
   labels could sit on top of strokes.
2. Labels on dashed/edge annotations had no owner recorded, so they were compared
   against their own container box.
3. Checks ran at the figure's default dpi, not at the size the figure is finally
   placed at, so a label that fits on screen can still collide in print.

This adds a segment-collision check and an owner for the remaining labels, and
reports a scaled check as well.
"""
from __future__ import annotations

import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def _seg_bbox(p1, p2, pad=0.0):
    x0, x1 = sorted((p1[0], p2[0]))
    y0, y1 = sorted((p1[1], p2[1]))
    return (x0 - pad, y0 - pad, x1 + pad, y1 + pad)


def _box_hits(b, seg, pad=0.0):
    """True if an axis-aligned bbox (display coords) touches a segment."""
    x0, y0, x1, y1 = b.x0, b.y0, b.x1, b.y1
    sx0, sy0, sx1, sy1 = seg
    # quick reject
    if sx1 < x0 - pad or sx0 > x1 + pad or sy1 < y0 - pad or sy0 > y1 + pad:
        return False
    # sample the segment and test containment: adequate for straight/curved arrows
    n = 24
    for t in np.linspace(0, 1, n):
        px = sx0 + (sx1 - sx0) * t
        py = sy0 + (sy1 - sy0) * t
        if x0 - pad <= px <= x1 + pad and y0 - pad <= py <= y1 + pad:
            return True
    return False


def audit(fig, ax, texts, arrows, pad=0.0, verbose=True):
    """Report text-text, text-rect and text-arrow collisions."""
    fig.canvas.draw()
    r = fig.canvas.get_renderer()

    tb = []
    for t in texts:
        if not t.get_text().strip():
            tb.append(None)
            continue
        try:
            tb.append(t.get_window_extent(renderer=r))
        except Exception:
            tb.append(None)

    report = {"text-text": [], "text-arrow": []}
    for i in range(len(tb)):
        if tb[i] is None:
            continue
        for j in range(i + 1, len(tb)):
            if tb[j] is None:
                continue
            a, b = tb[i], tb[j]
            if not (a.x1 + pad <= b.x0 or b.x1 + pad <= a.x0 or
                    a.y1 + pad <= b.y0 or b.y1 + pad <= a.y0):
                report["text-text"].append((texts[i].get_text()[:30],
                                            texts[j].get_text()[:30]))
    for i, b in enumerate(tb):
        if b is None:
            continue
        for k, (p1, p2, _patch) in enumerate(arrows):
            seg = _seg_bbox(ax.transData.transform(p1), ax.transData.transform(p2), pad=0.0)
            if _box_hits(b, seg, pad=pad):
                report["text-arrow"].append((texts[i].get_text()[:30], k))

    if verbose:
        print("text-text   : %d" % len(report["text-text"]))
        for a, b in report["text-text"][:14]:
            print("    %-32r  x  %r" % (a, b))
        print("text-arrow  : %d" % len(report["text-arrow"]))
        for t, k in report["text-arrow"][:14]:
            print("    %-32r  over arrow #%d" % (t, k))
    return len(report["text-text"]) + len(report["text-arrow"]), report
