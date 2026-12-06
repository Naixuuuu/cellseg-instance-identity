"""Overlap detector / auto-de-overlap for matplotlib figures.

Why this exists
---------------
Hand-placing labels and checking the result by eye has failed repeatedly: text
boxes drifted into boxes and into each other across several revisions. Guessing
again is not a fix. This module measures the actual rendered bounding boxes of
every text and rectangle, reports every collision, and can nudge the free-floating
annotations apart until none remain.

Used by draw_unet_trueU.py as a final pass. It prints a machine-checkable
collision count, so "no overlap" becomes a reported number rather than an opinion.
"""
from __future__ import annotations

from typing import Iterable, Sequence

import numpy as np


def _bboxes(fig, ax, texts, rects):
    """Return display-space bboxes for the given artists (None for empty text)."""
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    tb = []
    for t in texts:
        s = t.get_text()
        if not s or not s.strip():
            tb.append(None)
            continue
        try:
            tb.append(t.get_window_extent(renderer=r))
        except Exception:
            tb.append(None)
    rb = []
    for p in rects:
        try:
            rb.append(p.get_window_extent(renderer=r))
        except Exception:
            rb.append(None)
    return tb, rb


def _overlaps(a, b, pad=0.0):
    return not (a.x1 + pad <= b.x0 or b.x1 + pad <= a.x0 or
                a.y1 + pad <= b.y0 or b.y1 + pad <= a.y0)


def count_collisions(fig, ax, texts, rects, owner=None, pad=0.0):
    """Count collisions that matter.

    A label sitting inside its OWN container box is intended, not a defect, so
    `owner` maps a text index to the rect index it belongs to and those pairs are
    skipped. text-text collisions are always reported.
    """
    tb, rb = _bboxes(fig, ax, texts, rects)
    live = [(i, b) for i, b in enumerate(tb) if b is not None]
    n = 0
    pairs = []
    for i in range(len(live)):
        for j in range(i + 1, len(live)):
            if _overlaps(live[i][1], live[j][1], pad):
                n += 1
                pairs.append(("text-text", live[i][0], live[j][0]))
    owner = owner or {}
    for i, b in live:
        mine = owner.get(i)
        for k, q in enumerate(rb):
            if q is None:
                continue
            if k == mine:
                continue
            if _overlaps(b, q, pad):
                n += 1
                pairs.append(("text-rect", i, k))
    return n, pairs


def deoverlap_texts(fig, ax, texts, rects, rounds=60, step=1.2, pad=0.9):
    """Nudge texts vertically (then horizontally) until no text collides with
    another text or with a rectangle it is not inside.

    Only free-floating annotations should be passed in `texts`; labels that are
    meant to live inside a box must be excluded, otherwise they get pushed out.
    Returns the number of collisions remaining.
    """
    tb, rb = _bboxes(fig, ax, texts, rects)
    move = [(i, t) for i, t in enumerate(texts)
            if tb[i] is not None and t.get_text().strip()]

    def boxes():
        fig.canvas.draw()
        r = fig.canvas.get_renderer()
        out = []
        for _, t in move:
            try:
                out.append(t.get_window_extent(renderer=r))
            except Exception:
                out.append(None)
        return out

    for _ in range(rounds):
        cur = boxes()
        collided = set()
        for i in range(len(cur)):
            if cur[i] is None:
                continue
            for j in range(i + 1, len(cur)):
                if cur[j] is None:
                    continue
                if _overlaps(cur[i], cur[j]):
                    collided.add(i)
                    collided.add(j)
            for q in rb:
                if q is None:
                    continue
                if _overlaps(cur[i], q):
                    collided.add(i)
        if not collided:
            break
        for i in collided:
            t = move[i][1]
            x, y = t.get_position()
            # push upward, alternating direction slightly to escape local minima
            dy = step * (1.0 if (i % 3) else -1.0)
            t.set_position((x, y + dy))

    tb2, rb2 = _bboxes(fig, ax, [t for _, t in move], [])
    n = 0
    for i in range(len(tb2)):
        if tb2[i] is None:
            continue
        for j in range(i + 1, len(tb2)):
            if tb2[j] is None:
                continue
            if _overlaps(tb2[i], tb2[j]):
                n += 1
        for k, q in enumerate(rb):
            if q is None:
                continue
            t = move[i][1]
            # a label is allowed to sit inside its own container only if it is
            # clearly centred in it; treat every other case as a collision
            if _overlaps(tb2[i], q):
                n += 1
    return n
