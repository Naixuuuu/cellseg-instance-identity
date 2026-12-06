from pathlib import Path
from html import escape
import json

OUT = Path("paper_figures")
OUT.mkdir(exist_ok=True)

BLUE = "#28649A"
GREEN = "#26734D"
GRAY = "#626970"
RED = "#AD4141"
INK = "#202830"


class Figure:
    def __init__(self, name):
        self.name = name
        self.labels = []
        self.s = [
            '<svg xmlns="http://www.w3.org/2000/svg" '
            'width="192mm" height="84mm" viewBox="0 0 1600 700">'
            "<defs>"
            '<marker id="arrow" markerWidth="8" markerHeight="8" '
            'refX="7" refY="4" orient="auto">'
            '<path d="M0,0 L8,4 L0,8 Z" fill="#202830"/>'
            "</marker>"
            "</defs>"
            '<rect width="1600" height="700" fill="white"/>'
        ]

    def text(
        self, x, y, t, size=20, anchor="start",
        bold=False, color=INK
    ):
        self.labels.append(t)
        self.s.append(
            f'<text x="{x}" y="{y}" '
            'font-family="Arial, Helvetica, sans-serif" '
            f'font-size="{size}" text-anchor="{anchor}" '
            f'font-weight="{700 if bold else 400}" fill="{color}">'
            f"{escape(t)}</text>"
        )

    def rect(
        self, x, y, w, h, stroke=BLUE, fill="white",
        sw=2, rx=8, dash=False
    ):
        self.s.append(
            f'<rect x="{x}" y="{y}" width="{w}" height="{h}" '
            f'rx="{rx}" stroke="{stroke}" fill="{fill}" '
            f'stroke-width="{sw}"'
            + (' stroke-dasharray="10 7"' if dash else "")
            + "/>"
        )

    def line(
        self, x, y, xx, yy, color=INK, sw=2,
        arrow=False, dash=False
    ):
        self.s.append(
            f'<path d="M{x},{y} L{xx},{yy}" stroke="{color}" '
            f'stroke-width="{sw}" fill="none"'
            + (' marker-end="url(#arrow)"' if arrow else "")
            + (' stroke-dasharray="7 5"' if dash else "")
            + "/>"
        )

    def dot(self, x, y, r=9, color=BLUE):
        self.s.append(
            f'<circle cx="{x}" cy="{y}" r="{r}" fill="{color}" '
            'stroke="white" stroke-width="2"/>'
        )

    def grid(self, x, y, c=45, labels=None, links=()):
        for i in range(4):
            xx = x + (i % 2) * c
            yy = y + (i // 2) * c
            self.rect(xx, yy, c, c, GRAY, "white", 1.5, 0)
            if labels:
                self.text(
                    xx + c / 2, yy + c / 2 + 7,
                    str(labels[i]), 22, "middle", True
                )

        p = [
            (
                x + c / 2 + (i % 2) * c,
                y + c / 2 + (i // 2) * c
            )
            for i in range(4)
        ]

        for a, b in links:
            self.line(*p[a], *p[b], GREEN, 4)

        if not labels:
            for xx, yy in p:
                self.dot(xx, yy, 5)

    def graph(self, x, y, c=100):
        p = [
            (x, y),
            (x + c, y),
            (x, y + c),
            (x + c, y + c),
        ]
        for a, b in [
            (0, 1), (0, 2), (1, 3),
            (2, 3), (0, 3), (1, 2)
        ]:
            self.line(*p[a], *p[b], INK, 2)

        for xx, yy in p:
            self.dot(xx, yy, 10)

    def box(
        self, x, y, w, h, t,
        color=BLUE, fill="#F0F6FB", size=20
    ):
        self.rect(x, y, w, h, color, fill)
        self.text(
            x + w / 2, y + h / 2 + 7,
            t, size, "middle", True
        )

    def finish(self):
        (OUT / (self.name + ".svg")).write_text(
            "\n".join(self.s + ["</svg>"]),
            encoding="utf-8",
        )
        return list(dict.fromkeys(self.labels))


alltext = {}

# ============================================================
# Figure 1: Overall architecture
# ============================================================

f = Figure("figure_1_architecture")
f.text(30, 35, "Cell segmentation pipeline", 27, bold=True)

rows = [
    ("Input image", "standard"),
    ("Input adaptation", "standard"),
    ("Appearance-conditioned normalization", "prior"),
    ("Stain-conditioned modulation", "prior"),
    ("Hiera encoder + U-shaped decoder", "prior"),
    ("Group feedback", "ours"),
    ("Semantic / boundary heads", "standard"),
    ("Fixed-parameter watershed → instances", "standard"),
    ("Identity-preserving evaluation", "ours"),
    ("Source-grouped statistics", "ours"),
]
ys = [60, 115, 170, 225, 280, 345, 425, 480, 535, 590]

for i, ((t, tag), y) in enumerate(zip(rows, ys)):
    color = {
        "standard": GRAY,
        "prior": BLUE,
        "ours": GREEN,
    }[tag]
    fill = {
        "standard": "#F3F4F5",
        "prior": "#EDF4FA",
        "ours": "#EDF6F0",
    }[tag]

    h = 60 if i == 5 else 39
    f.rect(
        480, y, 620, h, color, fill,
        4 if i == 5 else 2
    )
    f.text(790, y + h / 2 + 6, t, 21, "middle", True)
    f.text(
        1118, y + h / 2 + 6,
        tag, 18, color=color, bold=True
    )
    if i < 9:
        f.line(790, y + h, 790, ys[i + 1] - 5, arrow=True)

# Symbolic input cells.
f.rect(40, 66, 90, 64, GRAY, rx=0)
for x, y, r in [(62, 85, 10), (100, 87, 13), (80, 113, 9)]:
    f.dot(x, y, r, GRAY)

f.text(150, 91, "Single entry; no stain split", 18)
f.text(40, 158, "Float conversion; 1 → 3 channels", 18)
f.text(40, 184, "Preserve 16-bit precision", 18)

for i in range(3):
    f.rect(
        48 + i * 22, 203, 17, 35,
        GRAY, "#EDF4FA", 1, 0
    )

f.text(40, 278, "Image statistics → scale and shift", 18)
f.text(40, 304, "No stain labels", 18)
f.text(40, 352, "Classifier → embedding", 18)
f.text(40, 378, "→ decoder modulation", 18)
f.text(40, 427, "Full fine-tuning", 18)

# Small U-shaped schematic.
for i, h in enumerate([66, 45, 25, 45, 66]):
    f.rect(
        45 + i * 55, 465 + 66 - h,
        32, h, BLUE, "#EDF4FA", 2, 1
    )

f.rect(1210, 180, 355, 360, GREEN, "white", 3)
f.text(
    1387, 214, "Group feedback",
    24, "middle", True, GREEN
)
f.grid(1240, 237, 37, links=[(0, 1), (2, 3)])
f.line(1320, 274, 1380, 274, arrow=True)
f.grid(1410, 237, 37, links=[(0, 1), (2, 3)])

f.text(
    1387, 346, "2×2 windows → 15 partitions",
    19, "middle", True
)
f.text(
    1387, 391, "Within-group feature averaging",
    18, "middle"
)
f.text(1387, 436, "Re-prediction", 20, "middle", True)
f.text(
    1387, 481, "Overlapping-window consistency",
    18, "middle"
)
f.line(1183, 375, 1208, 375, GREEN, 3)

for x, t, c in [
    (40, "standard: standard component", GRAY),
    (555, "prior: prior component", BLUE),
    (1060, "ours: this work", GREEN),
]:
    f.rect(x, 663, 18, 18, c, "white", 3, 2)
    f.text(x + 30, 679, t, 18)

alltext[f.name] = f.finish()

# ============================================================
# Figure 2: Joint partitions and compatible edge marginals
# ============================================================

f = Figure("figure_2_joint_partitions")
f.line(465, 35, 465, 665, "#D0D5DA")
f.line(975, 35, 975, 665, "#D0D5DA")

# Panel (a).
f.text(30, 44, "(a) Joint partitions", 25, bold=True)
f.grid(135, 87, 85, ["0", "1", "2", "3"])
f.graph(150, 315, 140)
f.text(220, 506, "K4: all 6 pairs", 23, "middle", True)
f.text(220, 544, "4 edges + 2 diagonals", 21, "middle")
f.text(
    220, 611, "B4 = 15 set partitions",
    25, "middle", True
)

# Panel (b).
f.text(495, 44, "(b) Partition probabilities", 25, bold=True)
steps = [
    "Four cell features",
    "MLP",
    "15 logits",
    "softmax",
    "P(π): valid set partitions",
    "Marginalization",
    "q_ij",
]

for i, t in enumerate(steps):
    y = 87 + i * 72
    f.box(525, y, 390, 46, t)
    if i < 6:
        f.line(720, y + 46, 720, y + 67, arrow=True)

f.text(
    720, 598, "Globally compatible marginals",
    22, "middle", True
)
f.text(
    720, 630, "Separate edge thresholding:",
    20, "middle"
)
f.text(
    720, 660, "transitivity is not guaranteed",
    20, "middle", True
)

# Panel (c).
f.text(1005, 44, "(c) Window interpretation", 25, bold=True)
f.rect(1005, 83, 560, 267, RED, "white", 3)
f.text(
    1285, 119, "Incorrect: 4 edges only",
    24, "middle", True, RED
)

for i, links in enumerate([
    [],
    [(0, 3)],
    [(1, 2)],
    [(0, 3), (1, 2)],
]):
    f.grid(1030 + i * 132, 155, 50, links=links)

f.text(
    1285, 298, "Diagonal-only merges are invisible",
    21, "middle"
)
f.text(
    1285, 329, "3 such partitions vs. all separate",
    19, "middle"
)

f.rect(1005, 378, 560, 260, GREEN, "white", 3)
f.text(
    1285, 417, "Correct: K4",
    25, "middle", True, GREEN
)
f.graph(1050, 466, 108)
f.text(
    1360, 508, "15 classes; all 6 pairs",
    22, "middle", True
)
f.text(
    1360, 554, "No additional parameters",
    20, "middle"
)

alltext[f.name] = f.finish()

# ============================================================
# Figure 3: Two-pass feedback and overlap consistency
# ============================================================

f = Figure("figure_3_feedback_consistency")
f.line(495, 30, 495, 671, "#D0D5DA")
f.line(1060, 30, 1060, 671, "#D0D5DA")

# Panel (a).
f.text(25, 42, "(a) Two-pass refinement", 24, bold=True)

for i, t in enumerate([
    "Features F",
    "Pass 1: 15-class distribution",
    "Within-group feature averaging",
    "Updated features",
    "Pass 2: final prediction",
]):
    y = 80 + i * 104
    f.box(
        30, y, 430, 61, t,
        GREEN if i == 2 else BLUE,
        size=21
    )
    if i < 4:
        f.line(245, y + 61, 245, y + 97, arrow=True)

f.text(
    245, 626, "Pass 1 provides a regrouping plan",
    21, "middle"
)

# Panel (b): illustrative inconsistent pairwise decisions.
f.text(
    525, 42, "(b) Pairwise inconsistency example",
    23, bold=True
)

for i in range(3):
    f.box(535 + i * 176, 115, 125, 77, str(i + 1), size=30)

f.line(660, 150, 704, 150, GREEN, 3)
f.line(836, 150, 880, 150, GREEN, 3)
f.text(682, 132, "same", 16, "middle")
f.text(858, 132, "same", 16, "middle")

f.line(598, 201, 598, 242, GRAY, dash=True)
f.line(598, 242, 950, 242, GRAY, dash=True)
f.line(950, 242, 950, 201, GRAY, dash=True)
f.text(775, 272, "different", 20, "middle")

# S_1 = {1, 2}, S_2 = {1, 2, 3}, S_3 = {2, 3}.
# These are illustrative pairwise neighborhoods, not a partition.
for i, t in enumerate([
    "mean(1,2)",
    "mean(1,2,3)",
    "mean(2,3)",
]):
    x = 514 + i * 179
    f.line(x + 81, 288, x + 81, 340, arrow=True)
    f.box(x, 355, 166, 57, t, size=20)

f.text(
    775, 445, "Average: F′_i = (1/|S_i|) Σ_{j∈S_i} F_j",
    20, "middle"
)
f.text(
    775, 472, "Shared feature 2 mixes into both endpoints",
    19, "middle"
)
f.text(
    775, 493, "Pass 2 reassesses the updated features",
    20, "middle"
)
f.text(
    775, 562, "Illustrative pairwise decisions;",
    21, "middle", True
)
f.text(
    775, 592, "not a valid partition",
    21, "middle", True
)
f.text(
    775, 635, "Correction is not guaranteed",
    19, "middle"
)

# Panel (c).
f.text(1085, 42, "(c) Overlapping windows", 24, bold=True)

for r in range(2):
    for c in range(3):
        f.rect(
            1140 + c * 106, 117 + r * 106,
            106, 106, GRAY,
            "#EDF4FA" if c == 1 else "white",
            1.5, 0
        )

f.rect(1135, 112, 222, 222, BLUE, "none", 4, 0)
f.rect(1240, 107, 222, 232, GREEN, "none", 4, 0, True)
f.dot(1299, 170, 8, INK)
f.dot(1299, 276, 8, INK)
f.line(1299, 178, 1299, 267, INK, 3)

f.text(
    1295, 377, "Two shared cells",
    22, "middle", True
)
f.text(
    1295, 416, "Horizontally adjacent 2×2 windows",
    20, "middle"
)
f.text(
    1295, 470, "Ground-truth consistency check",
    22, "middle", True
)
f.text(
    1295, 513, "Scope: 200 images",
    24, "middle", True
)
f.text(
    1295, 555, "Check the relation of the two shared cells",
    19, "middle"
)
f.text(
    1295, 627, "Prediction disagreement → consistency loss",
    19, "middle"
)

alltext[f.name] = f.finish()

# Export the exact figure labels for inspection.
(OUT / "text_inventory.json").write_text(
    json.dumps(alltext, ensure_ascii=False, indent=2),
    encoding="utf-8",
)

md = [
    "# Figure text inventory",
    "All labels below are extracted from the same calls "
    "that write the SVG text. Repeated labels are listed once.",
]
for name, labels in alltext.items():
    md += ["", "## " + name, ""]
    md += ["- " + t for t in labels]

(OUT / "text_inventory.md").write_text(
    "\n".join(md),
    encoding="utf-8",
)

print("Created three SVG figures and exact text inventories in", OUT.resolve())
