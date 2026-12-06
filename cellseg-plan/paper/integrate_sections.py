"""Splice the agent-written section fragments into main.tex.

- Section 2  <- related_work_v2.tex
- Sections 3+4 <- audit_sections_v2.tex
- bibliography line -> {refs,refs_related_work}

A timestamped backup of main.tex is written next to it before any change.
Idempotent enough for one use: it fails loudly if a marker is missing.
"""
from __future__ import annotations

import datetime as _dt
import pathlib
import shutil

ROOT = pathlib.Path(__file__).resolve().parent
MAIN = ROOT / "main.tex"


def strip_comment_header(text: str) -> str:
    """Drop the leading comment/blank block so the fragment starts at \\section."""
    lines = text.splitlines()
    for i, line in enumerate(lines):
        if line.startswith("\\section"):
            return "\n".join(lines[i:])
    raise ValueError("no \\section found in fragment")


def splice(text: str, start: str, end: str, new: str) -> str:
    i = text.index(start)
    j = text.index(end, i)
    return text[:i] + new.rstrip() + "\n\n" + text[j:]


def main() -> None:
    original = MAIN.read_text(encoding="utf-8")
    stamp = _dt.datetime.now().strftime("%Y%m%d-%H%M%S")
    backup = MAIN.with_name("main.tex.bak-%s" % stamp)
    shutil.copy2(MAIN, backup)

    rw = strip_comment_header((ROOT / "related_work_v2.tex").read_text(encoding="utf-8"))
    au = strip_comment_header((ROOT / "audit_sections_v2.tex").read_text(encoding="utf-8"))

    out = splice(original,
                 r"\section{Related Work}",
                 r"\section{Audit of the Ground-Truth Path}",
                 rw)
    out = splice(out,
                 r"\section{Audit of the Ground-Truth Path}",
                 r"\section{Method: Local Joint Partitioning}",
                 au)

    old_bib = r"\bibliography{refs}"
    new_bib = r"\bibliography{refs,refs_related_work}"
    if old_bib not in out:
        raise SystemExit("bibliography line not found")
    out = out.replace(old_bib, new_bib, 1)

    MAIN.write_text(out, encoding="utf-8")
    print("backup  ->", backup.name)
    print("main.tex:", len(original), "->", len(out), "chars")


if __name__ == "__main__":
    main()
