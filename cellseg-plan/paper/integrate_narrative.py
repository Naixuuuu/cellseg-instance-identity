"""Splice narrative_v1.tex into main.tex (Introduction / Discussion / Conclusion).

Two objects must survive untouched:
  * the figure* environment containing \\label{fig:loop} (currently between the
    Introduction and Related Work) -- it is re-inserted at the end of the new
    Introduction;
  * \\subsection{Pre-registered discard conditions} (D1--D5) -- the replacement
    of the Discussion stops right before it.
"""
from __future__ import annotations

import pathlib
import re
import shutil

ROOT = pathlib.Path(__file__).resolve().parent
MAIN = ROOT / "main.tex"
NARR = ROOT / "narrative_v1.tex"

M_INTRO = "% ==== REPLACE: Introduction ===="
M_DISC = "% ==== REPLACE: Discussion ===="
M_CONC = "% ==== REPLACE: Conclusion ===="


def block(text: str, start_marker: str, end_marker: str | None) -> str:
    i = text.index(start_marker) + len(start_marker)
    j = text.index(end_marker) if end_marker else len(text)
    return text[i:j].strip() + "\n"


def main() -> None:
    main_tex = MAIN.read_text(encoding="utf-8")
    narr = NARR.read_text(encoding="utf-8")

    intro = block(narr, M_INTRO, M_DISC)
    disc = block(narr, M_DISC, M_CONC)
    conc = block(narr, M_CONC, None)

    # --- the fig:loop figure block that must survive -----------------------
    figs = re.findall(r"\\begin\{figure\*\}\[t\].*?\\end\{figure\*\}", main_tex, re.S)
    loop_figs = [f for f in figs if "fig:loop" in f]
    if len(loop_figs) != 1:
        raise SystemExit("expected exactly one fig:loop figure*, found %d" % len(loop_figs))
    fig_block = loop_figs[0]

    # --- Introduction (replace text, keep the figure at its end) -----------
    i = main_tex.index(r"\section{Introduction}")
    j = main_tex.index(r"\section{Related Work}")
    out = main_tex[:i] + intro.rstrip() + "\n\n" + fig_block + "\n\n" + main_tex[j:]

    # --- Discussion (stop before the pre-registered conditions) ------------
    i = out.index(r"\section{Discussion}")
    j = out.index(r"\subsection{Pre-registered discard conditions}")
    out = out[:i] + disc.rstrip() + "\n\n" + out[j:]

    # --- Conclusion --------------------------------------------------------
    i = out.index(r"\section{Conclusion}")
    j = out.index(r"\bibliographystyle")
    out = out[:i] + conc.rstrip() + "\n\n" + out[j:]

    stamp = __import__("datetime").datetime.now().strftime("%Y%m%d-%H%M%S")
    shutil.copy2(MAIN, MAIN.with_name("main.tex.bak-%s" % stamp))
    MAIN.write_text(out, encoding="utf-8")
    print("wrote main.tex (%d -> %d chars); backup main.tex.bak-%s"
          % (len(main_tex), len(out), stamp))


if __name__ == "__main__":
    main()
