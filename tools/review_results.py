"""Side-by-side review of an evaluation: each photo next to the expected and predicted LaTeX.

  python -m tools.review_results                              # latest results/eval_*.csv
  python -m tools.review_results --only-wrong                 # just the misses
  python -m tools.review_results --images test_set/synthetic  # where the photos are
  python -m tools.review_results --plain                      # photos without symbol boxes

Writes results/review_<name>.pdf: one row per test line with the photo (by
default with the model's boxes drawn on it: green sure, red unsure, blue
fraction bar), the expected line typeset, the predicted line typeset, and both
as raw LaTeX. Misses are marked in orange. Needs pdflatex.
"""
from __future__ import annotations

import argparse
import csv
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import cv2

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import config

PREAMBLE = r"""\documentclass[10pt]{article}
\usepackage[T1]{fontenc}
\usepackage{lmodern}
\usepackage{amsmath,amssymb}
\usepackage{graphicx}
\usepackage{xcolor}
\usepackage[letterpaper,margin=1.5cm]{geometry}
\definecolor{miss}{HTML}{C8641E}
\definecolor{hit}{HTML}{2E7D32}
\setlength{\parindent}{0pt}
\pagestyle{empty}
\begin{document}
"""


def verb(s: str) -> str:
    """Raw LaTeX shown as code, with a delimiter the string does not use."""
    for d in "|!+@#=;:":
        if d not in s:
            return r"\verb" + d + s + d
    return r"\texttt{(code not shown)}"


def typeset(latex: str, mode: str, compiles: str) -> str:
    if not latex:
        return r"\textit{(nothing)}"
    if compiles.strip().lower() == "false":
        return r"\textit{(does not compile)}"
    if mode == "math":
        return r"$\displaystyle " + latex + "$"
    return latex


def latest_results() -> Path | None:
    files = sorted(Path(config.RESULTS_DIR).glob("eval_*.csv"), key=lambda p: p.stat().st_mtime)
    return files[-1] if files else None


def find_photo(line_id: str, dirs) -> Path | None:
    for d in dirs:
        p = Path(d) / f"{line_id}.png"
        if p.exists():
            return p
    return None


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", type=Path, help="an eval_*.csv (default: the newest)")
    ap.add_argument("--images", type=Path, action="append",
                    help="photo folder (default: test_set/images, then test_set/synthetic)")
    ap.add_argument("--only-wrong", action="store_true")
    ap.add_argument("--plain", action="store_true", help="photos without the model's boxes")
    ap.add_argument("--model", default=config.MODEL_NAME)
    args = ap.parse_args(argv)

    results = args.results or latest_results()
    if results is None or not results.exists():
        print("no results file: run python -m tools.eval_pipeline first")
        return 1
    with open(results, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if args.only_wrong:
        rows = [r for r in rows if r["exact"] != "True"]
    if not rows:
        print("nothing to show")
        return 0
    dirs = args.images or [Path(config.TEST_SET_DIR) / "images", Path(config.TEST_SET_DIR) / "synthetic"]

    clf = None
    if not args.plain:
        from pipeline.classify import Classifier
        clf = Classifier.load(args.model)

    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        body = [PREAMBLE, r"{\Large\bfseries Test lines: photo vs.\ output}\par\smallskip",
                r"{\small %s \quad %d lines\quad orange = miss}\par\bigskip" % (verb(results.name), len(rows))]
        for r in rows:
            photo = find_photo(r["id"], dirs)
            if photo is None:
                img_tex = r"\fbox{\parbox[c][2.2cm][c]{5.6cm}{\centering no photo}}"
            else:
                out = tmp / f"{r['id']}.png"
                if clf is not None:
                    from pipeline.preprocess import orient
                    from pipeline.recognize import draw_result, recognize
                    gray = cv2.imread(str(photo), cv2.IMREAD_GRAYSCALE)
                    res = recognize(gray, clf, mode=r["mode"])
                    vis = draw_result(orient(gray), res, zoom=3)
                    if res.symbols:                       # crop to the line, so the boxes are readable
                        pad = int(res.scale * 3 * 0.8)
                        y0 = max(0, min(sy.box.y0 for sy in res.symbols) * 3 - pad)
                        y1 = min(vis.shape[0], max(sy.box.y1 for sy in res.symbols) * 3 + pad)
                        x0 = max(0, min(sy.box.x0 for sy in res.symbols) * 3 - pad)
                        x1 = min(vis.shape[1], max(sy.box.x1 for sy in res.symbols) * 3 + pad)
                        vis = vis[y0:y1, x0:x1]
                    cv2.imwrite(str(out), vis)
                else:
                    shutil.copy(photo, out)
                img_tex = r"\includegraphics[width=5.6cm]{%s}" % out.name
            ok = r["exact"] == "True"
            mark = r"\textcolor{hit}{\textbf{ok}}" if ok else r"\textcolor{miss}{\textbf{miss}}"
            body.append(
                r"\noindent\begin{minipage}[c]{5.8cm}%s\end{minipage}\hfill"
                r"\begin{minipage}[c]{11.6cm}"
                r"{\small\bfseries %s} \quad %s \quad {\small %s, %s mode}\par\smallskip"
                r"{\small expected:}\quad %s\par\smallskip"
                r"{\small output:}\quad {\color{%s}%s}\par\smallskip"
                r"{\footnotesize %s\par %s}"
                r"\end{minipage}\par\medskip\hrule\medskip"
                % (img_tex, r["id"], mark, r["category"], r["mode"],
                   typeset(r["latex"], r["mode"], "true"),
                   "black" if ok else "miss",
                   typeset(r["predicted"], r.get("pred_mode", r["mode"]), r.get("compiles", "")),
                   verb(r["latex"]), verb(r["predicted"] or " "))
            )
        body.append(r"\end{document}")
        (tmp / "review.tex").write_text("\n".join(body), encoding="utf-8")
        p = subprocess.run([config.PDFLATEX, "-interaction=nonstopmode", "review.tex"],
                           cwd=tmp, capture_output=True, text=True, errors="replace")
        pdf = tmp / "review.pdf"
        if not pdf.exists():
            print("pdflatex failed:\n" + p.stdout[-1500:])
            return 1
        suffix = "_wrong" if args.only_wrong else ""
        dest = Path(config.RESULTS_DIR) / f"review_{results.stem.replace('eval_', '')}{suffix}.pdf"
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(pdf, dest)
    print(f"review: {dest}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
