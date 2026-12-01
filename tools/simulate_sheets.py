"""Fake board photos of the symbol sheets, for rehearsing Task 2 without the board.

  python -m tools.simulate_sheets                     # data/sim/sheets/<name>.png, all 54 names
  python -m tools.simulate_sheets --names A1_1,B2_3   # only these
  python -m tools.crop_sheet --photos data/sim/sheets --out data/sim/crops_real --debug

Each page of sheets/sheets.pdf is rendered, the requested block is cut out around its four
corner squares (the other block of the page counts as covered by a blank sheet), and it is
put through the fake camera of tools.make_test_lines: the frame shows the page
config.PIXEL_ASPECT times taller than it is, with uneven light, blur and noise, a small
shift and a small turn. The capitals come out about 18 to 21 pixels tall, as at the sheet
position of the tasks guide.

The photos go to data/sim/, never to data/sheets/: crops of fake photos must not be
trained on as if they were real. Rendering needs PyMuPDF (pip install pymupdf) or
pdftoppm (Poppler).
"""
from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import config
from tools.crop_sheet import load_layout
from tools.make_test_lines import fake_photo

SHEETS_PDF = Path(config.ROOT) / "sheets" / "sheets.pdf"
SIM_DIR = Path(config.DATA_DIR) / "sim"
RENDER_PX_PER_CM = 60.0             # well above the camera's ~10 px/cm, so the fake camera averages
MARGIN_CM = 0.8                     # white paper kept around the corner squares


def render_pages(pdf: Path, px_per_cm: float) -> list[np.ndarray]:
    """Every page of the PDF as a grayscale image (ink dark)."""
    dpi = px_per_cm * 2.54
    try:
        import pymupdf as fitz                                  # PyMuPDF
    except ImportError:
        fitz = None
    if fitz is not None:
        pages = []
        with fitz.open(str(pdf)) as doc:
            for page in doc:
                pix = page.get_pixmap(dpi=int(round(dpi)), colorspace=fitz.csGRAY, alpha=False)
                pages.append(np.frombuffer(pix.samples, np.uint8).reshape(pix.height, pix.width).copy())
        return pages
    if shutil.which("pdftoppm") is None:
        raise RuntimeError("rendering the sheets needs PyMuPDF (pip install pymupdf) or pdftoppm (Poppler)")
    with tempfile.TemporaryDirectory() as tmp:
        subprocess.run(["pdftoppm", "-r", str(int(round(dpi))), "-gray", "-png", str(pdf), f"{tmp}/p"], check=True)
        files = sorted(Path(tmp).glob("p-*.png"), key=lambda p: int(p.stem.split("-")[-1]))
        return [cv2.imread(str(f), cv2.IMREAD_GRAYSCALE) for f in files]


def corner_squares(page: np.ndarray, layout: dict, px_per_cm: float) -> list[tuple[float, float, float, float]]:
    """Bounding boxes (x0, y0, x1, y1) of the corner squares on a rendered page, top to bottom."""
    ink = (page < 128).astype(np.uint8)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(ink, connectivity=8)
    side = layout["mark_cm"] * px_per_cm
    out = []
    for i in range(1, n):
        x, y, w, h, area = (int(v) for v in stats[i])
        if not (0.8 * side <= w <= 1.25 * side and 0.8 * side <= h <= 1.25 * side):
            continue
        mask = (labels[y:y + h, x:x + w] == i).astype(np.uint8)
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        filled = np.zeros_like(mask)
        cv2.drawContours(filled, contours, -1, 1, thickness=-1)
        if filled.sum() >= 0.9 * w * h:                         # a square, solid or hollow
            out.append((x, y, x + w, y + h))
    return sorted(out, key=lambda b: (b[1], b[0]))


def block_images(layout: dict, pdf: Path = SHEETS_PDF, px_per_cm: float = RENDER_PX_PER_CM) -> dict:
    """Block id -> image of that block alone (its corner squares plus a white margin), ink dark."""
    ids = [b["id"] for b in layout["blocks"]]
    pages = render_pages(pdf, px_per_cm)
    if len(pages) * 2 < len(ids):
        raise RuntimeError(f"{pdf} has {len(pages)} pages, the layout needs {-(-len(ids) // 2)}")
    m = int(MARGIN_CM * px_per_cm)
    out = {}
    for p, page in enumerate(pages):
        marks = corner_squares(page, layout, px_per_cm)
        on_page = ids[2 * p:2 * p + 2]
        if len(marks) != 4 * len(on_page):
            raise RuntimeError(f"page {p + 1}: found {len(marks)} corner squares, expected {4 * len(on_page)}")
        for k, bid in enumerate(on_page):
            group = marks[4 * k:4 * k + 4]                      # sorted by y: the upper block's four first
            x0 = min(b[0] for b in group) - m
            y0 = min(b[1] for b in group) - m
            x1 = max(b[2] for b in group) + m
            y1 = max(b[3] for b in group) + m
            canvas = np.full((y1 - y0, x1 - x0), 255, np.uint8)
            sx0, sy0 = max(0, x0), max(0, y0)
            sx1, sy1 = min(page.shape[1], x1), min(page.shape[0], y1)
            canvas[sy0 - y0:sy1 - y0, sx0 - x0:sx1 - x0] = page[sy0:sy1, sx0:sx1]
            out[bid] = canvas
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=SIM_DIR / "sheets")
    ap.add_argument("--names", help="comma-separated photo names (default: sheets/photo_names.txt)")
    ap.add_argument("--px-per-cm", type=float, nargs=2, default=(9.3, 10.0), metavar=("LOW", "HIGH"),
                    help="scale across the frame, drawn at random per photo (the block must fit the view)")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)
    if args.out.resolve() == Path(config.SHEETS_DIR).resolve():
        ap.error("fake photos must not go to data/sheets, where the real photos are kept")
    layout = load_layout()
    if args.names:
        names = [n.strip() for n in args.names.split(",") if n.strip()]
    else:
        names = [n.strip() for n in (Path(config.ROOT) / "sheets" / "photo_names.txt").read_text().splitlines()
                 if n.strip() and not n.startswith("#")]
    blocks = block_images(layout)
    rng = np.random.default_rng(args.seed)
    args.out.mkdir(parents=True, exist_ok=True)
    for name in names:
        img = blocks.get(name.split("_")[0])
        if img is None:
            print(f"{name}: no such block in sheets/layout.json")
            continue
        photo = fake_photo(img, rng.uniform(*args.px_per_cm), rng, RENDER_PX_PER_CM)
        cv2.imwrite(str(args.out / f"{name}.png"), photo)
    print(f"{len(names)} fake sheet photos -> {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
