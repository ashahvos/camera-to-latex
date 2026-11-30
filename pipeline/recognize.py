"""One photo of one printed line -> LaTeX. Used by the app and the evaluation."""
from __future__ import annotations

import time

import numpy as np

import config
from .classify import HEIGHT_RATIO, Classifier, apply_predictions, refine_scale
from .layout import layout_line
from .preprocess import binarize, is_camera_frame, normalize_crop, orient, to_gray
from .segment import build_symbols, estimate_scale, mark_fraction_bars, merge_parts, segment
from .symbols import load_symbols
from .types import Blob, Box, LineResult, Symbol


def _classify(symbols, scale, classifier):
    syms = [s for s in symbols if s.kind == "symbol"]
    for s in syms:
        s.crop = normalize_crop(s.mask, scale)
    if syms:
        probs = classifier.predict(np.stack([s.crop for s in syms]))
        apply_predictions(syms, probs, classifier.classes)


def _new_symbol(mask: np.ndarray, x0: int, y0: int, scale: float, probs, classes):
    ys, xs = np.nonzero(mask)
    mask = mask[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    box = Box(x0 + int(xs.min()), y0 + int(ys.min()), x0 + int(xs.max()) + 1, y0 + int(ys.max()) + 1)
    s = Symbol(box=box, mask=mask, crop=normalize_crop(mask, scale))
    apply_predictions([s], probs[None], classes)
    return s


def repair(symbols, scale: float, classifier):
    """Second chances for uncertain symbols, decided by the classifier itself.

    At about 24 px per capital, thin strokes can break (n -> two stems) and
    letters 1 px apart can touch (rn). Two pieces side by side that are both
    uncertain are joined if the joined shape is recognised confidently; so are
    two pieces of which one lies mostly inside the other's box (an italic y
    whose two strokes came apart), whatever was made of each alone; a wide
    uncertain blob is cut at its thinnest column if both halves are confident.
    """
    classes = classifier.classes
    syms = sorted([s for s in symbols if s.kind == "symbol"], key=lambda s: s.box.x0)
    others = [s for s in symbols if s.kind != "symbol"]
    need = config.REPAIR_CONF

    # join pairs: a piece and the next one beside it (a numerator's pieces are not parted by
    # the denominator below them, which comes between the two when sorted from left to right)
    i = 0
    while i < len(syms):
        a, joined = syms[i], None
        for j in range(i + 1, len(syms)):
            b = syms[j]
            if b.box.x0 - a.box.x1 > 0.15 * scale:
                break                                   # sorted by left edge: nothing nearer follows
            box = a.box.union(b.box)
            if box.w > 1.5 * scale or box.h > 1.6 * scale:
                continue
            beside = a.box.y_overlap(b.box) >= 0.5 * min(a.box.h, b.box.h)
            unsure = max(a.conf, b.conf) < config.CONF_MIN and beside
            shared = a.box.x_overlap(b.box) * a.box.y_overlap(b.box)
            nested = shared >= 0.6 * min(a.box.w * a.box.h, b.box.w * b.box.h) and "sqrt" not in (a.cls, b.cls)
            if not (unsure or nested):
                continue
            mask = np.zeros((box.h, box.w), bool)
            for s in (a, b):
                mask[s.box.y0 - box.y0:s.box.y1 - box.y0, s.box.x0 - box.x0:s.box.x1 - box.x0] |= s.mask
            p = classifier.predict(normalize_crop(mask, scale)[None])[0]
            if p.max() >= need and p.max() > (min(a.conf, b.conf) - 1e-6 if nested else max(a.conf, b.conf)):
                joined = (j, _new_symbol(mask, box.x0, box.y0, scale, p, classes))
                break
        if joined is not None:
            del syms[joined[0]]
            syms[i] = joined[1]
            continue                                    # the joined symbol may take a third piece
        i += 1

    # cut wide blobs
    out = []
    for s in syms:
        w = s.box.w
        if s.conf >= config.CONF_MIN or w < 0.6 * scale or w < 0.5 * s.box.h:
            out.append(s)
            continue
        cols = s.mask.sum(axis=0)
        cuts = sorted(range(max(1, int(0.2 * w)), min(w - 1, int(0.8 * w) + 1)), key=lambda c: cols[c])[:3]
        best = None
        for c in cuts:
            left, right = s.mask[:, :c], s.mask[:, c + 1:]
            if left.sum() < 2 * config.MIN_BLOB_AREA or right.sum() < 2 * config.MIN_BLOB_AREA:
                continue
            pl, pr = classifier.predict(np.stack([normalize_crop(_trim(left), scale),
                                                  normalize_crop(_trim(right), scale)]))
            score = min(pl.max(), pr.max())
            if score >= need and score > s.conf + 0.1 and (best is None or score > best[0]):
                best = (score, c, pl, pr)
        if best is None:
            out.append(s)
            continue
        _, c, pl, pr = best
        out.append(_new_symbol(s.mask[:, :c], s.box.x0, s.box.y0, scale, pl, classes))
        out.append(_new_symbol(s.mask[:, c + 1:], s.box.x0 + c + 1, s.box.y0, scale, pr, classes))
    return sorted(out + others, key=lambda s: s.box.x0)


def split_roots(symbols, scale: float, classifier):
    """Take a radical and what stands under its bar apart again.

    On a short line the radical itself sets the first guess of the line scale, which then
    comes out about half too large. The letters under the bar then count as small pieces
    inside a bigger symbol (like the rings of %) and are glued to the radical, and the whole
    is read as one wrong symbol. If the biggest piece of a symbol, taken alone, is clearly a
    radical, the pieces are separated and grouped again with a scale taken from the radical.
    Returns (symbols, heights of the radicals that were taken apart).
    """
    import cv2
    out, roots = [], []
    for s in symbols:
        n = 0
        if s.kind == "symbol":
            n, labels, stats, _ = cv2.connectedComponentsWithStats(s.mask.astype(np.uint8), connectivity=8)
        if n < 3:                                           # background and one piece: nothing to take apart
            out.append(s)
            continue
        big = max(range(1, n), key=lambda k: int(stats[k, 2]) * int(stats[k, 3]))
        x, y, w, h = (int(v) for v in stats[big, :4])
        if w < 0.8 * s.box.w or h < 0.8 * s.box.h:          # the biggest piece must span the symbol, as a radical does
            out.append(s)
            continue
        p = classifier.predict(normalize_crop(labels[y:y + h, x:x + w] == big, scale)[None])[0]
        k = int(np.argmax(p))
        if classifier.classes[k] != "sqrt" or p[k] < config.REPAIR_CONF:
            out.append(s)
            continue
        blobs = [Blob(Box(int(stats[i, 0]), int(stats[i, 1]), int(stats[i, 0] + stats[i, 2]),
                          int(stats[i, 1] + stats[i, 3])), int(stats[i, 4]), [i])
                 for i in range(1, n) if i != big and stats[i, 4] >= config.MIN_BLOB_AREA]
        inner = min(scale, h / HEIGHT_RATIO["tall"], estimate_scale(blobs) if blobs else scale)
        mark_fraction_bars(blobs, inner)
        groups = merge_parts(blobs, inner) + [[Blob(Box(x, y, x + w, y + h), int(stats[big, 4]), [big])]]
        parts = build_symbols(labels, groups)
        for t in parts:
            t.box = Box(t.box.x0 + s.box.x0, t.box.y0 + s.box.y0, t.box.x1 + s.box.x0, t.box.y1 + s.box.y0)
        _classify(parts, inner, classifier)
        out.extend(parts)
        roots.append(h)
    return sorted(out, key=lambda s: s.box.x0), roots


def full_detail(gray: np.ndarray):
    """The frame with every row the camera delivered, binarized, and how much larger it is.

    orient() flattens a frame to true proportions and so gives away half of its rows. Widening
    it instead keeps them. The widened frame is only used for a second look at single symbols
    (split_touching). Returns (None, 1.0) when there is nothing to gain: the image is not a
    frame from the board, the camera's pixels are square, or a region of interest is set.
    """
    if config.ROI or not is_camera_frame(gray) or config.PIXEL_ASPECT < 1.5:
        return None, 1.0
    wide = orient(gray, keep="height")
    k = wide.shape[0] / float(orient(gray).shape[0])
    return binarize(wide), k


def split_touching(symbols, scale: float, classifier, wide: np.ndarray, k: float):
    """Separate two symbols that touch one above the other, such as a letter and its exponent.

    After flattening, a gap of one or two of the camera's rows between an exponent and its
    base closes, and the pair is cut as one symbol and read as something else (c with its
    exponent 2 looks like &). In the frame's full detail the gap is still there. A symbol
    that is one piece of ink here but falls into pieces there, lying one above the other,
    is replaced by those pieces if the classifier recognises every one of them.
    """
    import cv2
    out, n_split = [], 0
    pad = 2
    for s in symbols:
        pieces = None
        if s.kind == "symbol" and cv2.connectedComponents(s.mask.astype(np.uint8), connectivity=8)[0] == 2:
            x0, y0 = max(0, int(k * s.box.x0) - pad), max(0, int(k * s.box.y0) - pad)
            x1, y1 = int(np.ceil(k * s.box.x1)) + pad, int(np.ceil(k * s.box.y1)) + pad
            sub = wide[y0:y1, x0:x1].astype(np.uint8)
            # the symbol's own ink, enlarged to this view: ink of neighbours in the window is not looked at
            own = np.zeros(sub.shape, np.uint8)
            big = cv2.resize(s.mask.astype(np.uint8), (max(1, int(round(k * s.box.w))), max(1, int(round(k * s.box.h)))),
                             interpolation=cv2.INTER_NEAREST)
            oy, ox = int(k * s.box.y0) - y0, int(k * s.box.x0) - x0
            hh, ww = min(big.shape[0], own.shape[0] - oy), min(big.shape[1], own.shape[1] - ox)
            own[oy:oy + hh, ox:ox + ww] = big[:hh, :ww]
            own = cv2.dilate(own, np.ones((3, 3), np.uint8))
            n, labels, stats, _ = cv2.connectedComponentsWithStats(sub, connectivity=8)
            ids = [i for i in range(1, n) if stats[i, 4] >= k * k * config.MIN_BLOB_AREA
                   and np.count_nonzero((labels == i) & (own > 0)) >= 0.5 * stats[i, 4]]
            if len(ids) >= 2:
                blobs = [Blob(Box(int(stats[i, 0]), int(stats[i, 1]), int(stats[i, 0] + stats[i, 2]),
                                  int(stats[i, 1] + stats[i, 3])), int(stats[i, 4]), [i]) for i in ids]
                groups = merge_parts(blobs, k * scale)      # an i and its dot stay one symbol
                parts = build_symbols(labels, groups) if len(groups) >= 2 else []
                parts = [t for t in parts if t.kind == "symbol"]
                apart = all(a.box.y_overlap(b.box) < 0.7 * min(a.box.h, b.box.h)
                            for i, a in enumerate(parts) for b in parts[i + 1:])
                if len(parts) == len(groups) >= 2 and apart:
                    probs = classifier.predict(np.stack([normalize_crop(t.mask, k * scale) for t in parts]))
                    if float(probs.max(axis=1).min()) >= config.REPAIR_CONF:
                        pieces = []
                        for t, pr in zip(parts, probs):
                            bx0, by0 = int((t.box.x0 + x0) / k), int((t.box.y0 + y0) / k)
                            bx1 = max(bx0 + 1, int(np.ceil((t.box.x1 + x0) / k)))
                            by1 = max(by0 + 1, int(np.ceil((t.box.y1 + y0) / k)))
                            small = cv2.resize(t.mask.astype(np.float32), (bx1 - bx0, by1 - by0),
                                               interpolation=cv2.INTER_AREA) >= 0.4
                            if not small.any():
                                pieces = None
                                break
                            piece = Symbol(box=Box(bx0, by0, bx1, by1), mask=small,
                                           crop=normalize_crop(small, scale))
                            apply_predictions([piece], pr[None], classifier.classes)
                            pieces.append(piece)
        if pieces:
            out.extend(pieces)
            n_split += 1
        else:
            out.append(s)
    return sorted(out, key=lambda s: s.box.x0), n_split


def _trim(mask: np.ndarray) -> np.ndarray:
    ys, xs = np.nonzero(mask)
    return mask[ys.min():ys.max() + 1, xs.min():xs.max() + 1]


def recognize(image: np.ndarray, classifier: Classifier, mode: str = "auto",
              oriented: bool = False) -> LineResult:
    """Run the whole pipeline on one photo (raw camera frame or saved image).

    Two passes: crops are cut with a first guess of the line scale, then cut
    again if the classes show the guess was off by more than 15 %. Between
    the passes, symbols that were cut wrongly get a second look: a radical
    glued to what is under it (split_roots), an exponent touching its base
    (split_touching), broken or touching letters the classifier is unsure of
    (repair).
    """
    t0 = time.perf_counter()
    gray = to_gray(image)
    wide, k = (None, 1.0) if oriented else full_detail(gray)
    if not oriented:
        gray = orient(gray)
    binary = binarize(gray)
    symbols, scale, cut_off = segment(binary)
    notes = []
    if not symbols:
        return LineResult("", "text" if mode == "auto" else mode, [], scale, cut_off, ["no ink found"])
    _classify(symbols, scale, classifier)
    roots = []
    if config.REPAIR and config.LAYOUT_LEVEL >= 3 and mode != "text":
        symbols, roots = split_roots(symbols, scale, classifier)
        if roots:
            notes.append(f"radical taken apart from what is under it ({len(symbols)} symbols)")
    if config.REPAIR and wide is not None:
        symbols, n_split = split_touching(symbols, scale, classifier, wide, k)
        if n_split:
            notes.append(f"touching symbols separated: {n_split}")
    better = refine_scale(symbols, load_symbols(), sure_conf=config.REPAIR_CONF)
    if better is None and roots:                # nothing else to measure the line by
        better = float(np.median(roots)) / HEIGHT_RATIO["tall"]
    if better and abs(better / scale - 1.0) > 0.15:
        notes.append(f"line scale {scale:.1f} -> {better:.1f} px")
        scale = better
        _classify(symbols, scale, classifier)
    if config.REPAIR:
        n0 = len(symbols)
        symbols = repair(symbols, scale, classifier)
        if len(symbols) != n0:
            notes.append(f"repair: {n0} -> {len(symbols)} symbols")
    lay = layout_line(symbols, mode=mode, scale=scale)
    if cut_off:
        notes.append("ink touches the photo edge: part of the line may be missing")
    notes.append(f"{(time.perf_counter() - t0) * 1000:.0f} ms")
    return LineResult(lay.latex, lay.mode, symbols, scale, cut_off, notes)


def draw_result(gray: np.ndarray, result: LineResult, zoom: int = 2) -> np.ndarray:
    """Colour picture of the photo with a box per symbol (for the app window).

    green = confident, red = worth checking, blue = fraction bar.
    """
    import cv2
    img = cv2.cvtColor(to_gray(gray), cv2.COLOR_GRAY2BGR)
    if zoom != 1:
        img = cv2.resize(img, None, fx=zoom, fy=zoom, interpolation=cv2.INTER_NEAREST)
    for s in result.symbols:
        b = s.box
        color = (255, 128, 0) if s.kind == "fracbar" else ((0, 0, 255) if s.flagged else (0, 200, 0))
        cv2.rectangle(img, (b.x0 * zoom, b.y0 * zoom), (b.x1 * zoom - 1, b.y1 * zoom - 1), color, 1)
        label = s.member or s.cls or ""
        if label and s.kind == "symbol":
            cv2.putText(img, label[:8], (b.x0 * zoom, max(10, b.y0 * zoom - 3)),
                        cv2.FONT_HERSHEY_PLAIN, 0.8, color, 1, cv2.LINE_AA)
    return img
