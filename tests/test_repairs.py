"""Second looks at single symbols (pipeline/recognize.py) and the line scale they rest on.

  split_roots     a radical cut together with what stands under its bar
  split_touching  an exponent that touches its base once the frame is flattened
  refine_scale    hesitant readings vote on the capital height only if nothing surer is there
"""
import cv2
import numpy as np
import pytest

import config
from pipeline.classify import apply_predictions, refine_scale
from pipeline.recognize import full_detail, recognize, split_roots, split_touching
from pipeline.symbols import load_symbols
from pipeline.types import Box, Symbol

from helpers import sym


class ShapeStub:
    """Stands in for the classifier: two pieces of ink in a crop are a W, thin strokes that
    leave their box mostly empty are a radical, anything else is an x."""

    def __init__(self, sure=1.0):
        self.classes = load_symbols().classes
        self.sure = sure

    def predict(self, crops):
        crops = np.asarray(crops, np.float32)
        out = np.zeros((len(crops), len(self.classes)), np.float32)
        for i, c in enumerate(crops):
            ink = (c > 0.2).astype(np.uint8)
            pieces = cv2.connectedComponents(ink, connectivity=8)[0] - 1
            ys, xs = np.nonzero(ink)
            fill = ink.sum() / float((np.ptp(ys) + 1) * (np.ptp(xs) + 1)) if len(ys) else 1.0
            name = "wW" if pieces >= 2 else ("sqrt" if fill < 0.5 else "xX")
            out[i, self.classes.index(name)] = self.sure
            out[i, self.classes.index("plus")] = 1.0 - self.sure
        return out


def radical_over_block(shape=(120, 320)):
    """Ink of a radical with a small block under its bar (uint8, ink = 1), true proportions."""
    ink = np.zeros(shape, np.uint8)
    cv2.polylines(ink, [np.array([(100, 72), (108, 94), (120, 50), (166, 50)], np.int32)], False, 1, thickness=4)
    ink[66:86, 132:152] = 1
    return ink


def as_photo(ink):
    return np.where(ink > 0, 30, 210).astype(np.uint8)


# ------------------------------------------------------------------ roots ---
def test_root_and_its_content_are_cut_as_one_symbol_and_taken_apart(monkeypatch):
    monkeypatch.setattr(config, "LAYOUT_LEVEL", 3)
    res = recognize(as_photo(radical_over_block()), ShapeStub(), mode="math")
    assert res.latex == "\\sqrt{x}"
    assert [s.cls for s in res.symbols] == ["sqrt", "xX"]
    assert any("radical" in n for n in res.notes)
    assert 28 <= res.scale <= 38                    # taken from the radical, not the radical's own height


def test_root_is_left_alone_when_roots_are_switched_off_or_the_line_is_text(monkeypatch):
    photo = as_photo(radical_over_block())
    monkeypatch.setattr(config, "LAYOUT_LEVEL", 2)
    assert len(recognize(photo, ShapeStub(), mode="math").symbols) == 1
    monkeypatch.setattr(config, "LAYOUT_LEVEL", 3)
    assert len(recognize(photo, ShapeStub(), mode="text").symbols) == 1


def test_split_roots_needs_a_clear_radical():
    ink = radical_over_block()
    ys, xs = np.nonzero(ink)
    box = Box(int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1)
    whole = Symbol(box=box, mask=ink[box.y0:box.y1, box.x0:box.x1].astype(bool))
    parts, roots = split_roots([whole], 45.0, ShapeStub())
    assert len(parts) == 2 and len(roots) == 1
    assert parts[0].box.x0 == box.x0 and parts[1].box == Box(132, 66, 152, 86)       # positions in the photo
    unsure, roots = split_roots([whole], 45.0, ShapeStub(sure=0.6))
    assert len(unsure) == 1 and not roots


# ---------------------------------------------------------- touching pairs ---
def touching_pair(gap_rows=3, side_by_side=False):
    """A base and its exponent as one piece of ink in the flattened picture (120 rows) and as
    two pieces, gap_rows apart, in the frame's full detail (240 rows, twice as wide)."""
    wide = np.zeros((240, 640), np.uint8)
    if side_by_side:
        wide[100:140, 200:236] = 1
        wide[100:140, 236 + gap_rows:270] = 1
    else:
        wide[120:160, 200:236] = 1                  # base
        wide[90:120 - gap_rows, 228:252] = 1        # exponent, up and to the right
    low = cv2.resize(wide, (320, 120), interpolation=cv2.INTER_AREA)
    low[(wide[0::2, 0::2] + wide[1::2, 0::2] + wide[0::2, 1::2] + wide[1::2, 1::2]) > 0] = 1
    low = cv2.dilate(low, np.ones((3, 3), np.uint8))     # flattening and blur close the gap
    ys, xs = np.nonzero(low)
    box = Box(int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1)
    return Symbol(box=box, mask=low[box.y0:box.y1, box.x0:box.x1].astype(bool)), wide


def test_exponent_touching_its_base_is_separated_in_full_detail():
    whole, wide = touching_pair()
    assert cv2.connectedComponents(whole.mask.astype(np.uint8), connectivity=8)[0] == 2    # one piece here
    parts, n = split_touching([whole], 20.0, ShapeStub(), wide, 2.0)
    assert n == 1 and len(parts) == 2
    base, exponent = parts
    assert base.cls == exponent.cls == "xX" and base.conf == 1.0
    assert abs(base.box.x0 - 100) <= 1 and abs(base.box.y0 - 60) <= 1 and abs(base.box.h - 20) <= 1
    assert exponent.box.y1 <= base.box.y0 + 1 and exponent.box.x0 > base.box.x0
    assert base.mask.shape == (base.box.h, base.box.w) and base.mask.any()


def test_pieces_side_by_side_or_not_recognised_stay_together():
    whole, wide = touching_pair(side_by_side=True)       # full detail adds rows: it cannot part neighbours
    assert split_touching([whole], 20.0, ShapeStub(), wide, 2.0)[1] == 0
    whole, wide = touching_pair()
    assert split_touching([whole], 20.0, ShapeStub(sure=0.6), wide, 2.0)[1] == 0
    whole, wide = touching_pair(gap_rows=0)              # really one piece of ink
    assert split_touching([whole], 20.0, ShapeStub(), wide, 2.0)[1] == 0


def test_full_detail_only_for_frames_from_the_board(monkeypatch):
    monkeypatch.setattr(config, "PIXEL_ASPECT", 2.0)
    monkeypatch.setattr(config, "ROI", None)
    frame = np.full((config.FRAME_H, config.FRAME_W), 210, np.uint8)
    frame[100:140, 100:112] = 30
    wide, k = full_detail(frame)
    assert wide.shape == (240, 640) and k == 2.0
    assert wide[100:140, 200:224].any() and not wide[:, :150].any()     # the ink, twice as wide; paper elsewhere
    assert full_detail(np.full((120, 320), 210, np.uint8)) == (None, 1.0)      # not a frame from the board
    monkeypatch.setattr(config, "ROI", (0, 0, 320, 120))
    assert full_detail(frame) == (None, 1.0)
    monkeypatch.setattr(config, "ROI", None)
    monkeypatch.setattr(config, "PIXEL_ASPECT", 1.0)
    assert full_detail(frame) == (None, 1.0)                                   # square pixels: nothing to gain


# ------------------------------------------------------------- line scale ---
def test_hesitant_readings_vote_on_the_scale_only_when_nothing_surer_is_there():
    two = sym("digit_2", 10, 100, 17, 27)                   # a sure capital-height symbol
    pi = sym("pi", 30, 100, 21, 18)
    small_t = sym("upper_T", 54, 100, 16, 19, conf=0.6)     # an r half taken for a T
    assert refine_scale([two, pi, small_t]) == pytest.approx(25.0)             # the T pulls the capitals down
    assert refine_scale([two, pi, small_t], sure_conf=0.8) == pytest.approx(27.0)
    only = sym("upper_T", 54, 100, 16, 19, conf=0.6)
    assert refine_scale([only], sure_conf=0.8) == pytest.approx(19.0)          # nothing surer: it still counts
