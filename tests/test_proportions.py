"""The camera shows the page taller than it is (config.PIXEL_ASPECT).

Frames straight from the board (320 x 240) are brought back to true proportions before
anything else looks at them; images of any other size are left alone. Lines are flattened,
symbol sheets are widened, and the fake photos are stretched the way the camera stretches.
"""
import cv2
import numpy as np
import pytest

import config
from pipeline.preprocess import is_camera_frame, orient, true_proportions
from pipeline.recognize import recognize
from pipeline.symbols import load_symbols
from tools.crop_sheet import SheetError, crop_photo
from tools.make_test_lines import SIM_NOTE, fake_photo, stale_simulation

from helpers import StubClassifier
from test_tools import BLOCK, LAYOUT, _labels_by_ink, draw_block

AS_IT_IS = dict(flip_h=False, flip_v=False, rotate_deg=0, roi=None)


@pytest.fixture(autouse=True)
def camera_proportions(monkeypatch):
    """The stretch measured on the board's camera, whatever config.py says today."""
    monkeypatch.setattr(config, "PIXEL_ASPECT", 2.0)


def frame_with_square():
    """A square on the paper, 40 px wide, as the camera delivers it: 80 px tall."""
    img = np.full((config.FRAME_H, config.FRAME_W), 210, np.uint8)
    img[80:160, 100:140] = 30
    return img


def ink_size(img):
    """(width, height) of the dark part of a picture."""
    level = (float(np.median(img)) + float(img.min())) / 2
    ys, xs = np.nonzero(img < level)
    return int(xs.max() - xs.min() + 1), int(ys.max() - ys.min() + 1)


# ------------------------------------------------------------ orient() ---
def test_frame_from_the_board_is_flattened():
    frame = frame_with_square()
    assert is_camera_frame(frame)
    out = orient(frame, **AS_IT_IS)
    assert out.shape == (120, 320)
    assert ink_size(out) == (40, 40)                    # square again
    assert out[60, 120] == 30 and out[5, 5] == 210      # rows are averaged, grey levels kept


def test_other_sizes_are_left_alone():
    rng = np.random.default_rng(0)
    for shape in ((120, 320), (240, 624), (60, 80)):    # already flattened, already widened, a snippet
        img = rng.integers(0, 255, shape, dtype=np.uint8)
        assert not is_camera_frame(img)
        assert np.array_equal(orient(img, **AS_IT_IS), img)


def test_sheets_keep_their_height_and_are_widened():
    out = orient(frame_with_square(), keep="height", **AS_IT_IS)
    assert out.shape == (240, 640)
    w, h = ink_size(out)
    assert h == 80 and abs(w - 80) <= 2


def test_aspect_of_one_switches_the_correction_off(monkeypatch):
    monkeypatch.setattr(config, "PIXEL_ASPECT", 1.0)
    frame = frame_with_square()
    assert np.array_equal(orient(frame, **AS_IT_IS), frame)
    assert true_proportions(frame, aspect=1.0) is frame


def test_stretch_is_undone_before_turning_and_cropping():
    frame = frame_with_square()
    turned = orient(frame, flip_h=False, flip_v=False, rotate_deg=90, roi=None)
    assert turned.shape == (320, 120) and ink_size(turned) == (40, 40)
    part = orient(frame, flip_h=False, flip_v=False, rotate_deg=0, roi=(90, 30, 60, 60))
    assert part.shape == (60, 60) and ink_size(part) == (40, 40)     # the region is given in true proportions


def test_wrong_settings_are_refused():
    with pytest.raises(ValueError):
        true_proportions(frame_with_square(), aspect=0)
    with pytest.raises(ValueError):
        true_proportions(frame_with_square(), keep="depth")


# ----------------------------------------------------------- recognize() ---
def test_recognize_reads_a_frame_as_the_camera_delivers_it():
    """The three symbols of test_pipeline.py, drawn twice as tall as they are."""
    img = np.full((240, 320), 210, np.uint8)
    img[100:140, 100:112] = 30      # "1"
    img[100:140, 130:142] = 30      # "2"
    img[80:100, 150:157] = 30       # superscript "3"
    res = recognize(img, StubClassifier(["digit_1", "digit_2", "digit_3"]), mode="math")
    assert res.latex == "12^{3}"
    heights = [s.box.h for s in res.symbols]
    assert len(heights) == 3 and all(abs(h - want) <= 2 for h, want in zip(heights, (20, 20, 10)))


# ----------------------------------------------------------- fake photos ---
def test_fake_photo_is_stretched_like_a_camera_frame():
    line = np.zeros((160, 160), np.uint8)               # a rendered black square, 4x the camera's scale
    photo = fake_photo(line, 10.0, np.random.default_rng(3), 40.0)
    assert photo.shape == (240, 320)
    w, h = ink_size(photo)
    assert abs(w - 40) <= 4 and abs(h - 80) <= 8        # 40 px wide on paper, twice as tall in the frame
    w, h = ink_size(orient(photo, **AS_IT_IS))
    assert abs(w - 40) <= 4 and abs(h - 40) <= 4

    square = fake_photo(line, 10.0, np.random.default_rng(3), 40.0, aspect=1.0)
    w, h = ink_size(square)
    assert abs(w - 40) <= 4 and abs(h - 40) <= 4        # a camera with square pixels


def test_fake_photos_made_for_other_proportions_are_reported(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "TEST_SET_DIR", tmp_path)
    blank = np.zeros((240, 320), np.uint8)
    default = tmp_path / "synthetic"
    default.mkdir()
    assert stale_simulation(default) is None                         # empty: nothing to say
    cv2.imwrite(str(default / "T01.png"), blank)
    assert "make_test_lines --render" in stale_simulation(default)   # made before the note existed
    (default / SIM_NOTE).write_text('{"pixel_aspect": 2.0, "cap_px": 24.0, "seed": 0}')
    assert stale_simulation(default) is None

    other = tmp_path / "sim1"
    other.mkdir()
    cv2.imwrite(str(other / "T01.png"), blank)
    assert stale_simulation(other) is None                           # no note: may be real photos
    (other / SIM_NOTE).write_text('{"pixel_aspect": 1.0, "cap_px": 29.0, "seed": 1}')
    message = stale_simulation(other)
    assert "--cap-px 29" in message and "--seed 1" in message and "--out" in message
    (other / SIM_NOTE).write_text("not json")
    assert stale_simulation(other) is None


# ---------------------------------------------------------- symbol sheets ---
def camera_view_of_block(**kwargs):
    """The block of test_tools.py as the camera delivers it: the middle 120 rows of the
    drawing (the camera's shallow view), shown twice as tall."""
    true = draw_block(**kwargs)[50:170]
    return cv2.resize(true, (320, 240), interpolation=cv2.INTER_LINEAR)


def test_crop_sheet_reads_a_photo_straight_from_the_board(tmp_path):
    photo = tmp_path / "Z1_1.png"
    cv2.imwrite(str(photo), camera_view_of_block())
    saved, empty, scale, hollow_seen = crop_photo(photo, BLOCK, LAYOUT, load_symbols(), tmp_path / "crops", None)
    assert saved == 4 and not empty and hollow_seen
    assert 36 <= scale <= 46                            # 20 px on paper, widened to twice the size
    order = _labels_by_ink(tmp_path / "crops")
    assert order == sorted(order)


def test_crop_sheet_takes_a_photo_stretched_by_hand_as_it_is(tmp_path):
    """Before the correction was built in, the sheet photos were stretched 1.95x with a script
    (320 -> 624 px wide). Such photos are not frames from the board and must not be widened again."""
    stretched = cv2.resize(camera_view_of_block(), (624, 240), interpolation=cv2.INTER_LINEAR)
    photo = tmp_path / "Z1_1.png"
    cv2.imwrite(str(photo), stretched)
    saved, empty, scale, _ = crop_photo(photo, BLOCK, LAYOUT, load_symbols(), tmp_path / "crops", None)
    assert saved == 4 and not empty
    assert 36 <= scale <= 46
    order = _labels_by_ink(tmp_path / "crops")
    assert order == sorted(order)


def test_crop_sheet_without_the_correction_rejects_the_cameras_photos(tmp_path, monkeypatch):
    """What happened on the bench: the corner squares come out tall and thin and are not found."""
    monkeypatch.setattr(config, "PIXEL_ASPECT", 1.0)
    photo = tmp_path / "Z1_1.png"
    cv2.imwrite(str(photo), camera_view_of_block())
    with pytest.raises(SheetError):
        crop_photo(photo, BLOCK, LAYOUT, load_symbols(), tmp_path / "crops", None)
