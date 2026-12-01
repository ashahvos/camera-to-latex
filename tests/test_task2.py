"""Task 2 helpers: the viewfinder's sheet check, the fake sheet photos and tools.task2."""
import json
import shutil

import cv2
import numpy as np
import pytest

import config
from pipeline.capture import SheetChecker
from pipeline.symbols import load_symbols
from tools import task2
from tools.crop_sheet import check_frame

from test_proportions import camera_view_of_block
from test_tools import BLOCK, LAYOUT


@pytest.fixture(autouse=True)
def camera_proportions(monkeypatch):
    monkeypatch.setattr(config, "PIXEL_ASPECT", 2.0)


# ------------------------------------------------------------- viewfinder ---
def test_check_frame_accepts_a_good_frame():
    v = check_frame(camera_view_of_block(), BLOCK, LAYOUT, load_symbols())
    assert v.ok and v.message.startswith("OK 4/4 cells")
    assert v.reading is not None and len(v.reading.pts) == 4


def test_check_frame_refuses_a_frame_without_the_block():
    blank = np.full((240, 320), 210, np.uint8)
    v = check_frame(blank, BLOCK, LAYOUT, load_symbols())
    assert not v.ok and "corner squares" in v.message


def test_check_frame_refuses_a_frame_with_a_corner_out_of_view():
    frame = camera_view_of_block()
    frame[:, 190:] = frame[0, 0]                    # paper over the right-hand corner squares (x 195-205)
    v = check_frame(frame, BLOCK, LAYOUT, load_symbols())
    assert not v.ok


def test_check_frame_never_raises_on_odd_frames():
    for frame in (np.zeros((240, 320), np.uint8), np.full((10, 10), 255, np.uint8)):
        assert not check_frame(frame, BLOCK, LAYOUT, load_symbols()).ok


def test_sheet_checker_checks_sheet_names_only_and_caches():
    chk = SheetChecker()
    assert chk.block_of("A1_2")["id"] == "A1"
    assert chk.block_of("C6_3")["id"] == "C6"
    assert chk.block_of("T01") is None and chk.block_of("desk_ruler") is None
    blank = np.full((240, 320), 210, np.uint8)
    assert chk.verdict("T01", blank, 1) is None
    first = chk.verdict("A1_1", blank, 1)
    assert first is chk.verdict("A1_1", blank, 1)      # same frame: not read again
    assert not first.ok


# ------------------------------------------------------------ fake sheets ---
def _renderer_available():
    try:
        import pymupdf  # noqa: F401
        return True
    except ImportError:
        return shutil.which("pdftoppm") is not None


@pytest.mark.skipif(not _renderer_available(), reason="needs PyMuPDF or pdftoppm")
def test_fake_sheet_photos_crop_completely(tmp_path):
    from tools import simulate_sheets
    from tools.crop_sheet import crop_photo, load_layout
    assert simulate_sheets.main(["--out", str(tmp_path / "sheets"), "--names", "A1_1,C6_3"]) == 0
    layout = load_layout()
    blocks = {b["id"]: b for b in layout["blocks"]}
    for name in ("A1_1", "C6_3"):
        photo = tmp_path / "sheets" / f"{name}.png"
        assert cv2.imread(str(photo), cv2.IMREAD_GRAYSCALE).shape == (240, 320)
        saved, empty, scale, _ = crop_photo(photo, blocks[name[:2]], layout, load_symbols(), tmp_path / "crops", None)
        assert saved == 35 and not empty
        assert 17 <= scale <= 24


def test_fake_sheet_photos_never_go_to_the_real_folder():
    from tools import simulate_sheets
    with pytest.raises(SystemExit):
        simulate_sheets.main(["--out", str(config.SHEETS_DIR), "--names", "A1_1"])


# ------------------------------------------------------------------ task2 ---
def test_problems_follow_the_guide():
    per_photo = {
        "A1_1": {"crops": 35, "empty": [], "caps_px": 20, "hollow_seen": True},
        "A1_2": {"crops": 33, "empty": ["period", "comma"], "caps_px": 20, "hollow_seen": False},
        "A1_3": {"crops": 32, "empty": ["period", "comma", "cdot"], "caps_px": 20, "hollow_seen": True},
        "A2_1": {"crops": 0, "skipped": "found 3 corner squares, need 4"},
        "A2_2": {"crops": 35, "empty": [], "caps_px": 20, "hollow_seen": False},
    }
    bad = task2.problems_of(per_photo, {"A1_1": 0.97, "A2_2": 0.03})
    assert set(bad) == {"A1_3", "A2_1", "A2_2"}         # two empty cells are acceptable
    assert "turned" in bad["A2_2"]


def _m(old_acc, new_acc, dev_old, dev_new, n=280):
    crops = lambda a: {"n": n, "correct": round(a * n), "accuracy": a, "classes": 121, "confusions": []}
    dev = lambda k: {"exact": k, "n": 20, "by_category": {}, "wrong": []}
    return {"crops": {task2.OLD: crops(old_acc), task2.NEW: crops(new_acc)},
            "dev": {task2.OLD: dev(dev_old), task2.NEW: dev(dev_new)}, "sim": {task2.OLD: None, task2.NEW: None}}


def test_decision_follows_the_guide():
    text, ok = task2.decision(_m(0.90, 0.97, 19, 19))
    assert "Target met" in text and ok
    text, ok = task2.decision(_m(0.90, 0.92, 19, 18))
    assert "Between 85 and 95" in text and not ok         # one development line lost: do not upload
    text, ok = task2.decision(_m(0.90, 0.80, 19, 19))
    assert "Below 85" in text


def test_decision_falls_back_to_simulated_lines():
    m = _m(0.9, 0.96, 0, 0)
    m["dev"] = {task2.OLD: None, task2.NEW: None}
    sim = lambda k: {"exact": k, "n": 80, "by_category": {}, "wrong": []}
    m["sim"] = {task2.OLD: sim(66), task2.NEW: sim(62)}
    assert task2.decision(m)[1]                          # at most four fewer of 80
    m["sim"][task2.NEW] = sim(61)
    assert not task2.decision(m)[1]


def test_old_classifier_is_kept_once(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "MODELS_DIR", tmp_path)
    (tmp_path / f"{task2.NEW}.json").write_text(json.dumps({"trained": "old"}))
    (tmp_path / f"{task2.NEW}.keras").write_bytes(b"old")
    task2.keep_old_classifier()
    (tmp_path / f"{task2.NEW}.json").write_text(json.dumps({"trained": "new"}))
    (tmp_path / f"{task2.NEW}.keras").write_bytes(b"new")
    task2.keep_old_classifier()                          # a second run must not copy the new one over
    assert (tmp_path / f"{task2.OLD}.keras").read_bytes() == b"old"


def test_crop_all_moves_earlier_crops_aside(tmp_path, monkeypatch):
    photos, crops = tmp_path / "sheets", tmp_path / "crops"
    photos.mkdir()
    cv2.imwrite(str(photos / "Z1_1.png"), camera_view_of_block())
    (crops / "stale").mkdir(parents=True)
    layout = dict(LAYOUT, blocks=[BLOCK])
    per_photo = task2.crop_all(photos, crops, layout, load_symbols())
    assert per_photo["Z1_1"]["crops"] == 4
    assert not (crops / "stale").exists() and (tmp_path / "crops.prev" / "stale").exists()
    assert (photos / "debug" / "Z1_1.png").exists()


def test_test_lines_are_never_read_here():
    with pytest.raises(ValueError):
        task2.line_scores("unused", config.TEST_SET_DIR / "images", "test")


# ------------------------------------------------------------------ fonts ---
def test_named_fonts_in_data_fonts_keep_their_weight(tmp_path, monkeypatch):
    """Latin Modern dropped into data/fonts (no TeX on the machine) counts three times, like LaTeX's."""
    from model import make_synthetic
    monkeypatch.setattr(config, "FONTS_DIR", tmp_path)
    monkeypatch.setattr(make_synthetic, "FONT_DIRS", [])
    monkeypatch.setattr(make_synthetic, "_kpsewhich", lambda name: None)
    (tmp_path / "lmroman10-regular.otf").write_bytes(b"")
    (tmp_path / "SomethingElse.ttf").write_bytes(b"")
    found = dict(make_synthetic.find_fonts())
    assert found[str(tmp_path / "lmroman10-regular.otf")] == 3
    assert found[str(tmp_path / "SomethingElse.ttf")] == 2      # unnamed extras keep weight 2
