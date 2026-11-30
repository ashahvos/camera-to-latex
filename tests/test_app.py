"""The live loop of the app (pipeline/main.py) with a pretend board, classifier and window.

The window is drawn for every frame, so these tests also draw each state the loop passes through.
"""
import cv2
import numpy as np
import pytest

import config
from helpers import sym
from pipeline import capture, main, ui
from pipeline.latexdoc import Session
from pipeline.types import LineResult

FRAME = ((np.arange(240 * 320) % 97) + 120).astype(np.uint8).reshape(240, 320)


class Board:
    port = "TEST"

    def __init__(self, port=None):
        pass

    def open(self):
        return self

    def ping(self):
        return 320, 240, 1

    def close(self):
        pass


class Grabber:
    """A frame grabber that has its first picture already."""
    frame, error = FRAME, None

    def __init__(self, camera):
        self.count, self.paused = 1, False

    def start(self):
        pass

    def stop(self):
        pass

    def latest(self):
        return (None if self.frame is None else self.frame.copy()), self.error


class Script:
    """A window on no screen. It draws every frame and presses the keys of a script;
    ('click', key) clicks the button that stands for that key. The window 'closes' when the script ends."""

    def __init__(self, keys, size=(1100, 720)):
        self.keys, self.size, self.screen, self.seen = list(keys), size, ui.Screen(), []
        self.over = False

    def show(self, view):
        img = self.screen.render(view, self.size)
        assert img.shape == (self.size[1], self.size[0], 3) and self.screen.dropped == []
        self.seen.append((view.state, view.level if view.message else "", view.message, view.mode, view.text,
                          view.theme, view.help))

    def key(self, delay=30):
        if not self.keys:
            self.over = True
            return None
        k = self.keys.pop(0)
        if isinstance(k, tuple):
            box = next(b for b in self.screen.buttons if b[4] == k[1])       # the button must be on show
            return self.screen.hit((box[0] + box[2]) / 2, (box[1] + box[3]) / 2)
        return k

    def pump(self):
        pass

    def closed(self):
        return self.over

    def close(self):
        pass

    def states(self):
        out = []
        for row in self.seen:
            if not out or out[-1] != row[0]:
                out.append(row[0])
        return out

    def said(self, level):
        return [row[2] for row in self.seen if row[1] == level]


@pytest.fixture
def app(monkeypatch, tmp_path):
    """Runs main.run_live with a script of keys; gives the session, the window and what was called."""
    monkeypatch.setattr(config, "OUT_DIR", tmp_path / "out")
    monkeypatch.setattr(config, "RAW_DIR", tmp_path / "raw")
    monkeypatch.setattr(capture, "Camera", Board)
    monkeypatch.setattr(capture, "FrameGrabber", Grabber)
    monkeypatch.setattr(Grabber, "frame", FRAME)
    monkeypatch.setattr(Grabber, "error", None)
    calls = {"modes": [], "builds": 0}

    def recognize(frame, clf, mode="auto"):
        assert frame.shape == (240, 320)
        calls["modes"].append(mode)
        text = mode == "text"
        return LineResult(latex="x2" if text else "x^{2}", mode="text" if text else "math",
                          symbols=[sym("digit_2", 60, 70, 14, 28)], scale=29.0, notes=["12 ms"])

    def build(session, show=True):
        calls["builds"] += 1
        return bool(session.lines)

    real_previewer = ui.Previewer
    monkeypatch.setattr(main, "recognize", recognize)
    monkeypatch.setattr(main, "check_line", lambda latex, mode: (r"\bad" not in latex, "! Undefined control sequence"))
    monkeypatch.setattr(main, "build", build)
    monkeypatch.setattr(ui, "Previewer", lambda: real_previewer(draw=lambda latex, mode: None))

    def run(keys, size=(1100, 720), mode="auto"):
        win = Script(keys, size)
        monkeypatch.setattr(ui, "Window", lambda cv=None: win)
        session = Session(tmp_path / "out" / "session.json")
        main.run_live(None, session, mode, None)
        return session, win, calls

    return run


def test_read_accept_quit(app, tmp_path):
    session, win, calls = app([" ", "a", "q", "never pressed"])
    assert [(ln["latex"], ln["mode"]) for ln in session.lines] == [("x^{2}", "math")]
    assert win.states() == ["live", "read", "live"]
    assert win.keys == ["never pressed"], "q ends the app"
    assert win.said("ok") == ["Line 1 added"] or set(win.said("ok")) == {"Line 1 added"}
    kept = cv2.imread(str(tmp_path / "out" / "frames" / "0001.png"), cv2.IMREAD_GRAYSCALE)
    assert np.array_equal(kept, FRAME), "the photo is kept as the board sent it"
    assert calls["builds"] == 1, "the PDF is built when the app is left with new lines"


def test_capital_letters_and_enter_work_too(app):
    session, win, _ = app([" ", "A", "Q", " ", "a"])
    assert len(session.lines) == 1 and win.keys == [" ", "a"], "with Caps Lock on, A accepts and Q quits"
    session, win, _ = app([" ", "\r", "\x1b", "x"])
    assert len(session.lines) == 1 and win.keys == ["x"], "ENTER accepts, ESC quits from the live picture"


def test_every_step_can_be_clicked(app):
    session, win, _ = app([("click", " "), ("click", "a"), ("click", " "), ("click", "r"), ("click", "q"), "x"])
    assert len(session.lines) == 1 and win.keys == ["x"]
    assert win.states() == ["live", "read", "live", "read", "live"]


def test_a_reading_is_corrected_in_the_window(app):
    session, win, _ = app([" ", "e", "\x08", "\x08", "3", "}", "left", "delete", "}", "\r", "q"])
    assert [ln["latex"] for ln in session.lines] == ["x^{3}"]
    assert win.states() == ["live", "read", "edit", "live"]
    assert ("edit", "", "", "auto", "x^{3}", "dark", False) in win.seen


def test_while_editing_letters_are_text_and_a_line_that_does_not_compile_stays_open(app):
    session, win, calls = app([" ", "e", "q", "a", "h", "\x08", "\x08", "\x08", "\\", "b", "a", "d", "\r",
                               "\x1b", "\x1b", "\x1b", "never pressed"])
    assert session.lines == [] and calls["builds"] == 0
    assert any(row[0] == "edit" and row[4] == "x^{2}qah" for row in win.seen), "q, a and h were typed"
    assert any(row[0] == "edit" and row[1] == "error" and "Does not compile" in row[2] for row in win.seen)
    assert win.states() == ["live", "read", "edit", "read", "live"], "ESC goes one step back each time"
    assert win.keys == ["never pressed"], "and from the live picture it quits"


def test_mode_key_cycles_and_reads_the_frozen_picture_again(app):
    session, win, calls = app(["m", " ", "m", "a", "q"])
    assert calls["modes"] == ["text", "math"]
    assert [(ln["latex"], ln["mode"]) for ln in session.lines] == [("x^{2}", "math")]
    assert [row[3] for row in win.seen][0] == "auto" and win.seen[-1][3] == "math"
    assert "Mode: Text" in win.said("info") and "Mode: Math" in win.said("info")


def test_save_undo_and_pdf_tell_what_happened(app, tmp_path):
    session, win, calls = app(["u", "p", "s", " ", "a", "p", "u", "q"])
    saved = list((tmp_path / "raw").glob("frame_*.png"))
    assert len(saved) == 1 and np.array_equal(cv2.imread(str(saved[0]), cv2.IMREAD_GRAYSCALE), FRAME)
    assert session.lines == []
    warned = win.said("warn")
    assert "Nothing to undo" in warned and "No lines yet" in warned
    assert any(t.startswith("Saved ") and t.endswith(".png") for t in win.said("ok")) and "PDF opened" in win.said("ok")
    assert "Line 1 removed" in win.said("info")


def test_the_help_takes_one_key_and_changes_nothing(app):
    session, win, _ = app(["h", "q", " ", "?", "a", "a", "q"])
    assert len(session.lines) == 1, "the q and the first a only closed the help"
    assert sum(1 for row in win.seen if row[6]) >= 2


def test_text_size_and_theme_keys(app):
    _, win, _ = app(["t", "+", "-", "-", "t", "q"])
    assert [row[5] for row in win.seen][-1] == "dark" and any(row[5] == "light" for row in win.seen)
    view = ui.View()

    class Small:
        class screen:
            limited = True

        def show(self, v):
            pass

    assert main._look(view, "+", Small()) == "limit" and view.text_scale == 1.0, "a step with no room is taken back"
    assert main._look(view, "+") is True and view.text_scale == ui.TEXT_SCALES[3]
    assert main._look(view, "-") is True and main._look(view, "-") is True and view.text_scale == ui.TEXT_SCALES[1]
    assert main._look(view, "x") is False


def test_the_look_of_the_window_is_remembered(app, tmp_path):
    _, win, _ = app(["t", "+", "q"])
    assert win.seen[-1][5] == "light"
    assert ui.load_look() == {"theme": "light", "text_scale": ui.TEXT_SCALES[3]}
    _, again, _ = app(["q"])
    assert again.seen[0][5] == "light", "the next run opens the way the last one was left"
    (tmp_path / "out" / "window.json").write_text("not json")
    assert ui.load_look() == {"theme": "dark", "text_scale": 1.0}
    (tmp_path / "out" / "window.json").write_text('{"theme": "pink", "text_scale": 9}')
    assert ui.load_look() == {"theme": "dark", "text_scale": 1.0}


def test_closing_the_window_ends_the_app_and_builds_the_pdf(app):
    session, win, calls = app([" ", "a"])
    assert len(session.lines) == 1 and win.over and calls["builds"] == 1


def test_nothing_breaks_before_the_first_picture(app, monkeypatch):
    monkeypatch.setattr(Grabber, "frame", None)
    monkeypatch.setattr(Grabber, "error", "no answer to b'c' within 3.0 s")
    session, win, calls = app([" ", "s", "a", "e", "r", "q"])
    assert session.lines == [] and calls["modes"] == []
    assert win.states() == ["live"]
    assert len(win.said("warn")) >= 2
    drawn = [t[0] for t in win.screen.texts]
    assert "NO PICTURE" in drawn and any(t.startswith("Board: no answer") for t in drawn)


def test_a_small_window_runs_the_same(app):
    session, win, _ = app([" ", "e", "\x08", "\x08", "3", "}", "\r", " ", "a", "h", "x", "q"], size=(600, 440))
    assert [ln["latex"] for ln in session.lines] == ["x^{3}", "x^{2}"]


def test_saved_photos_are_shown_in_the_same_window(monkeypatch, tmp_path):
    monkeypatch.setattr(config, "OUT_DIR", tmp_path / "out")
    monkeypatch.setattr(main, "recognize", lambda img, clf, mode="auto": LineResult(
        latex="x^{2}", mode="math", symbols=[sym("digit_2", 60, 70, 14, 28)], scale=29.0))
    monkeypatch.setattr(main, "check_line", lambda latex, mode: (True, ""))
    real_previewer = ui.Previewer
    monkeypatch.setattr(ui, "Previewer", lambda: real_previewer(draw=lambda latex, mode: None))
    paths = []
    for name in ("a.png", "b.png", "c.png"):
        paths.append(tmp_path / name)
        cv2.imwrite(str(paths[-1]), FRAME)
    win = Script(["h", "x", " ", "q"])
    monkeypatch.setattr(ui, "Window", lambda cv=None: win)
    session = Session(tmp_path / "out" / "session.json")
    main.run_images(paths + [tmp_path / "missing.png"], None, session, "auto", True, True)
    assert len(session.lines) == 3, "every photo is read and accepted, shown or not"
    assert win.states() == ["show"] and [row for row in win.seen if row[6]]
    assert win.keys == [], "after q the remaining photos are read without the window"

    def no_window(cv=None):
        raise AssertionError("no window without --show")

    monkeypatch.setattr(ui, "Window", no_window)
    main.run_images(paths[:1], None, session, "auto", False, False)
    assert len(session.lines) == 3
