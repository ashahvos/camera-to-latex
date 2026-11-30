"""The app's window (pipeline/ui.py): nothing is cut off, every action can be reached, keys are understood.

No display is needed: the window's picture is drawn into memory and inspected there.
"""
import time

import numpy as np
import pytest

from helpers import bar, sym
from pipeline import ui
from pipeline.types import LineResult

PICTURE = np.full((120, 320), 185, np.uint8)
SIZES = [(600, 440), (640, 480), (700, 520), (800, 600), (1024, 600), (1100, 720), (1344, 799), (640, 900),
         (1600, 520), (1920, 1080), (2560, 1400)]


def fraction_result(notes=("ink touches the photo edge: part of the line may be missing", "31 ms")):
    symbols = [sym("digit_1", 100, 50, 12, 28), bar(96, 56, 22), sym("digit_3", 100, 92, 14, 28),
               sym("plus", 130, 72, 22, 22), sym("lI", 170, 70, 6, 29, conf=0.4)]
    symbols[-1].flagged = True
    return LineResult(latex=r"\frac{1}{3}+l", mode="math", symbols=symbols, scale=29.0, notes=list(notes))


def views():
    res = fraction_result()
    paper = np.full((90, 400, 3), 255, np.uint8)
    yield "live, empty document", ui.View(state="live", picture=PICTURE)
    yield "live, some lines", ui.View(state="live", picture=PICTURE, lines=7, last=r"\frac{1}{3}+\frac{2}{3}=1",
                                      mode="math", message="Accepted as line 7. Show the next line.", level="ok")
    yield "live, no picture", ui.View(state="live", picture=None, camera="no answer to b'c' within 3.0 s")
    yield "read", ui.View(state="read", picture=PICTURE, result=res, preview=paper, lines=2)
    yield "read, preview pending", ui.View(state="read", picture=PICTURE, result=res, preview=None)
    yield "read, no preview", ui.View(state="read", picture=PICTURE, result=res, preview=False,
                                      message="This line does not compile. Press E to correct it, or R to try again.",
                                      level="error")
    yield "edit", ui.View(state="edit", picture=PICTURE, result=res, text=r"\frac{1}{3}+I", cursor=5, preview=paper)
    yield "saved photo", ui.View(state="show", picture=PICTURE, result=res, preview=paper, title="D14.png")
    yield "help", ui.View(state="live", picture=PICTURE, help=True)


def inside(screen, shape):
    """Every piece of text and every button lies wholly inside the picture of the window."""
    h, w = shape[:2]
    for text, x0, y0, x1, y1 in screen.texts:
        assert x0 >= 0 and y0 >= 0 and x1 <= w + 0.5 and y1 <= h + 0.5, (text, x0, y0, x1, y1, w, h)
    for x0, y0, x1, y1, key in screen.buttons:
        assert 0 <= x0 < x1 <= w and 0 <= y0 < y1 <= h, (key, x0, y0, x1, y1)


@pytest.mark.parametrize("size", SIZES)
def test_no_text_is_cut_off_at_any_window_size(size):
    screen = ui.Screen()
    for name, view in views():
        for theme in ("dark", "light"):
            view.theme = theme
            img = screen.render(view, size)
            assert img.shape == (size[1], size[0], 3), name
            assert screen.dropped == [], (name, size, screen.dropped)
            inside(screen, img.shape)


@pytest.mark.parametrize("taller, wider", [(1.18, 1.12), (1.3, 0.9), (0.9, 1.15)])
def test_the_layout_does_not_depend_on_one_font(monkeypatch, taller, wider):
    """Windows, macOS and Linux bring different fonts: lines may be taller, words wider."""
    height, width = ui.line_h, ui.text_w
    monkeypatch.setattr(ui, "line_h", lambda f: int(round(height(f) * taller)))
    monkeypatch.setattr(ui, "text_w", lambda f, text: width(f, text) * wider)
    screen = ui.Screen()
    for size in ((600, 440), (800, 600), (1100, 720), (1344, 799), (1920, 1080)):
        for name, view in views():
            for scale in (1.0, 1.5):
                view.text_scale = scale
                img = screen.render(view, size)
                assert screen.dropped == [], (name, size, scale)
                inside(screen, img.shape)


def test_a_drawing_fault_does_not_end_the_app(capsys):
    class Broken(ui.Screen):
        def render(self, view, size, pointer=None):
            raise ValueError("y1 must be greater than or equal to y0")

    cv = FakeCv()
    win = ui.Window(cv, screen=Broken())
    res = fraction_result()
    for view in (ui.View(state="live", picture=PICTURE), ui.View(state="read", picture=PICTURE, result=res),
                 ui.View(state="edit", picture=PICTURE, result=res, text="x^{2}", cursor=2),
                 ui.View(state="live", picture=None, camera="no answer")):
        win.show(view)
        assert cv.shown[-1].shape == (640, 900, 3) and cv.shown[-1].max() > 200, "a plain window is shown instead"
    assert capsys.readouterr().out.count("shown plain instead") == 1, "said once, not for every frame"
    assert win.screen.hit(10, 10) is None
    assert ui.plain(ui.View(), (100, 50)).shape == (240, 320, 3)


def test_boxes_survive_a_very_small_picture():
    res = fraction_result()
    for size in ((64, 24), (33, 12), (320, 120)):
        assert ui.annotate(PICTURE, res, size).size == size   # a 2-pixel bar must not end up thinner than nothing
    screen = ui.Screen()
    screen.render(ui.View(state="read", picture=np.full((12, 600), 185, np.uint8), result=res), (600, 440))


def test_the_live_view_is_the_photo_and_little_else():
    screen = ui.Screen()
    live = ui.View(state="live", picture=PICTURE, lines=3, last="x")
    canvas = screen.render(live, (1344, 799))
    x0, y0, x1, y1 = screen._pic
    assert x1 - x0 >= 0.95 * 1344, "the photo spans the window"
    assert (x1 - x0) * (y1 - y0) >= 0.55 * 1344 * 799, "and takes more than half of its area"
    words = [t[0] for t in screen.texts]
    assert sum(len(w) for w in words) <= 90 and all(len(w.split()) <= 3 for w in words), words
    reading = ui.View(state="read", picture=PICTURE, result=fraction_result(), lines=3)
    screen.render(reading, (1344, 799))
    rx0, ry0, rx1, ry1 = screen._pic
    assert (rx1 - rx0) >= 0.8 * (x1 - x0), "after a reading the photo stays nearly as large"
    assert all(len(t[0].split()) <= 8 for t in screen.texts), [t[0] for t in screen.texts]
    screen.render(live, (1100, 600))                         # a low window: no room is kept free for a panel
    lx0, ly0, lx1, ly1 = screen._pic
    screen.render(reading, (1100, 600))
    assert lx1 - lx0 >= 0.95 * 1100 and screen._pic[2] - screen._pic[0] < 0.85 * (lx1 - lx0)
    # the centre of the live photo is marked on its four edges, in white
    mid_y, mid_x = (y0 + y1) // 2, (x0 + x1) // 2
    assert (canvas[mid_y, x0 + 3] == 255).all() and (canvas[mid_y, x1 - 4] == 255).all()
    assert (canvas[y0 + 3, mid_x] == 255).all() and (canvas[y1 - 4, mid_x] == 255).all()
    assert (canvas[mid_y, mid_x] == 185).all(), "nothing is drawn over the middle of the photo"


def test_only_warnings_stand_under_the_reading():
    res = fraction_result(notes=("ink touches the photo edge: part of the line may be missing", "31 ms",
                                 "touching symbols separated: 1", "line scale 44.0 -> 30.0 px"))
    assert ui.Screen._warnings(ui.View(state="read", result=res)) == ["Check: l", "Line may be cut off at the edge"]
    res.notes, res.symbols[-1].flagged = ["31 ms", "touching symbols separated: 1"], False
    assert ui.Screen._warnings(ui.View(state="read", result=res)) == []
    assert ui.Screen._warnings(ui.View(state="edit", result=fraction_result())) == []


def test_a_tiny_window_gets_the_smallest_picture_instead_of_a_cropped_one():
    screen = ui.Screen()
    img = screen.render(ui.View(state="read", picture=PICTURE, result=fraction_result()), (300, 200))
    assert img.shape == (ui.MIN_H, ui.MIN_W, 3)             # OpenCV shrinks it to the window
    assert screen.dropped == []
    inside(screen, img.shape)


@pytest.mark.parametrize("scale", ui.TEXT_SCALES)
def test_larger_text_never_pushes_anything_out(scale):
    screen = ui.Screen()
    for name, view in views():
        view.text_scale = scale
        img = screen.render(view, (1100, 720))
        assert screen.dropped == [], (name, scale)
        inside(screen, img.shape)
        x0, y0, x1, y1 = screen._pic
        assert y1 - y0 >= ui.photo_share(scale) * 720 - 1, "the photo keeps its share of the window's height"


def test_text_grows_with_the_window_and_with_the_text_size():
    screen = ui.Screen()
    view = ui.View(state="read", picture=PICTURE, result=fraction_result())
    screen.render(view, (1100, 720))
    base = screen.scale
    assert not screen.limited
    screen.render(view, (1920, 1080))
    assert screen.scale > 1.4 * base
    view.text_scale = 1.3
    screen.render(view, (1100, 720))
    assert screen.scale > 1.2 * base and not screen.limited
    assert ui.photo_share(1.0) == pytest.approx(0.30) and ui.photo_share(1.5) == pytest.approx(0.16)
    view.text_scale = 1.5
    screen.render(view, (1100, 440))
    assert screen.limited                                    # no room for 150 % here: the app says so


def test_the_buttons_do_not_overlap_and_a_click_gives_their_key():
    screen = ui.Screen()
    for name, view in views():
        if view.help:
            continue
        for size in ((600, 440), (1100, 720)):
            screen.render(view, size)
            boxes = screen.buttons
            assert boxes, name
            for i, a in enumerate(boxes):
                assert screen.hit((a[0] + a[2]) / 2, (a[1] + a[3]) / 2) == a[4]
                for b in boxes[i + 1:]:
                    assert a[2] <= b[0] or b[2] <= a[0] or a[3] <= b[1] or b[3] <= a[1], (name, a, b)
            assert screen.hit(2, 2) is None


def test_every_key_that_is_hinted_is_a_button_and_the_main_one_comes_first():
    screen = ui.Screen()
    for state, first in (("live", " "), ("read", "a"), ("edit", "\r"), ("show", " ")):
        view = ui.View(state=state, picture=PICTURE, result=fraction_result(), lines=2, text="x")
        hs = ui.hints(view)
        assert hs[0].primary and hs[0].send == first
        screen.render(view, (1100, 720))
        keys = [b[4] for b in screen.buttons]
        assert all(h.send in keys for h in hs)
    edit = ui.View(state="edit", picture=PICTURE, result=fraction_result(), text="x")
    screen.render(edit, (1100, 720))
    assert sorted(b[4] for b in screen.buttons) == ["\r", "\x1b"], "while editing, letters are text, not commands"


def test_the_help_lists_every_key_and_any_click_closes_it():
    screen = ui.Screen()
    screen.render(ui.View(state="live", picture=PICTURE, help=True), (1100, 720))
    drawn = " ".join(t[0] for t in screen.texts)
    for key, _ in ui.HELP_KEYS:
        assert key in drawn
    assert screen.modal and screen.hit(500, 300) == "\x1b"
    screen.render(ui.View(state="live", picture=PICTURE), (1100, 720))
    assert not screen.modal


def test_a_long_reading_is_wrapped_not_shortened():
    latex = r"\frac{\alpha+\beta}{\gamma}+\sqrt{x^{2}+y^{2}}=\sum_{i=1}^{n}\frac{a_{i}}{b_{i}}+\int f(x)dx-\mathbb{R}"
    res = fraction_result()
    res.latex = latex
    screen = ui.Screen()
    screen.render(ui.View(state="read", picture=PICTURE, result=res, preview=False), (1100, 720))
    assert screen.dropped == []
    drawn = "".join(t[0] for t in screen.texts).replace(" ", "")
    assert latex.replace(" ", "") in drawn


def test_latex_is_wrapped_between_commands_and_nothing_is_lost():
    f = ui.font("mono", 20)
    text = r"\alpha+\beta \leq \frac{\gamma}{\delta} \Rightarrow x_{1}^{2}"
    for width in (60, 90, 150, 400):
        lines = ui.wrap_latex(text, f, width)
        assert "".join(lines).replace(" ", "") == text.replace(" ", "")
        assert all(ui.text_w(f, ln) <= width or len(ln) <= 1 for ln in lines)
        if width >= 150:                                     # wide enough for the longest command
            for command in (r"\alpha", r"\beta", r"\leq", r"\frac", r"\gamma", r"\delta", r"\Rightarrow"):
                assert any(command in ln for ln in lines), (command, lines)
    assert len(ui.wrap_latex(text, f, 400)) < len(ui.wrap_latex(text, f, 150))
    assert ui.wrap_latex("", f, 100) == []


def test_edit_box_lines_keep_every_character():
    f = ui.font("mono", 20)
    text = r"a  b\frac{1}{2}   c"
    lines = ui.wrap_chars(text, f, 70)
    assert "".join(t for _, t in lines) == text
    assert [s for s, _ in lines] == [sum(len(t) for _, t in lines[:i]) for i in range(len(lines))]
    assert ui.wrap_chars("", f, 70) == [(0, "")]


def test_keys_as_windows_linux_and_macos_report_them():
    assert ui.decode_key(-1) is None
    assert ui.decode_key(ord("a")) == "a" and ui.decode_key(ord("{")) == "{" and ui.decode_key(32) == " "
    assert ui.decode_key(13) == "\r" and ui.decode_key(27) == "\x1b" and ui.decode_key(8) == "\x08"
    # Windows: other keys arrive as the virtual key code times 65536
    assert ui.decode_key(0x25 << 16) == "left" and ui.decode_key(0x27 << 16) == "right"
    assert ui.decode_key(0x2E << 16) == "delete" and ui.decode_key(0x24 << 16) == "home"
    assert ui.decode_key(0x70 << 16) == "f1" and ui.decode_key(0x5B << 16) is None      # the Windows key
    # Linux: key symbols, with NumLock (0x100000) and Shift (0x10000) above them
    assert ui.decode_key(0x100000 | ord("q")) == "q" and ui.decode_key(0x110000 | ord("A")) == "A"
    assert ui.decode_key(0x100000 | 0xFF51) == "left" and ui.decode_key(0xFF0D) == "\r"
    assert ui.decode_key(0xFF1B) == "\x1b" and ui.decode_key(0xFF08) == "\x08" and ui.decode_key(0xFFE1) is None
    # macOS: backspace is 127, arrows are in the private range
    assert ui.decode_key(127) == "\x08" and ui.decode_key(0xF702) == "left"
    assert ui.decode_key(255) is None                        # "no key" of the old waitKey


def test_line_editor():
    ed = ui.LineEditor(r"\mu_{0}l", 8)
    assert ed.key("\x08") is None and ed.text == r"\mu_{0}"
    assert ed.key("I") is None and ed.text == r"\mu_{0}I" and ed.cursor == 8
    for k in ("left", "left", "left"):
        ed.key(k)
    ed.key("delete")
    ed.key("1")
    assert ed.text == r"\mu_{1}I" and ed.cursor == 6
    ed.key("home")
    ed.key("\x08")
    assert ed.text == r"\mu_{1}I" and ed.cursor == 0, "nothing before the start to delete"
    ed.key("end")
    ed.key("delete")
    ed.key("right")
    assert ed.text == r"\mu_{1}I" and ed.cursor == 8
    ed.key("f1")
    ed.key("\t")
    assert ed.text == r"\mu_{1}I", "keys that are not text change nothing"
    assert ed.key("\r") == "accept" and ed.key("\x1b") == "cancel"
    mid = ui.LineEditor("abcd", 2)
    mid.key("\x08")
    assert (mid.text, mid.cursor) == ("acd", 1), "BACKSPACE takes the character before the cursor"
    mid.key("delete")
    assert (mid.text, mid.cursor) == ("ad", 1), "DELETE takes the one after it"
    assert ui.LineEditor("ab", 9).cursor == 2


def test_boxes_tell_sure_from_unsure_without_colour_alone():
    res = fraction_result()
    img = np.asarray(ui.annotate(PICTURE, res, (960, 360)))
    k = 3
    sure, unsure, frac = res.symbols[0].box, res.symbols[4].box, res.symbols[1].box
    assert tuple(img[int(sure.cy * k), sure.x0 * k]) == ui.BOX["sure"]
    assert tuple(img[int(frac.y0 * k), int(frac.cx * k)]) == ui.BOX["bar"]
    edge = img[int(unsure.y0 * k):int(unsure.y1 * k), unsure.x0 * k]
    on = (edge == np.array(ui.BOX["check"])).all(axis=1)
    assert on.any() and not on.all(), "a box that is worth checking is dashed"
    assert ui.symbol_label(res.symbols[0]) == "1" and ui.symbol_label(res.symbols[3]) == "+"
    assert np.array_equal(np.asarray(ui.annotate(PICTURE, None, (320, 120)))[:, :, 0], PICTURE)


def test_colours_have_enough_contrast():
    assert ui.contrast((0, 0, 0), (255, 255, 255)) == pytest.approx(21.0)
    for name, pal in ui.PALETTES.items():
        for ground in ("bg", "panel"):
            assert ui.contrast(pal["text"], pal[ground]) >= 7.0, (name, ground)
            for ink in ("dim", "accent", "ok", "warn", "error", "edit"):
                assert ui.contrast(pal[ink], pal[ground]) >= 4.5, (name, ink, ground)
        for fill in ("accent", "warn", "error", "edit"):
            assert ui.contrast(pal["on_fill"], pal[fill]) >= 4.5, (name, fill)
        assert ui.contrast(pal["text"], pal["key"]) >= 7.0 and ui.contrast(pal["ink"], pal["paper"]) >= 7.0
    for colour in ui.BOX.values():
        assert ui.contrast((255, 255, 255), colour) >= 4.5       # the white name on its coloured tag
        assert ui.contrast(colour, (185, 185, 185)) >= 3.0       # the box on the paper of a photo


def test_only_the_photo_is_redrawn_while_the_picture_is_live():
    screen = ui.Screen()
    view = ui.View(state="live", picture=PICTURE)
    first = screen.render(view, (1100, 720))
    drawn = screen._chrome
    view.picture, view.fresh = np.full((120, 320), 60, np.uint8), True
    second = screen.render(view, (1100, 720))
    assert screen._chrome is drawn, "header, panel and buttons are kept between frames"
    x0, y0, x1, y1 = screen._pic
    differs = (first != second).any(axis=2)
    assert differs[y0:y1, x0:x1].mean() > 0.97               # all of the photo but its four centre marks
    differs[y0:y1, x0:x1] = False
    cx, cy, r = screen._dot
    differs[cy - r - 2:cy + r + 3, cx - r - 2:cx + r + 3] = False
    assert not differs.any()
    view.message = "Photo saved"
    screen.render(view, (1100, 720))
    assert screen._chrome is not drawn


def test_typeset_preview():
    pytest.importorskip("matplotlib")
    img = ui.typeset(r"\frac{1}{3}+\frac{2}{3}=1", "math")
    assert img is not None and img.ndim == 3 and img.shape[2] == 3
    assert img.min() < 80 and img.max() > 240                # dark ink on white paper
    wide = ui.typeset(r"\frac{1}{3}+\frac{2}{3}=1+\alpha+\beta", "math")
    assert wide.shape[1] > img.shape[1]
    assert ui.typeset(r"50\% of \$5 \& more\_x", "text") is not None
    assert ui.typeset(r"\surd x", "math") is None, "a line the preview cannot draw gives None, not an error"
    assert ui.typeset(r"a \ensuremath{\alpha}", "text") is None and ui.typeset("", "math") is None


def test_previews_are_made_in_the_background():
    calls = []

    def slow(latex, mode):
        calls.append(latex)
        time.sleep(0.05)
        return None if latex == "bad" else np.zeros((4, 4, 3), np.uint8)

    previews = ui.Previewer(draw=slow)
    assert previews.get("x", "math") is None                 # asked for; the window does not wait
    assert previews.get("", "math") is False
    for want in ("x", "bad"):
        deadline = time.time() + 5
        while previews.get(want, "math") is None and time.time() < deadline:
            time.sleep(0.01)
    assert isinstance(previews.get("x", "math"), np.ndarray) and previews.get("bad", "math") is False
    assert previews.get("x", "math") is previews.get("x", "math") and calls.count("x") == 1


def test_notice_goes_away():
    notice = ui.Notice()
    notice.say("saved", "ok", seconds=0.05)
    assert notice.current() == ("saved", "ok")
    time.sleep(0.08)
    assert notice.current()[0] == ""


class FakeCv:
    """Stands in for OpenCV's window functions."""
    WINDOW_NORMAL, WINDOW_FREERATIO, WINDOW_GUI_NORMAL, WND_PROP_VISIBLE = 0, 256, 16, 4
    EVENT_MOUSEMOVE, EVENT_LBUTTONDOWN = 0, 1

    def __init__(self, rect=(0, 0, 900, 640), visible=(1.0,), keys=()):
        self.rect, self.visible, self.keys, self.shown, self.mouse = rect, list(visible), list(keys), [], None

    def namedWindow(self, name, flags=0): self.flags = flags
    def resizeWindow(self, name, w, h): self.resized = (w, h)
    def moveWindow(self, name, x, y): pass
    def setMouseCallback(self, name, fn): self.mouse = fn
    def getWindowImageRect(self, name): return self.rect
    def imshow(self, name, img): self.shown.append(img)
    def waitKeyEx(self, delay): return self.keys.pop(0) if self.keys else -1
    def destroyAllWindows(self): self.destroyed = True

    def getWindowProperty(self, name, prop):
        if isinstance(self.visible[0], Exception):
            raise self.visible[0]
        return self.visible.pop(0) if len(self.visible) > 1 else self.visible[0]


def test_the_window_is_drawn_for_its_own_size_and_follows_it():
    cv = FakeCv()
    win = ui.Window(cv)
    assert cv.flags == 256 | 16, "resizable, and the picture fills the window instead of keeping its own shape"
    view = ui.View(state="live", picture=PICTURE)
    win.show(view)
    assert cv.shown[-1].shape == (640, 900, 3)
    cv.rect = (10, 10, 1500, 900)                            # the user enlarged the window
    win.show(view)
    assert cv.shown[-1].shape == (900, 1500, 3)
    cv.rect = (0, 0, 0, 0)                                   # minimised: keep the last size
    win.show(view)
    assert cv.shown[-1].shape == (900, 1500, 3)
    cv.getWindowImageRect = lambda name: (_ for _ in ()).throw(RuntimeError("not supported"))
    win.show(view)
    assert cv.shown[-1].shape == (900, 1500, 3)


def test_clicks_and_keys_arrive_as_keys():
    cv = FakeCv(keys=[ord("m"), 0x25 << 16])
    win = ui.Window(cv)
    win.show(ui.View(state="live", picture=PICTURE))
    assert win.key(1) == "m" and win.key(1) == "left" and win.key(1) is None
    x0, y0, x1, y1, key = win.screen.buttons[-1]
    cv.mouse(cv.EVENT_MOUSEMOVE, x0 + 3, y0 + 3, 0, None)
    assert win.pointer == (x0 + 3, y0 + 3)
    cv.mouse(cv.EVENT_LBUTTONDOWN, x0 + 3, y0 + 3, 0, None)
    cv.mouse(cv.EVENT_LBUTTONDOWN, 1, 1, 0, None)            # beside every button: nothing
    assert win.key(1) == key == "q" and win.key(1) is None


def test_closing_the_window_is_noticed_only_where_the_system_can_tell():
    win = ui.Window(FakeCv(visible=[1.0, 1.0, 0.0]))
    assert [win.closed(), win.closed(), win.closed()] == [False, False, True]
    assert not any(ui.Window(FakeCv(visible=[-1.0])).closed() for _ in range(3))
    assert not any(ui.Window(FakeCv(visible=[RuntimeError("no")])).closed() for _ in range(3))


def test_opening_size():
    assert ui.default_size(None) == (ui.BASE_W, ui.BASE_H)
    w, h = ui.default_size((1920, 1080))
    assert 1200 <= w <= 1500 and 780 <= h <= 890
    screen = ui.Screen()
    screen.render(ui.View(state="read", picture=PICTURE, result=fraction_result()), (w, h))
    x0, y0, x1, y1 = screen._pic
    assert x1 - x0 >= 0.93 * w, "at the opening size the photo spans the window, also after a reading"
    assert ui.default_size((1366, 768))[1] <= 0.82 * 768 + 1
    assert ui.default_size((640, 480)) == (ui.MIN_W, ui.MIN_H)
