"""The app's window, drawn as one picture that always fits the window.

The first window was 640 pixels wide whatever the screen, with two or three lines of small
text under the photo; the list of keys ran off its right edge. This module draws the whole
window afresh for the size it has (drag a corner, or maximise it):

  header    the state (LIVE, READING, EDITING), the mode, the number of lines in the document,
            and buttons for text size and for a light or dark window
  photo     what the camera sees, as large as the window allows, with four marks for its centre;
            after a reading, one box per symbol with its name
  one line  what the last key did (line added, saved, does not compile, ...)
  panel     only after a reading: the LaTeX, a typeset preview of it, and what to check
  footer    the keys that work right now; each of them can also be clicked

Rules the drawing keeps to:
  * few words: a state is one word, a button is a key and one word, and what the keys
    already say is not said again in sentences;
  * no text is cut off: text wraps or shrinks, and rows of buttons flow onto further rows;
  * nothing is told by colour alone: a box that is worth checking is dashed and its name
    ends in a question mark, every state and message is also written out;
  * text and background differ by a contrast of at least 4.5 to 1 in both themes;
  * every action has a key and a button.

Nothing in this module reads a photograph or changes a reading. It only draws what
pipeline.recognize found and tells pipeline.main which key was pressed.
"""
from __future__ import annotations

import importlib.util
import io
import json
import logging
import re
import threading
import time
import traceback
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

import config

WINDOW = "camera to latex"
BASE_W, BASE_H = 1100, 700      # the window the sizes below were chosen for; everything scales from it
MIN_W, MIN_H = 600, 440         # a smaller window shows this picture shrunk
TEXT_SCALES = (0.8, 0.9, 1.0, 1.15, 1.3, 1.5)
MODE_NAMES = {"auto": "Auto", "text": "Text", "math": "Math"}

# Colours as (red, green, blue). The three box colours lie on the photo (dark ink on light paper)
# and are the same in both themes; they come from the Okabe-Ito palette, which stays apart for
# readers who do not tell red from green.
BOX = {"sure": (0, 110, 82), "check": (170, 54, 0), "bar": (0, 92, 184)}
PALETTES = {
    "dark": dict(bg=(18, 20, 26), panel=(30, 34, 43), well=(8, 9, 12), edge=(72, 79, 96),
                 text=(240, 243, 248), dim=(178, 186, 200), on_fill=(12, 14, 18),
                 accent=(86, 180, 233), ok=(64, 201, 151), warn=(240, 180, 60), error=(255, 138, 118),
                 edit=(221, 160, 200), key=(50, 56, 70), key_edge=(120, 130, 150),
                 paper=(255, 255, 255), ink=(20, 20, 20)),
    "light": dict(bg=(243, 244, 247), panel=(255, 255, 255), well=(214, 218, 225), edge=(150, 158, 172),
                  text=(22, 24, 29), dim=(74, 82, 96), on_fill=(255, 255, 255),
                  accent=(0, 92, 158), ok=(0, 108, 78), warn=(140, 82, 0), error=(176, 38, 20),
                  edit=(124, 46, 98), key=(228, 231, 237), key_edge=(120, 128, 142),
                  paper=(255, 255, 255), ink=(20, 20, 20)),
}

HELP_KEYS = (
    ("SPACE", "Read the line in view"),
    ("A / ENTER", "Accept the reading"),
    ("E", "Edit the reading"),
    ("R", "Retry"),
    ("M", "Mode: auto, text or math"),
    ("U", "Undo the last line"),
    ("P", "Build and open the PDF"),
    ("S", "Save the photo"),
    ("+ / -", "Text size"),
    ("T", "Light or dark"),
    ("H", "Help"),
    ("Q", "Quit (ESC goes one step back)"),
)
HELP_TIPS = (
    "Solid box: sure. Dashed box with a question mark: check it. Blue box: fraction bar.",
    "The picture updates about once a second: hold the page still.",
)


# ------------------------------------------------------------------ colour and fonts ---
def contrast(a, b) -> float:
    """Contrast ratio of two colours as WCAG 2 defines it (1 = none, 21 = black on white)."""
    def lum(c):
        ch = [(v / 255.0) / 12.92 if v / 255.0 <= 0.03928 else ((v / 255.0 + 0.055) / 1.055) ** 2.4 for v in c]
        return 0.2126 * ch[0] + 0.7152 * ch[1] + 0.0722 * ch[2]
    hi, lo = sorted((lum(a), lum(b)), reverse=True)
    return (hi + 0.05) / (lo + 0.05)


_FONT_FILES = {
    "regular": ("segoeui.ttf", "arial.ttf", "Arial.ttf", "Helvetica.ttc", "DejaVuSans.ttf",
                "LiberationSans-Regular.ttf"),
    "bold": ("segoeuib.ttf", "arialbd.ttf", "Arial Bold.ttf", "DejaVuSans-Bold.ttf", "LiberationSans-Bold.ttf"),
    "mono": ("consola.ttf", "cour.ttf", "Menlo.ttc", "DejaVuSansMono.ttf", "LiberationMono-Regular.ttf"),
}
_BUNDLED = {"regular": "DejaVuSans.ttf", "bold": "DejaVuSans-Bold.ttf", "mono": "DejaVuSansMono.ttf"}


@lru_cache(maxsize=None)
def _font_path(kind: str):
    """A font file for this kind of text: the system's own, else the one matplotlib brings."""
    for name in _FONT_FILES[kind]:
        try:
            ImageFont.truetype(name, 12)
            return name
        except OSError:
            continue
    try:
        spec = importlib.util.find_spec("matplotlib")
        path = Path(spec.origin).parent / "mpl-data" / "fonts" / "ttf" / _BUNDLED[kind]
        if path.exists():
            return str(path)
    except Exception:
        pass
    return None


@lru_cache(maxsize=512)
def font(kind: str, px: int):
    path = _font_path(kind)
    if path:
        return ImageFont.truetype(path, int(px))
    try:
        return ImageFont.load_default(int(px))
    except TypeError:                       # Pillow before 10.1: one small built-in size only
        return ImageFont.load_default()


def text_w(f, text: str) -> float:
    try:
        return float(f.getlength(text))
    except AttributeError:
        return float(f.getbbox(text)[2])


def line_h(f) -> int:
    try:
        ascent, descent = f.getmetrics()
        return int(ascent + descent)
    except AttributeError:
        box = f.getbbox("Ag")
        return int(box[3] - box[1]) + 2


# ------------------------------------------------------------------ text that fits ---
def wrap_words(text: str, f, max_w: float) -> list:
    """Break a sentence into lines no wider than max_w; a word that is too long is split."""
    lines, cur = [], ""
    for word in text.split():
        trial = word if not cur else cur + " " + word
        if text_w(f, trial) <= max_w:
            cur = trial
            continue
        if cur:
            lines.append(cur)
        cur = word
        while text_w(f, cur) > max_w and len(cur) > 1:
            n = len(cur) - 1
            while n > 1 and text_w(f, cur[:n]) > max_w:
                n -= 1
            lines.append(cur[:n])
            cur = cur[n:]
    if cur:
        lines.append(cur)
    return lines


_TIME_NOTE = re.compile(r"^\d+(\.\d+)? m?s$")        # the note that says how long the reading took
_ATOM = re.compile(r"\\[A-Za-z]+|\\.|\s+|[^\\\s]")


def wrap_latex(text: str, f, max_w: float) -> list:
    """Break LaTeX source into lines no wider than max_w without splitting a command
    (a command wider than a whole line is split, as there is no other way)."""
    lines, cur = [], ""
    for atom in _ATOM.findall(text):
        if atom.isspace():
            atom = " "
            if not cur:
                continue
        if cur and text_w(f, cur + atom) > max_w:
            lines.append(cur.rstrip())
            cur = ""
            if atom == " ":
                continue
        cur += atom
        while text_w(f, cur) > max_w and len(cur) > 1:
            n = len(cur) - 1
            while n > 1 and text_w(f, cur[:n]) > max_w:
                n -= 1
            lines.append(cur[:n])
            cur = cur[n:]
    if cur.strip():
        lines.append(cur.rstrip())
    return lines


def wrap_chars(text: str, f, max_w: float) -> list:
    """Lines of an edit box as (start index, text): every character stays, so a cursor can be placed."""
    out, start = [], 0
    while start < len(text):
        n = len(text) - start
        while n > 1 and text_w(f, text[start:start + n]) > max_w:
            n -= 1
        out.append((start, text[start:start + n]))
        start += n
    return out or [(0, "")]


def ellipsis(text: str, f, max_w: float) -> str:
    if text_w(f, text) <= max_w:
        return text
    while len(text) > 1 and text_w(f, text + " ...") > max_w:
        text = text[:-1]
    return text.rstrip() + " ..."


# ------------------------------------------------------------------ keys ---
_VK = {0x25: "left", 0x27: "right", 0x26: "up", 0x28: "down", 0x24: "home", 0x23: "end",
       0x2E: "delete", 0x70: "f1"}                                        # Windows virtual keys
_KEYSYM = {0xFF51: "left", 0xFF53: "right", 0xFF52: "up", 0xFF54: "down", 0xFF50: "home", 0xFF57: "end",
           0xFFFF: "delete", 0xFFBE: "f1", 0xFF8D: "\r",                  # X11 (Linux)
           0xF702: "left", 0xF703: "right", 0xF700: "up", 0xF701: "down", 0xF729: "home", 0xF72B: "end",
           0xF728: "delete", 0xF704: "f1"}                                # macOS


def decode_key(code):
    """What cv2.waitKeyEx returned -> one character, or a name such as 'left', or None for no key.

    Windows sends characters as they are typed and other keys as their virtual key code times
    65536; Linux sends key symbols, with the state of Shift and NumLock above the low 16 bits.
    """
    if code is None or code < 0:
        return None
    low = code & 0xFFFF
    if low == 0:
        return _VK.get((code >> 16) & 0xFF)
    if low in _KEYSYM:
        return _KEYSYM[low]
    if low >= 0xFF00:
        c = low & 0xFF
        return chr(c) if c in (8, 9, 10, 13, 27) else None
    if low == 127:
        return "\x08"
    if low >= 255:
        return None
    return chr(low)


@dataclass
class LineEditor:
    """The line being corrected in the window: its text and where the cursor stands."""
    text: str = ""
    cursor: int = 0

    def __post_init__(self):
        self.cursor = min(max(self.cursor, 0), len(self.text))

    def key(self, k: str):
        """Apply one key. Returns 'accept' (ENTER), 'cancel' (ESC) or None."""
        if k in ("\r", "\n"):
            return "accept"
        if k == "\x1b":
            return "cancel"
        if k == "\x08":
            if self.cursor:
                self.text = self.text[:self.cursor - 1] + self.text[self.cursor:]
                self.cursor -= 1
        elif k == "delete":
            self.text = self.text[:self.cursor] + self.text[self.cursor + 1:]
        elif k == "left":
            self.cursor = max(0, self.cursor - 1)
        elif k == "right":
            self.cursor = min(len(self.text), self.cursor + 1)
        elif k in ("home", "up"):
            self.cursor = 0
        elif k in ("end", "down"):
            self.cursor = len(self.text)
        elif len(k) == 1 and " " <= k <= "~":
            self.text = self.text[:self.cursor] + k + self.text[self.cursor:]
            self.cursor += 1
        return None


class Notice:
    """The message under the panel: what the last key did. It goes away after a few seconds."""

    def __init__(self):
        self.text, self.level, self.until = "", "info", 0.0

    def say(self, text: str, level: str = "info", seconds: float = 7.0) -> None:
        self.text, self.level, self.until = text, level, time.time() + seconds

    def clear(self) -> None:
        self.text = ""

    def current(self):
        if self.text and time.time() > self.until:
            self.text = ""
        return self.text, self.level


# ------------------------------------------------------------------ typeset preview ---
_TEXT_ESCAPES = (("\\textasciitilde{}", "~"), ("\\textasciicircum{}", "^"),
                 ("\\textasciigrave{}", "`"), ("\\textquotedbl{}", '"'), ("\\textbar{}", "|"),
                 ("\\textless{}", "<"), ("\\textgreater{}", ">"), ("\\textdegree{}", "\u00b0"),
                 ("\\textperiodcentered{}", "\u00b7"), ("\\texttimes{}", "\u00d7"),
                 ("\\#", "#"), ("\\%", "%"), ("\\&", "&"), ("\\_", "_"), ("\\{", "{"), ("\\}", "}"))


def typeset(latex: str, mode: str, dpi: int = 300):
    """A picture of the line roughly as the PDF will show it: black on white, or None.

    Drawn by matplotlib's own math typesetter, which needs no TeX and takes a few
    milliseconds. It is a preview only; the PDF is made by pdflatex as before. Lines that
    this typesetter cannot draw give None, and the window then shows the LaTeX alone.
    """
    s = (latex or "").strip()
    if not s:
        return None
    try:
        import matplotlib
        from matplotlib import mathtext, rc_context
        from matplotlib.font_manager import FontProperties
    except Exception:
        return None
    if mode == "math":
        if "\\text" in s or "\\ensuremath" in s:
            return None
        s = "$" + s.replace("\\frac", "\\dfrac") + "$"
    else:
        if "\\ensuremath" in s:
            return None
        s = s.replace("\\$", "\x00").replace("\\textbackslash{}", "\x01")
        for tex, char in _TEXT_ESCAPES:
            s = s.replace(tex, char)
        if "\\" in s:
            return None                      # a command this preview does not know
        s = s.replace("$", "\\$").replace("\x00", "\\$").replace("\x01", "\\")
    log = logging.getLogger("matplotlib.mathtext")
    level = log.level
    log.setLevel(logging.ERROR)
    try:
        buf = io.BytesIO()
        with rc_context({"mathtext.fontset": "cm"}):
            mathtext.math_to_image(s, buf, prop=FontProperties(family="serif", size=12), dpi=dpi, format="png")
        img = np.asarray(Image.open(io.BytesIO(buf.getvalue())).convert("RGB"))
    except Exception:
        return None
    finally:
        log.setLevel(level)
    return img if img.ndim == 3 and min(img.shape[:2]) >= 2 else None


class Previewer:
    """Typesets previews on a thread of its own, so that the window never waits for one.

    get() answers at once: the picture if it is ready, False if the line cannot be drawn,
    None while it is being prepared (ask again on the next frame).
    """

    def __init__(self, draw=typeset):
        self._draw = draw
        self._lock = threading.Lock()
        self._done: dict = {}
        self._want = None
        self._wake = threading.Event()
        self._thread = None

    def get(self, latex: str, mode: str):
        key = ((latex or "").strip(), mode)
        if not key[0]:
            return False
        with self._lock:
            if key in self._done:
                return self._done[key]
            self._want = key
            if self._thread is None:
                self._thread = threading.Thread(target=self._run, daemon=True)
                self._thread.start()
        self._wake.set()
        return None

    def _run(self):
        while True:
            self._wake.wait()
            self._wake.clear()
            with self._lock:
                key = self._want
                if key is None or key in self._done:
                    continue
            try:
                img = self._draw(*key)
            except Exception:
                img = None
            with self._lock:
                if len(self._done) > 200:
                    self._done.clear()
                self._done[key] = img if img is not None else False
            self._wake.set()                # the wanted line may have changed meanwhile


# ------------------------------------------------------------------ what to show ---
@dataclass
class View:
    """Everything the window shows. pipeline.main fills it in; Screen draws it."""
    state: str = "live"          # live | read | edit | show (saved photos, one after the other)
    mode: str = "auto"           # the mode setting: auto | text | math
    lines: int = 0               # lines in the document
    last: str = ""               # LaTeX of the line accepted last
    picture: object = None       # the picture the pipeline works on (pipeline.preprocess.orient)
    result: object = None        # the LineResult of that picture, once it has been read
    preview: object = None       # typeset picture; None = not ready yet; False = cannot be drawn
    message: str = ""
    level: str = "info"          # info | ok | warn | error
    text: str = ""               # edit: the line as it stands
    cursor: int = 0              # edit: where the cursor is
    camera: str = ""             # live: why no new picture arrives, '' if all is well
    fresh: bool = False          # live: a new picture arrived a moment ago
    text_scale: float = 1.0
    theme: str = "dark"
    help: bool = False
    title: str = ""              # show: name of the photo


@dataclass
class Hint:
    key: str                     # what the key cap says
    label: str                   # what the key does
    send: str                    # the key that a click on it stands for
    primary: bool = False


def hints(view: View) -> list:
    """The keys that do something in this state, most useful first."""
    if view.state == "edit":
        return [Hint("ENTER", "Accept", "\r", True), Hint("ESC", "Cancel", "\x1b")]
    if view.state == "show":
        return [Hint("SPACE", "Next", " ", True), Hint("H", "Help", "h"), Hint("Q", "Stop", "q")]
    if view.state == "read":
        out = [Hint("A", "Accept", "a", True), Hint("E", "Edit", "e"), Hint("R", "Retry", "r"),
               Hint("M", "Mode", "m"), Hint("S", "Save", "s")]
    else:
        out = [Hint("SPACE", "Read", " ", True), Hint("M", "Mode", "m")]
        if view.lines:
            out += [Hint("U", "Undo", "u"), Hint("P", "PDF", "p")]
        out.append(Hint("S", "Save", "s"))
    return out + [Hint("H", "Help", "h"), Hint("Q", "Quit", "q")]


def symbol_label(sym, mode: str = "math") -> str:
    """The name written over a symbol's box: the LaTeX it was read as."""
    name = sym.member or sym.cls or ""
    try:
        from pipeline.symbols import load_symbols
        table = load_symbols()
        if name in table.members:
            member = table.members[name]
        elif name in table.class_members:
            member = table.default_member(name)
        else:
            member = None
        if member is not None:
            name = (member.latex_text if mode == "text" and member.latex_text else member.latex_math) or name
    except Exception:
        pass
    name = name.replace("{}", "")
    return name if len(name) <= 12 else name[:11] + "."


def photo_share(text_scale: float) -> float:
    """The part of the window's height the photo keeps at least: a third, less when larger text is asked for."""
    return min(0.30, max(0.16, 0.30 - 0.5 * (text_scale - 1.0)))


def _flow(widths, x0: int, y0: int, max_w: int, h: int, gap: int):
    """Places boxes of the given widths left to right, on further rows when a row is full."""
    x, y, places = x0, y0, []
    for w in widths:
        if x > x0 and x + w > x0 + max_w:
            x, y = x0, y + h + gap
        places.append((x, y))
        x += w + gap
    return places, (y - y0) + h


def _dashed(d, box, color, width: int, dash: int, gap: int) -> None:
    x0, y0, x1, y1 = box
    for a, b, fixed, across in ((x0, x1, y0, True), (x0, x1, y1, True), (y0, y1, x0, False), (y0, y1, x1, False)):
        p = a
        while p < b:
            q = min(p + dash, b)
            d.line([(p, fixed), (q, fixed)] if across else [(fixed, p), (fixed, q)], fill=color, width=width)
            p = q + gap


def annotate(picture, result, size, scale: float = 1.0) -> Image.Image:
    """The picture at the given size with a box and a name for every symbol that was read."""
    w, h = int(size[0]), int(size[1])
    g = np.asarray(picture)
    if g.ndim == 3:
        g = cv2.cvtColor(g, cv2.COLOR_BGR2GRAY)
    img = Image.fromarray(cv2.resize(g, (w, h), interpolation=cv2.INTER_CUBIC)).convert("RGB")
    if result is None:
        return img
    d = ImageDraw.Draw(img)
    fx, fy = w / g.shape[1], h / g.shape[0]
    f = font("regular", max(11, int(round(13 * scale))))
    lh, pad = line_h(f), max(2, int(round(3 * scale)))
    thin, thick = max(2, int(round(2 * scale))), max(3, int(round(3 * scale)))
    boxes = []                                      # never thinner than one pixel, however small the picture
    for q in result.symbols:
        bx, by = int(q.box.x0 * fx), int(q.box.y0 * fy)
        boxes.append((bx, by, max(bx, int(q.box.x1 * fx) - 1), max(by, int(q.box.y1 * fy) - 1)))
    placed = []                                     # labels drawn so far

    def clear_of(rect, own) -> bool:
        if rect[0] < 0 or rect[1] < 0 or rect[2] > w or rect[3] > h:
            return False
        return not any(o is not own and rect[0] < o[2] + 2 and o[0] < rect[2] + 2 and rect[1] < o[3] + 2
                       and o[1] < rect[3] + 2 for o in boxes + placed)

    for s, box in sorted(zip(result.symbols, boxes), key=lambda pair: pair[1][0]):
        rim = (box[0] - 1, box[1] - 1, box[2] + 1, box[3] + 1)
        if s.kind == "fracbar":
            d.rectangle(rim, outline=(255, 255, 255), width=1)
            d.rectangle(box, outline=BOX["bar"], width=thin)
            continue
        color = BOX["check"] if s.flagged else BOX["sure"]
        if s.flagged:
            _dashed(d, box, color, thick, max(6, int(8 * scale)), max(4, int(5 * scale)))
        else:
            d.rectangle(rim, outline=(255, 255, 255), width=1)
            d.rectangle(box, outline=color, width=thin)
        label = symbol_label(s, getattr(result, "mode", "math")) + (" ?" if s.flagged else "")
        if not label.strip():
            continue
        tw, th = int(text_w(f, label)) + 2 * pad, lh + 1
        x0, y0, x1, y1 = box
        spots = [(x0, y0 - th - 3), (x0, y1 + 4), (x1 + 4, y0), (x0 - tw - 4, y0), (x0, y0 - 2 * th - 6),
                 (x1 + 4, y1 - th), (x0 - tw - 4, y1 - th), (x0, y1 + th + 7)]
        spot = next(((x, y) for x, y in spots if clear_of((x, y, x + tw, y + th), box)), None)
        if spot is None:                            # crowded: above the box, kept inside the picture
            spot = (min(max(0, x0), max(0, w - tw)), min(max(0, y0 - th - 3), max(0, h - th)))
        x, y = spot
        placed.append((x, y, x + tw, y + th))
        d.rectangle((x, y, x + tw, y + th), fill=color)
        d.text((x + pad, y), label, font=f, fill=(255, 255, 255))
    return img


# ------------------------------------------------------------------ the picture of the window ---
class Screen:
    """Draws the window. render(view, (width, height)) gives the picture for one frame.

    Everything but the live photo is drawn only when something changed, so a frame costs
    one copy and one resize. After a call, `buttons` lists what can be clicked and `texts`
    every piece of text with its place (the tests check that none is cut off).
    """

    def __init__(self):
        self.buttons: list = []      # (x0, y0, x1, y1, key)
        self.texts: list = []        # (text, x0, y0, x1, y1)
        self.dropped: list = []      # text that found no room (empty unless the window is tiny)
        self.scale = 1.0
        self.limited = False
        self.size = (BASE_W, BASE_H)
        self.modal = False           # the help is open: a click anywhere closes it
        self._key = None
        self._chrome = None
        self._pic = (0, 0, 1, 1)
        self._dot = None
        self._dot_cols = ((0, 0, 0), (0, 0, 0))
        self._pal = PALETTES["dark"]

    # -- public -------------------------------------------------------------------------------
    def render(self, view: View, size, pointer=None) -> np.ndarray:
        W, H = max(int(size[0]), MIN_W), max(int(size[1]), MIN_H)
        hot = self._hot(pointer)
        key = self._state_key(view, W, H, hot)
        if key != self._key:
            self._build(view, W, H, hot)
            self._key = key
        if view.state == "live" and not view.help:
            canvas = self._chrome.copy()
            self._live(canvas, view)
            return canvas
        return self._chrome

    def hit(self, x: float, y: float):
        """The key of the button at this point of the picture, or None."""
        if self.modal:
            return "\x1b"
        for x0, y0, x1, y1, key in self.buttons:
            if x0 <= x < x1 and y0 <= y < y1:
                return key
        return None

    # -- what makes a new drawing necessary ---------------------------------------------------
    def _hot(self, pointer):
        if pointer is None or self.modal:
            return None
        for i, (x0, y0, x1, y1, _) in enumerate(self.buttons):
            if x0 <= pointer[0] < x1 and y0 <= pointer[1] < y1:
                return i
        return None

    @staticmethod
    def _state_key(view: View, W: int, H: int, hot):
        pic = view.picture
        if view.state == "live":
            pic_token = None if pic is None else tuple(np.shape(pic)[:2])
        else:
            pic_token = id(pic)
        res = view.result
        prev = view.preview
        prev_token = prev if prev is None or prev is False else id(prev)
        return (W, H, view.state, view.mode, view.lines, view.last, id(res), getattr(res, "latex", None),
                getattr(res, "mode", None), prev_token, view.message, view.level, view.text, view.cursor,
                view.camera, round(view.text_scale, 2), view.theme, view.help, view.title, pic_token, hot)

    # -- drawing ------------------------------------------------------------------------------
    def _build(self, view: View, W: int, H: int, hot) -> None:
        s0 = min(max(((W / BASE_W) * (H / BASE_H)) ** 0.5, 0.5), 2.6) * view.text_scale
        img = None
        for i in range(16):
            s = s0 * 0.93 ** i
            img, fits = self._draw(view, W, H, s, hot)
            if fits and not self.dropped:
                break
        self.scale, self.size = s, (W, H)
        self.limited = s < s0 * 0.96            # the window is too small for the text size asked for
        self._chrome = np.ascontiguousarray(np.asarray(img)[:, :, ::-1])

    def _text(self, d, xy, text: str, f, fill) -> None:
        d.text(xy, text, font=f, fill=fill)
        w = text_w(f, text)
        self.texts.append((text, xy[0], xy[1], xy[0] + w, xy[1] + line_h(f)))

    def _mid(self, d, x: float, y0: float, h: float, text: str, f, fill) -> float:
        """Text on the middle line of a row; returns the x where it ends."""
        self._text(d, (x, y0 + (h - line_h(f)) / 2.0), text, f, fill)
        return x + text_w(f, text)

    def _draw(self, view: View, W: int, H: int, s: float, hot):
        pal = self._pal = PALETTES.get(view.theme, PALETTES["dark"])
        self.buttons, self.texts, self.dropped, self.modal = [], [], [], False

        def px(n, lo=1):
            return max(lo, int(round(n * s)))

        def fn(kind, size):
            return font(kind, max(11, int(round(size * s))))

        img = Image.new("RGB", (W, H), pal["bg"])
        d = ImageDraw.Draw(img)
        m, gap = px(16), px(10)
        inner = W - 2 * m
        fits = True
        live = view.state == "live"

        # ---- header: title and state on the left; mode, lines and the look of the window on the right
        f_title, f_pill, f_chip, f_small = fn("bold", 22), fn("bold", 13), fn("regular", 15), fn("bold", 13)
        row = px(34, 24)
        state_name, state_col = {"live": ("LIVE", pal["accent"]), "read": ("READING", pal["warn"]),
                                 "edit": ("EDITING", pal["edit"]),
                                 "show": ("PHOTO", pal["accent"])}.get(view.state, ("", pal["accent"]))
        if live and view.camera:
            state_name, state_col = "NO PICTURE", pal["error"]
        title = "Camera to LaTeX"
        pad = px(11, 6)
        dot = px(4, 3) if live else 0                   # live: a dot in the pill marks each new picture
        lead = 2 * dot + px(7) if dot else 0
        pill_w = int(text_w(f_pill, state_name)) + 2 * pad + lead
        left_w = text_w(f_title, title) + px(12) + pill_w
        n = view.lines
        chips = [("Mode: " + MODE_NAMES.get(view.mode, view.mode),
                  "m" if view.state in ("live", "read") else None, f_chip),
                 (f"{n} line" + ("" if n == 1 else "s"), None, f_chip),
                 ("A-", "-", f_small), ("A+", "+", f_small), ("", "t", f_small)]    # "" is the light/dark sign
        if view.state == "edit":
            chips = [(t, None, f) for t, _, f in chips[:2]]                          # letters are typed now
        widths = [row - px(8) if not t else int(text_w(f, t)) + 2 * pad for t, _, f in chips]
        right_w = sum(widths) + px(8) * (len(widths) - 1)
        y = m
        x = self._mid(d, m, y, row, title, f_title, pal["text"]) + px(12)
        d.rounded_rectangle((x, y + px(5), x + pill_w, y + row - px(5)), radius=px(12), fill=state_col)
        self._dot = (int(x + pad + dot), int(y + row / 2), dot) if dot else None
        self._dot_cols = (pal["on_fill"], tuple((a + 2 * b) // 3 for a, b in zip(pal["on_fill"], state_col)))
        self._mid(d, x + pad + lead, y, row, state_name, f_pill, pal["on_fill"])
        if left_w + px(24) + right_w <= inner:
            places = []
            cx = m + inner - right_w
            for w in widths:
                places.append((cx, y))
                cx += w + px(8)
            header_h = row
        else:
            places, used = _flow(widths, m, y + row + px(6), inner, row, px(8))
            header_h = row + px(6) + used
        for (t, key, f), w, (cx, cy) in zip(chips, widths, places):
            is_btn = key in ("-", "+", "t")
            box = (cx, cy + px(4), cx + w, cy + row - px(4))
            hovered = key is not None and hot is not None and hot == len(self.buttons)
            d.rounded_rectangle(box, radius=px(8), fill=pal["key"] if is_btn else pal["panel"],
                                outline=pal["accent"] if hovered else (pal["key_edge"] if is_btn else pal["edge"]),
                                width=px(2) if hovered else 1)
            if t:
                self._mid(d, cx + pad, cy, row, t, f, pal["text"])
            else:                                       # light/dark: a disc with one half filled
                r = px(7, 5)
                disc = (cx + w / 2 - r, cy + row / 2 - r, cx + w / 2 + r, cy + row / 2 + r)
                d.pieslice(disc, -90, 90, fill=pal["text"])
                d.ellipse(disc, outline=pal["text"], width=px(2))
            if key is not None:
                self.buttons.append((box[0], box[1], box[2], box[3], key))
        y += header_h + gap

        # ---- footer: measured now because it stands at the bottom, drawn at the end
        hs = hints(view)
        f_key, f_hint = fn("bold", 13), fn("regular", 15)
        bh, kpad, ipad = px(36, 26), px(8, 5), px(9, 6)
        cap_w = [int(text_w(f_key, h.key)) + 2 * kpad for h in hs]
        hint_w = [ipad + cw + px(8) + int(text_w(f_hint, h.label)) + px(13) for cw, h in zip(cap_w, hs)]
        if max(hint_w) > inner:
            fits = False
        foot_places, footer_h = _flow(hint_w, m, 0, inner, bh, px(8))
        footer_y = H - m - footer_h
        st_h = px(26, 18)

        # ---- the photo gets all the room there is; after a reading the panel under it takes what it needs
        pic = view.picture
        ph, pw_src = (np.shape(pic)[0], np.shape(pic)[1]) if pic is not None else (120, 320)
        ratio = ph / float(pw_src)
        panel_h = 0 if live else max(px(132), self._panel_need(view, inner, px, fn))
        room = footer_y - gap - y - px(4) - st_h - (0 if live else gap + panel_h)
        pic_w, pic_h = inner, int(round(inner * ratio))
        if pic_h > room:
            pic_h = max(1, room)
            pic_w = max(1, int(round(pic_h / ratio)))
        if pic_h < min(int(round(inner * ratio)), max(px(90), int(photo_share(view.text_scale) * H))):
            fits = False
            pic_h = max(pic_h, 40)
            pic_w = max(1, min(inner, int(round(pic_h / ratio))))
        px0 = m + (inner - pic_w) // 2
        d.rectangle((px0, y, px0 + pic_w - 1, y + pic_h - 1), fill=pal["well"])
        self._pic = (px0, y, px0 + pic_w, y + pic_h)
        if live:
            if pic is None:
                f_wait = fn("regular", 17)
                wait = "Waiting for the board ..."
                self._mid(d, m + (inner - text_w(f_wait, wait)) / 2, y, pic_h, wait, f_wait, pal["dim"])
        elif pic is not None:
            img.paste(annotate(pic, view.result, (pic_w, pic_h), min(s, pic_h / 340.0)), (px0, y))
        d.rectangle((px0 - 1, y - 1, px0 + pic_w, y + pic_h), outline=pal["edge"], width=1)
        y += pic_h + px(4)

        # ---- one line under the photo: what the last key did; after a reading, the height of the capitals
        f_st = fn("regular", 15)
        text = view.message
        col = {"ok": pal["ok"], "warn": pal["warn"], "error": pal["error"]}.get(view.level, pal["text"])
        if not text and live and view.camera:
            text, col = "Board: " + view.camera, pal["error"]
        res = view.result
        info = f"Capitals {res.scale:.0f} px" if not live and res is not None and getattr(res, "scale", 0) else ""
        if view.title:
            info = view.title + ("   " + info if info else "")
        info_w = text_w(f_st, info) if info else 0
        if text:
            r = px(4, 3)
            room_w = inner - 2 * r - px(9) - (info_w + px(16) if info else 0)
            f_msg = f_st
            if info and text_w(f_msg, text) > room_w:   # the message matters more than the note beside it
                info, room_w = "", inner - 2 * r - px(9)
            if text_w(f_msg, text) > room_w:
                f_msg = fn("regular", 12)
                if text_w(f_msg, text) > room_w:
                    if view.message:
                        self.dropped.append(text)
                    text = ellipsis(text, f_msg, room_w)
            d.ellipse((m + 1, y + st_h / 2 - r, m + 1 + 2 * r, y + st_h / 2 + r), fill=col)
            self._mid(d, m + 2 * r + px(9), y, st_h, text, f_msg, col)
        if info:
            self._mid(d, m + inner - info_w, y, st_h, info, f_st, pal["dim"])
        y += st_h

        # ---- after a reading: the LaTeX and its preview
        if not live:
            panel = (m, y + gap, m + inner, footer_y - gap)
            d.rounded_rectangle(panel, radius=px(10), fill=pal["panel"], outline=pal["edge"], width=1)
            self._panel(d, img, view, panel, s, pal, px, fn)

        # ---- footer
        for h, cw, w, (bx, by) in zip(hs, cap_w, hint_w, foot_places):
            by += footer_y
            hovered = hot is not None and hot == len(self.buttons)
            fill = pal["accent"] if h.primary else pal["panel"]
            d.rounded_rectangle((bx, by, bx + w, by + bh), radius=px(9), fill=fill,
                                outline=pal["text"] if hovered else (pal["accent"] if h.primary else pal["edge"]),
                                width=px(2) if hovered else 1)
            cap = (bx + ipad, by + px(6, 4), bx + ipad + cw, by + bh - px(6, 4))
            d.rounded_rectangle(cap, radius=px(5), fill=pal["on_fill"] if h.primary else pal["key"],
                                outline=None if h.primary else pal["key_edge"], width=1)
            self._mid(d, cap[0] + kpad, by, bh, h.key, f_key, pal["accent"] if h.primary else pal["text"])
            self._mid(d, cap[2] + px(8), by, bh, h.label, f_hint, pal["on_fill"] if h.primary else pal["text"])
            self.buttons.append((bx, by, bx + w, by + bh, h.send))

        if view.help:
            img = self._help(img, W, H, s, pal, px, fn)
        return img, fits

    @staticmethod
    def _warnings(view: View) -> list:
        """What deserves a look before the reading is accepted. The other notes stay in PowerShell."""
        res = view.result
        if view.state == "edit" or res is None:
            return []
        out = []
        names = [symbol_label(sym, res.mode) for sym in res.symbols if sym.flagged]
        if names:
            out.append("Check: " + "  ".join(names[:8]) + (" ..." if len(names) > 8 else ""))
        if getattr(res, "cut_off", False) or any("edge" in n or "missing" in n for n in res.notes):
            out.append("Line may be cut off at the edge")
        return out

    def _panel_need(self, view: View, inner: int, px, fn) -> int:
        """The height the panel needs for the LaTeX and its warnings (the photo gets the rest)."""
        width = inner - 2 * px(14, 8)
        f_label, f_note, f_src = fn("bold", 12), fn("regular", 15), fn("mono", 24)
        col = int(width * 0.56) - px(10) if width >= px(600) else width
        text = view.text if view.state == "edit" else (getattr(view.result, "latex", "") or "")
        lines = sum(len(wrap_words(t, f_note, col - px(16))) for t in self._warnings(view))
        need = 2 * px(10, 6) + line_h(f_label) + px(6)
        need += min(3, max(1, len(wrap_latex(text, f_src, col)))) * (line_h(f_src) + 2)
        need += 2 * px(8, 4) if view.state == "edit" else 0
        return need + (lines * (line_h(f_note) + 2) + px(6) if lines else 0)

    def _panel(self, d, img, view: View, panel, s: float, pal, px, fn) -> None:
        """The LaTeX that was read (or the edit box), its warnings, and the typeset preview."""
        pad = px(14, 8)
        x0, y0, x1, y1 = panel[0] + pad, panel[1] + px(10, 6), panel[2] - pad, panel[3] - px(10, 6)
        f_label, f_note = fn("bold", 12), fn("regular", 15)
        res = view.result
        editing = view.state == "edit"
        lh = line_h(f_label)
        beside = (x1 - x0) >= px(600) and (y1 - y0) <= 0.5 * (x1 - x0)     # preview beside the LaTeX ...
        below = not beside and (y1 - y0) >= px(250)                          # ... or under it, in a tall panel
        left_x1 = x0 + int((x1 - x0) * 0.56) - px(10) if beside else x1
        full_y1 = y1
        if below:
            y1 = y0 + int((full_y1 - y0) * 0.5) - px(8)

        # the LaTeX, or the box it is edited in
        mode = str(getattr(res, "mode", view.mode)).upper()
        self._text(d, (x0, y0), ("EDIT" if editing else "LATEX") + " \u00b7 " + mode, f_label,
                   pal["edit"] if editing else pal["dim"])
        y = y0 + lh + px(6)
        note_lines = []                             # (first line of its warning, text)
        for n in self._warnings(view):
            note_lines += [(i == 0, ln) for i, ln in enumerate(wrap_words(n, f_note, left_x1 - x0 - px(16)))]
        nlh = line_h(f_note) + 2
        max_notes = max(0, int(y1 - y - line_h(fn("mono", 14)) - 2 - px(6)) // nlh)
        if len(note_lines) > max_notes:
            self.dropped.append("warnings")
            note_lines = note_lines[:max_notes]
        src_h = y1 - y - len(note_lines) * nlh - (px(6) if note_lines else 0)
        text = view.text if editing else (res.latex if res is not None else "")
        box_pad = px(8, 4) if editing else 0
        src_w = left_x1 - x0 - 2 * box_pad
        chosen = None
        for size in (34, 30, 26, 23, 20, 18, 16, 14):
            f_src = fn("mono", size)
            lines = wrap_chars(text, f_src, src_w) if editing else [(0, ln) for ln in wrap_latex(text, f_src, src_w)]
            if len(lines) * (line_h(f_src) + 2) + 2 * box_pad <= src_h:
                chosen = (f_src, lines)
                break
        if chosen is None:
            self.dropped.append(text)
            keep = max(1, int((src_h - 2 * box_pad) // (line_h(f_src) + 2)))
            lines = lines[:keep]
            if not editing and lines:
                lines[-1] = (lines[-1][0], ellipsis(lines[-1][1] + " ...", f_src, src_w))
            chosen = (f_src, lines)
        f_src, lines = chosen
        slh = line_h(f_src) + 2
        if editing:
            d.rounded_rectangle((x0, y, left_x1, y + len(lines) * slh + 2 * box_pad), radius=px(6),
                                fill=pal["bg"], outline=pal["edit"], width=px(2))
        ty = y + box_pad
        if not text and not editing:
            self._text(d, (x0, ty), "Nothing was read", fn("regular", 17), pal["warn"])
        for start, ln in lines:
            self._text(d, (x0 + box_pad, ty), ln, f_src, pal["text"])
            if editing and start <= view.cursor <= start + len(ln) and \
                    (view.cursor < start + len(ln) or (start, ln) == lines[-1]):
                cx = x0 + box_pad + text_w(f_src, ln[:view.cursor - start])
                d.rectangle((cx, ty + 1, cx + px(2), ty + slh - 3), fill=pal["edit"])
            ty += slh
        ny = y1 - len(note_lines) * nlh
        for first, ln in note_lines:
            if first:
                r = px(3, 2)
                d.ellipse((x0, ny + nlh / 2 - r, x0 + 2 * r, ny + nlh / 2 + r), fill=pal["warn"])
            self._text(d, (x0 + px(14), ny), ln, f_note, pal["warn"])
            ny += nlh

        # the typeset preview on a sheet of paper, beside the LaTeX or under it
        if not (beside or below):
            return
        rx0, ry0 = (left_x1 + px(20), y0) if beside else (x0, y1 + px(16))
        self._text(d, (rx0, ry0), "PREVIEW", f_label, pal["dim"])
        paper = (rx0, ry0 + lh + px(6), x1, full_y1)
        d.rounded_rectangle(paper, radius=px(6), fill=pal["paper"], outline=pal["edge"], width=1)
        prev = view.preview
        pw, ph = paper[2] - paper[0] - 2 * px(12), paper[3] - paper[1] - 2 * px(8)
        if isinstance(prev, np.ndarray) and pw > 8 and ph > 8:
            k = min(pw / prev.shape[1], ph / prev.shape[0], 0.62 * s)
            w, h = max(1, int(prev.shape[1] * k)), max(1, int(prev.shape[0] * k))
            small = cv2.resize(prev, (w, h), interpolation=cv2.INTER_AREA if k < 1 else cv2.INTER_CUBIC)
            img.paste(Image.fromarray(small), (paper[0] + (paper[2] - paper[0] - w) // 2,
                                               paper[1] + (paper[3] - paper[1] - h) // 2))
        elif text:                                   # being prepared, or a line this preview cannot draw
            f_wait = fn("regular", 14)
            self._text(d, (paper[0] + px(12), paper[1] + px(8)), "..." if prev is None else "No preview", f_wait,
                       (90, 96, 108))

    def _help(self, img, W: int, H: int, s: float, pal, px, fn):
        """The list of keys over the dimmed window. A key or a click closes it."""
        img = Image.blend(img, Image.new("RGB", (W, H), pal["bg"]), 0.86)
        d = ImageDraw.Draw(img)
        self.buttons, self.modal = [], True
        m = px(26, 12)
        card = (m, m, W - m, H - m)
        d.rounded_rectangle(card, radius=px(12), fill=pal["panel"], outline=pal["edge"], width=1)
        x0, x1, bottom = card[0] + px(22, 10), card[2] - px(22, 10), card[3] - px(16, 8)
        close = "Any key or a click closes this"
        fitted = False
        for tips in (HELP_TIPS, ()):                    # a very small window shows the keys without the tips
            for scale in (1.35, 1.25, 1.15, 1.08, 1.0, 0.92, 0.85, 0.78, 0.72, 0.66, 0.6, 0.55, 0.5):
                f_head = font("bold", max(13, int(24 * s * scale)))
                f_key = font("bold", max(11, int(15 * s * scale)))
                f_txt = font("regular", max(11, int(15 * s * scale)))
                key_w = max(text_w(f_key, k) for k, _ in HELP_KEYS) + px(18)
                rows = []                               # (kind, key, text)
                for k, t in HELP_KEYS:
                    for i, ln in enumerate(wrap_words(t, f_txt, x1 - x0 - key_w)):
                        rows.append(("key", k if i == 0 else "", ln))
                if tips:
                    rows.append(("gap", "", ""))
                for t in tips:
                    for i, ln in enumerate(wrap_words(t, f_txt, x1 - x0 - px(16))):
                        rows.append(("tip", "-" if i == 0 else "", ln))
                rh = line_h(f_txt) + max(2, int(5 * s * scale))
                need = line_h(f_head) + px(10) + rh * len(rows) + px(8) + line_h(f_txt)
                if need <= bottom - card[1] - px(14, 8):
                    fitted = True
                    break
            if fitted:
                break
        y = card[1] + px(14, 8)
        self._text(d, (x0, y), "Keys", f_head, pal["text"])
        y += line_h(f_head) + px(10)
        for kind, k, t in rows:
            if y + rh > bottom - line_h(f_txt) - px(6):
                self.dropped.append("help")
                break
            if kind == "key":
                if k:
                    self._text(d, (x0, y), k, f_key, pal["accent"])
                self._text(d, (x0 + key_w, y), t, f_txt, pal["text"])
            elif kind == "tip":
                if k:
                    self._text(d, (x0, y), k, f_txt, pal["dim"])
                self._text(d, (x0 + px(16), y), t, f_txt, pal["dim"])
            y += rh
        self._text(d, (x0, bottom - line_h(f_txt)), ellipsis(close, f_txt, x1 - x0), f_txt, pal["accent"])
        return img

    def _live(self, canvas: np.ndarray, view: View) -> None:
        """What changes with every frame: the photo with its four centre marks, and the dot for a new picture."""
        x0, y0, x1, y1 = self._pic
        pic = view.picture
        if pic is not None and x1 - x0 > 8 and y1 - y0 > 8:
            g = np.asarray(pic)
            big = cv2.resize(g, (x1 - x0, y1 - y0), interpolation=cv2.INTER_CUBIC)
            if big.ndim == 2:
                big = cv2.cvtColor(big, cv2.COLOR_GRAY2BGR)
            w, h = x1 - x0, y1 - y0
            t, thick = max(6, w // 50), max(1, int(round(1.5 * self.scale)))
            marks = (((0, h // 2), (t, h // 2)), ((w - 1 - t, h // 2), (w - 1, h // 2)),
                     ((w // 2, 0), (w // 2, t)), ((w // 2, h - 1 - t), (w // 2, h - 1)))
            for colour, width in (((20, 20, 20), thick + 2), ((255, 255, 255), thick)):     # white with a dark rim
                for start, end in marks:
                    cv2.line(big, start, end, colour, width)
            canvas[y0:y1, x0:x1] = big
        if self._dot is not None:
            cx, cy, r = self._dot
            col = self._dot_cols[0 if view.fresh else 1]
            cv2.circle(canvas, (cx, cy), r, (int(col[2]), int(col[1]), int(col[0])), -1, cv2.LINE_AA)


def plain(view: View, size, error: str = "") -> np.ndarray:
    """The window without its looks, drawn with OpenCV alone. It is shown only if the full
    drawing fails for a reason nobody foresaw, so that the app carries on and no reading is lost."""
    W, H = max(int(size[0]), 320), max(int(size[1]), 240)
    img = np.full((H, W, 3), 30, np.uint8)
    y = 8
    pic = view.picture
    if pic is not None:
        g = np.asarray(pic)
        k = min((W - 16) / g.shape[1], (H * 0.5) / g.shape[0])
        w, h = max(1, int(g.shape[1] * k)), max(1, int(g.shape[0] * k))
        big = cv2.resize(g, (w, h), interpolation=cv2.INTER_LINEAR)
        big = cv2.cvtColor(big, cv2.COLOR_GRAY2BGR) if big.ndim == 2 else big
        for sym in (view.result.symbols if view.result is not None and view.state != "live" else []):
            b = sym.box
            colour = (255, 128, 0) if sym.kind == "fracbar" else ((0, 0, 255) if sym.flagged else (0, 200, 0))
            cv2.rectangle(big, (int(b.x0 * k), int(b.y0 * k)), (int(b.x1 * k), int(b.y1 * k)), colour, 1)
        img[y:y + h, 8:8 + w] = big
        y += h + 8
    res = view.result
    lines = [f"{view.state}   mode {view.mode}   lines {view.lines}" + (f"   {view.camera}" if view.camera else "")]
    if view.state == "edit":
        lines.append("edit: " + view.text[:view.cursor] + "|" + view.text[view.cursor:])
    elif res is not None:
        lines += [f"[{res.mode}] {res.latex}", "; ".join(res.notes)]
    lines += [view.message, "SPACE read  a accept  e edit  r again  m mode  u undo  p pdf  s save  q quit", error]
    per_row = max(20, (W - 16) // 10)
    for text in lines:
        text = "".join(c if " " <= c <= "~" else "?" for c in str(text))
        for i in range(0, len(text), per_row):
            y += 22
            if y < H - 4:
                cv2.putText(img, text[i:i + per_row], (8, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (230, 230, 230), 1,
                            cv2.LINE_AA)
    return img


def load_look(path=None) -> dict:
    """Theme and text size as they were left the last time (out/window.json); the defaults if there is none."""
    look = {"theme": "dark", "text_scale": 1.0}
    try:
        data = json.loads(Path(path or Path(config.OUT_DIR) / "window.json").read_text())
        if data.get("theme") in PALETTES:
            look["theme"] = data["theme"]
        scale = float(data.get("text_scale", 1.0))
        if TEXT_SCALES[0] <= scale <= TEXT_SCALES[-1]:
            look["text_scale"] = scale
    except Exception:
        pass
    return look


def save_look(view: View, path=None) -> None:
    try:
        path = Path(path or Path(config.OUT_DIR) / "window.json")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"theme": view.theme, "text_scale": view.text_scale}))
    except Exception:
        pass                                # remembering the look is a convenience only


# ------------------------------------------------------------------ the window itself ---
def _sharp_on_scaled_screens() -> None:
    """Windows only: ask for real pixels, so that text is not blurred on a display scaled to 125 % or more."""
    try:
        import ctypes
        try:
            ctypes.windll.shcore.SetProcessDpiAwareness(1)
        except Exception:
            ctypes.windll.user32.SetProcessDPIAware()
    except Exception:
        pass


def _screen_size():
    try:
        import ctypes
        user = ctypes.windll.user32
        w, h = int(user.GetSystemMetrics(0)), int(user.GetSystemMetrics(1))
        return (w, h) if w > 0 and h > 0 else None
    except Exception:
        return None


def default_size(screen=None):
    """The size the window opens with: seven tenths of the screen's width where that is known, and
    the height at which the photo spans the window with the reading's panel just fitting under it."""
    if not screen:
        return BASE_W, BASE_H
    w = max(MIN_W, int(screen[0] * 0.70))
    return w, max(MIN_H, min(int(screen[1] * 0.82), int(w * BASE_H / BASE_W)))


class Window:
    """The OpenCV window: shows the Screen's picture at the window's own size and reports keys and clicks."""

    def __init__(self, cv=None, name: str = WINDOW, screen: Screen | None = None):
        self.cv = cv or cv2
        self.name = name
        self.screen = screen or Screen()
        self.pointer = None
        self._clicks: list = []
        self._seen = False
        self._failed = False
        _sharp_on_scaled_screens()
        on_screen = _screen_size()
        self.size = default_size(on_screen)
        flags = 0                           # resizable; the picture fills the window (it is drawn for its size)
        for flag in ("WINDOW_NORMAL", "WINDOW_FREERATIO", "WINDOW_GUI_NORMAL"):
            flags |= int(getattr(self.cv, flag, 0))
        self.cv.namedWindow(name, flags)
        for call in (lambda: self.cv.resizeWindow(name, int(self.size[0]), int(self.size[1])),
                     lambda: on_screen and self.cv.moveWindow(name, int(on_screen[0] * 0.04), int(on_screen[1] * 0.03)),
                     lambda: self.cv.setMouseCallback(name, self._mouse)):
            try:
                call()
            except Exception:
                pass

    def _mouse(self, event, x, y, flags=0, param=None) -> None:
        if event == getattr(self.cv, "EVENT_LBUTTONDOWN", 1):
            key = self.screen.hit(x, y)
            if key is not None:
                self._clicks.append(key)
        elif event == getattr(self.cv, "EVENT_MOUSEMOVE", 0):
            self.pointer = (x, y)

    def _client_size(self):
        """The size of the window's drawing area right now; the last known one if it cannot be asked."""
        try:
            _, _, w, h = self.cv.getWindowImageRect(self.name)
            if w >= 80 and h >= 80:
                self.size = (int(w), int(h))
        except Exception:
            pass
        return self.size

    def show(self, view: View) -> None:
        size = self._client_size()
        try:
            canvas = self.screen.render(view, size, self.pointer)
        except Exception as exc:            # a fault in the drawing must not end the app
            if not self._failed:
                self._failed = True
                traceback.print_exc()
                print("the window could not be drawn in full and is shown plain instead; "
                      "the keys work as before (please report the lines above)")
            self.screen.buttons, self.screen.modal, self.screen.limited = [], False, False
            self.screen._key = None
            canvas = plain(view, size, f"plain window: {type(exc).__name__}: {exc}")
        self.cv.imshow(self.name, canvas)

    def key(self, delay: int = 30):
        """Waits up to `delay` ms. Returns a character, a key name such as 'left', or None."""
        wait = getattr(self.cv, "waitKeyEx", None) or self.cv.waitKey
        code = wait(delay)
        if self._clicks:
            return self._clicks.pop(0)
        return decode_key(code)

    def pump(self) -> None:
        """Lets the window redraw before a slow step, without losing a key pressed meanwhile."""
        wait = getattr(self.cv, "waitKeyEx", None) or self.cv.waitKey
        k = decode_key(wait(1))
        if k is not None:
            self._clicks.append(k)

    def closed(self) -> bool:
        """True once the window has been closed with its X."""
        try:
            visible = self.cv.getWindowProperty(self.name, self.cv.WND_PROP_VISIBLE) >= 1
        except Exception:
            return self._seen               # asking fails once the window is gone
        if visible:
            self._seen = True
            return False
        return self._seen                   # never seen open: this system cannot tell, so carry on

    def close(self) -> None:
        try:
            self.cv.destroyAllWindows()
        except Exception:
            pass
