"""The app: point the board at a printed line, press SPACE, get LaTeX, build a PDF.

  python -m pipeline.main                      live, with the board
  python -m pipeline.main --image a.png ...    saved photos instead of the board
  python -m pipeline.main --pdf                rebuild out/document.pdf from the session
  python -m pipeline.main --new                start a new session (old one is kept)

Live keys (click the window first; every key is also a button in the window):
  SPACE  read the line in view          a / ENTER  accept the line
  e      edit the LaTeX in the window   r          reject, back to live view
  m      mode: auto -> text -> math     u          undo the last accepted line
  p      build and open the PDF         s          save this frame to data/raw
  h      help                           + / -      larger or smaller text
  t      light or dark window           q          quit (builds the PDF)
  ESC    one step back: out of the help or the edit, from a reading to the live view;
         from the live view it quits
The window can be resized or maximised, and everything in it follows: see pipeline/ui.py.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import config
from pipeline.classify import Classifier
from pipeline.latexdoc import Session, check_line, open_file, preflight
from pipeline.preprocess import orient
from pipeline.recognize import recognize
from pipeline.symbols import load_symbols

MODES = ("auto", "text", "math")
MODE_SAYS = {"auto": "Mode: Auto", "text": "Mode: Text", "math": "Mode: Math"}


def accept(session: Session, latex: str, mode: str, frame=None) -> bool:
    if not latex:
        print("nothing to accept")
        return False
    ok, msg = check_line(latex, mode)
    if not ok:
        print("this line does not compile; press e to edit it\n" + msg)
        return False
    image = None
    if frame is not None:
        import cv2
        frames = Path(config.OUT_DIR) / "frames"
        frames.mkdir(parents=True, exist_ok=True)
        image = str(frames / f"{len(session.lines) + 1:04d}.png")
        cv2.imwrite(image, frame)
    session.add(latex, mode, image)
    print(f"accepted line {len(session.lines)}: [{mode}] {latex}")
    return True


def build(session: Session, show: bool = True) -> bool:
    if not session.lines:
        print("no lines yet")
        return False
    ok, pdf, msg = session.build_pdf()
    if ok:
        print(f"PDF: {pdf}")
        if show:
            open_file(pdf)
    else:
        print("PDF build failed:\n" + msg)
    return bool(ok)


def describe(result) -> str:
    flagged = [s.cls for s in result.symbols if s.flagged]
    extra = f"  check: {', '.join(flagged)}" if flagged else ""
    notes = f"  ({'; '.join(result.notes)})" if result.notes else ""
    return f"[{result.mode}] {result.latex}{extra}{notes}"


def _short(path) -> str:
    """A path as the window shows it: from the project folder on, where it lies inside it."""
    try:
        return str(Path(path).resolve().relative_to(Path(config.ROOT).resolve()))
    except (ValueError, AttributeError, OSError):
        return str(path)


def _look(view, key: str, win=None):
    """Keys that only change how the window looks. False if `key` is not one of them;
    'limit' if larger text was asked for and the window has no room for it."""
    from pipeline import ui
    if key in ("h", "?", "f1"):
        view.help = True
    elif key in ("+", "=", "-", "_"):
        sizes, before = ui.TEXT_SCALES, view.text_scale
        i = min(range(len(sizes)), key=lambda j: abs(sizes[j] - view.text_scale))
        view.text_scale = sizes[min(len(sizes) - 1, i + 1) if key in ("+", "=") else max(0, i - 1)]
        if key in ("+", "=") and win is not None:
            win.show(view)
            if win.screen.limited:                          # the step changed nothing: take it back
                view.text_scale = before
                return "limit"
    elif key == "t":
        view.theme = "light" if view.theme == "dark" else "dark"
    else:
        return False
    if not view.help:
        ui.save_look(view)                                  # the window opens the same way the next time
    return True


def run_images(paths, clf, session, mode, do_accept, show):
    import cv2
    win = previews = view = None
    if show:
        from pipeline import ui
        win, previews, view = ui.Window(cv2), ui.Previewer(), ui.View(state="show", mode=mode, **ui.load_look())
    for p in paths:
        img = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
        if img is None:
            print(f"{p}: cannot read")
            continue
        res = recognize(img, clf, mode=mode)
        print(f"{p}: {describe(res)}")
        if win is not None:
            view.picture, view.result, view.title, view.help = orient(img), res, Path(p).name, False
            view.lines = len(session.lines)
            view.last = session.lines[-1]["latex"] if session.lines else ""
            while True:
                view.preview = previews.get(res.latex, res.mode)
                win.show(view)
                k = win.key(30)
                if win.closed():
                    win = None                              # closed with its X: read the rest without showing
                    break
                if k is None:
                    continue
                if view.help:
                    view.help = False
                    continue
                c = k.lower() if len(k) == 1 else k
                if _look(view, c, win):
                    continue
                if c in ("q", "\x1b"):
                    win.close()
                    win = None
                    break
                if c in (" ", "\r", "\n", "n", "right"):
                    break
        if do_accept:
            accept(session, res.latex, res.mode, img)
    if win is not None:
        win.close()


def run_live(clf, session, mode, port):
    import cv2
    from pipeline import ui
    from pipeline.capture import Camera, FrameGrabber
    cam = Camera(port).open()
    print("board answers: %dx%d, %d byte(s) per pixel" % cam.ping())
    grabber = FrameGrabber(cam)
    grabber.start()
    win, view, notice, previews = ui.Window(cv2), ui.View(mode=mode, **ui.load_look()), ui.Notice(), ui.Previewer()
    previews.get("x^{2}", "math")               # starts the typesetter while the first line is being shown
    print("the window is open: click it, then use the keys shown along its bottom edge (h = help)")
    result, frozen, editor, accepted_now = None, None, None, 0
    seen, seen_at = -1, 0.0

    def busy(text: str) -> None:
        """Says what is being done before a step that takes a second (pdflatex)."""
        view.message, view.level = text, "info"
        win.show(view)
        win.pump()

    try:
        while True:
            view.lines = len(session.lines)
            view.last = session.lines[-1]["latex"] if session.lines else ""
            if frozen is None:
                frame, err = grabber.latest()
                if grabber.count != seen:
                    seen, seen_at = grabber.count, time.time()
                view.state, view.result, view.preview = "live", None, None
                view.picture = orient(frame) if frame is not None else None
                view.camera, view.fresh = err or "", time.time() - seen_at < 0.4
            else:
                view.state, view.result, view.camera = ("edit" if editor else "read"), result, ""
                view.text, view.cursor = (editor.text, editor.cursor) if editor else ("", 0)
                view.preview = previews.get(editor.text if editor else result.latex, result.mode)
            view.message, view.level = notice.current()
            win.show(view)
            k = win.key(30)
            if win.closed():
                break
            if k is None:
                continue
            if view.help:                                   # any key closes the help
                view.help = False
                continue
            if editor is not None:                          # every key goes to the line being edited
                done = editor.key(k)
                if done == "cancel":
                    editor = None
                    notice.say("Edit cancelled")
                elif done == "accept":
                    busy("Checking ...")
                    if accept(session, editor.text.strip() or result.latex, result.mode, frozen):
                        accepted_now += 1
                        notice.say(f"Line {len(session.lines)} added", "ok")
                        result, frozen, editor, grabber.paused = None, None, None, False
                    else:
                        notice.say("Does not compile: correct it, or ESC to cancel", "error", 15)
                continue
            c = k.lower() if len(k) == 1 else k
            if c == "q" or (c == "\x1b" and frozen is None):
                break
            looked = _look(view, c, win)
            if looked:
                if looked == "limit":
                    notice.say("Largest text for this window size")
                continue
            if c == " ":
                if frozen is not None:
                    notice.say("A to accept, R to retry")
                    continue
                frame, _ = grabber.latest()
                if frame is None:
                    notice.say("No picture yet", "warn")
                    continue
                frozen = frame.copy()
                grabber.paused = True
                view.picture = orient(frozen)
                result = recognize(frozen, clf, mode=mode)
                print(describe(result))
                notice.clear()
            elif c in ("a", "\r", "\n") and frozen is not None:
                if result.latex:
                    busy("Checking ...")
                if accept(session, result.latex, result.mode, frozen):
                    accepted_now += 1
                    notice.say(f"Line {len(session.lines)} added", "ok")
                    result, frozen, grabber.paused = None, None, False
                elif result.latex:
                    notice.say("Does not compile: E to edit, R to retry", "error", 15)
                else:
                    notice.say("Nothing was read: R to retry", "warn")
            elif c == "e" and frozen is not None:
                editor = ui.LineEditor(result.latex, len(result.latex))
                notice.clear()
            elif c in ("r", "\x1b"):
                result, frozen, grabber.paused = None, None, False
                notice.clear()
            elif c == "m":
                mode = MODES[(MODES.index(mode) + 1) % len(MODES)]
                view.mode = mode
                print(f"mode: {mode}")
                notice.say(MODE_SAYS[mode])
                if frozen is not None:
                    result = recognize(frozen, clf, mode=mode)
                    print(describe(result))
            elif c == "u":
                ln = session.undo()
                print(f"removed: {ln['latex']}" if ln else "nothing to undo")
                if ln:
                    notice.say(f"Line {len(session.lines) + 1} removed")
                else:
                    notice.say("Nothing to undo", "warn")
            elif c == "p":
                if session.lines:
                    busy("Building the PDF ...")
                if build(session):
                    notice.say("PDF opened", "ok")
                elif session.lines:
                    notice.say("The PDF could not be built: see the PowerShell window", "error", 15)
                else:
                    notice.say("No lines yet", "warn")
            elif c == "s":
                frame = frozen if frozen is not None else grabber.latest()[0]
                if frame is not None:
                    raw = Path(config.RAW_DIR)
                    raw.mkdir(parents=True, exist_ok=True)
                    path = raw / f"frame_{time.strftime('%Y%m%d_%H%M%S')}.png"
                    cv2.imwrite(str(path), frame)
                    print(f"saved {path}")
                    notice.say(f"Saved {_short(path)}", "ok")
                else:
                    notice.say("No picture yet", "warn")
    finally:
        grabber.stop()
        win.close()
        cam.close()
    if accepted_now:
        build(session)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--image", nargs="+", type=Path, help="read saved photos instead of the board")
    ap.add_argument("--mode", choices=MODES, default="auto")
    ap.add_argument("--model", default=config.MODEL_NAME)
    ap.add_argument("--port")
    ap.add_argument("--accept", action="store_true", help="with --image: add every line to the session")
    ap.add_argument("--show", action="store_true", help="with --image: show each result")
    ap.add_argument("--pdf", action="store_true", help="build the PDF from the session")
    ap.add_argument("--new", action="store_true", help="archive the current session and start a new one")
    args = ap.parse_args(argv)

    session = Session.load()
    if args.new:
        old = session.archive()
        print(f"old session saved as {old}" if old else "starting a new session")
    for problem in preflight():
        print("warning:", problem)
    if args.pdf and not args.image:
        build(session)
        return 0
    if not args.image:
        print("loading the classifier; the window opens when it is ready (up to half a minute) ...")
    try:
        clf = Classifier.load(args.model)
    except FileNotFoundError as exc:
        print(exc)
        return 1
    for p in clf.check_table(load_symbols()):
        print("warning:", p)
    print(f"model {args.model} ({clf.backend}, {len(clf.classes)} classes)")
    if args.image:
        run_images(args.image, clf, session, args.mode, args.accept, args.show)
        if args.pdf:
            build(session)
        return 0
    from pipeline.capture import CaptureError
    try:
        run_live(clf, session, args.mode, args.port)
    except CaptureError as exc:
        print(f"camera problem: {exc}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
