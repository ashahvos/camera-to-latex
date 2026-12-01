# Camera to LaTeX

Point the EE 105 board (Arduino Nano 33 BLE Sense Lite + OV7675 camera) at a printed
line of text or math, press SPACE, and get the line as LaTeX; accepted lines are
collected into a PDF. The board only takes pictures. Recognition runs on the laptop:

```
board --USB--> capture --> segment --> classify --> layout --> LaTeX --> PDF
(320x240 gray)  (FRM1)    (blobs)     (CNN, 159    (scripts,   (check)   (pdflatex)
                                       classes)    fractions)
```

Step-by-step instructions, written for a reader who starts with an empty Windows laptop:

- **docs/setup_guide.pdf**: GitHub account, PowerShell, installation, quick start (no board needed).
- **docs/tasks_guide.pdf**: the board and the camera stand, the symbol sheets and retraining,
  tuning and the freeze, the final measurement, the demo video, the report and the rehearsal.

`docs/instructions.pdf` is the earlier, short version and is superseded by these two.
Design choices: the slide deck.

## Quick start

```bash
python3.12 -m venv .venv && source .venv/bin/activate     # Python 3.10-3.13
pip install -r requirements.txt
python -m pytest -q                                      # 78 tests, no board needed

python -m model.make_synthetic                           # synthetic crops (about 1 min)
python -m model.train                                    # CNN (TensorFlow); or --backend sklearn
python -m tools.make_test_lines --render                 # fake photos of the test lines
python -m tools.eval_pipeline --images test_set/synthetic --split all
```

With the board (flash `firmware/capture/capture.ino` first, with version 0.0.2 of the library
Arduino_OV767X, the one the Arduino Library Manager installs; every board must run the same
sketch with the same library version, so that all deliver the same kind of frame):

```bash
python -m pipeline.capture --ping                        # "board answers: 320x240"
python -m pipeline.capture --soak 100                    # gate G1: 100/100
python -m pipeline.main                                  # the app (keys below)
```

App keys: `SPACE` read the line, `a`/`ENTER` accept, `e` edit, `r` reject, `m` mode
(auto/text/math), `u` undo, `p` build and open the PDF, `s` save the frame, `q` quit.
Without the board: `python -m pipeline.main --image photo.png --accept --pdf`.

## The camera's proportions

A frame from the board is not drawn to scale. In its 320 x 240 picture a centimetre of paper
covers about 30 pixels across but 60 pixels down, so everything looks twice as tall as it is
(measured on the photographs of the test lines; on the symbol sheets the same factor came out
as 1.95). `PIXEL_ASPECT = 2.0` in `config.py` records this, and `pipeline.preprocess.orient()`
undoes it before anything else looks at a frame:

| Picture | What is done with it |
|---|---|
| A printed line: the app, `tools.eval_pipeline`, `tools.review_results` | Rows are averaged: 320 x 240 becomes 320 x 120, with capitals at the size the pipeline was tuned for |
| A symbol sheet: `tools.crop_sheet` | Columns are interpolated: 320 x 240 becomes 640 x 240, which keeps the detail of the small symbols |
| Any image that is not 320 x 240 | Left as it is: it did not come straight from the board |
| Fake photos: `tools.make_test_lines --render` | Made with the camera's stretch and read like real ones |
| A second look at single symbols: `pipeline.recognize.split_touching` | Uses the widened frame, which keeps every row, to part an exponent from the base it touches after flattening |

Photographs are always saved as the board sent them (320 x 240, stretched), so opened in an
image viewer they look tall and thin; the viewfinder and the app show the corrected picture.
Fake photos made before 29 Nov 2026 have square pixels and must be made again with the same
`--render` command (`tools.eval_pipeline` says so when it finds them in `test_set/synthetic`).

## Data

| Source | Command | Notes |
|---|---|---|
| Synthetic | `python -m model.make_synthetic` | every symbol in about 30 fonts + 5 mathtext sets, fake camera |
| Our sheets | `python -m tools.make_sheets`, photograph, `python -m tools.crop_sheet` | 18 blocks x 3 photos, about 9 real crops per symbol |
| Public sets | `python -m tools.download_datasets --list`, `python -m tools.import_datasets ...` | optional: Chars74K, TMNIST-94, HASYv2, ... |
| Test lines | `python -m tools.make_test_lines --pdf --names`, photograph | 60 test + 20 dev lines in `test_set/lines.tsv`; `--font-pt 48` prints them larger |

Photograph a list with `python -m pipeline.capture --series DIR --names-file FILE`
(sheets: `data/sheets` + `sheets/photo_names.txt`; test lines: `test_set/images` +
`test_set/photo_names.txt`).

### Task 2 helpers (sheet photos and retraining)

- **The viewfinder checks sheet photos.** For names like `A1_2`, `pipeline.capture --series`
  reads every frame the way `tools.crop_sheet` will, circles the corner squares it found and
  prints the verdict (green: ready; orange: ready, with a remark; red: would not crop). SPACE
  saves only a frame that would crop; `f` saves anyway; `--no-check` turns the check off.
  Test-line names are not checked.
- **`python -m tools.task2 check`** crops all sheet photos into a fresh `data/crops_real`,
  lists the photos to retake by the guide's rules, flags a photo whose crops the current
  classifier mostly disagrees with (a turned page: all 35 labels wrong), and writes
  `data/sheets/debug/index.html` with every debug picture and every crop by class.
- **`python -m tools.task2 train`** keeps the current classifier as `symbols_v0` (once),
  measures it, retrains, measures again, compares both on the 20 development photos (never the
  60 test lines), and writes `results/task2_record.md`: the guide's record of Task 2 filled in,
  with its decision and the upload verdict. Extra arguments go to `model.train` (`--epochs 40`).
- **`python -m tools.simulate_sheets`** makes fake board photos of all 54 blocks from
  `sheets/sheets.pdf` in `data/sim/sheets` (needs `pip install pymupdf` or Poppler), to rehearse
  the above without the board. Never train on their crops.

## Repository

```
config.py               every tunable number (serial port, thresholds, layout)
symbols.csv             159 classes / 182 members: class, height type, LaTeX, how to draw it
firmware/capture/       Arduino sketch: grayscale QVGA frames over USB
pipeline/               capture, preprocess, segment, classify, layout, latexnorm, latexdoc, recognize, main
model/                  make_synthetic, train, evaluate, export_tflite (optional, revision 2)
tools/                  make_sheets, crop_sheet, make_test_lines, eval_pipeline, review_results, download/import_datasets,
                        task2 (Task 2 in two commands), simulate_sheets (fake sheet photos)
sheets/                 printable data sheets + layout.json (generated, committed)
test_set/               lines.tsv, test_lines.pdf, images/ (your photos)
template/document.tex   preamble of the output PDF
tests/                  pytest suite (runs in CI without TensorFlow or a board)
docs/                   setup_guide.pdf, tasks_guide.pdf and their LaTeX sources; instructions.pdf (superseded);
                        task2_record.md (record of Task 2)
```

Generated and ignored by git: `data/`, `models/`, `out/`, `results/`, `test_set/synthetic/`.
To share a trained model, `git add -f models/symbols_v1.keras models/symbols_v1.json`.

## Results

One row per measurement; counts are lines read exactly. Add a row by copying the last one.

| Date | Version | Photographs | Capitals | Classifier | Plain | Scripts | Fractions | Mixed | All | Symbols, held-out real crops |
|---|---|---|---|---|---|---|---|---|---|---|
| 2026-11-23 | before v1.0-rc1 | 80 simulated (test + dev lines) | 24 px | CNN, synthetic data only | 27/38 | 14/23 | 10/12 | 4/7 | 55/80 | not measured |
| 2026-11-30 | classifier of 28 Nov, code of 30 Nov (362661f) | 20 real (dev lines only) | 27-31 px | CNN, synthetic + 1,610 real sheet crops | 12/13 | 3/3 | 2/2 | 2/2 | 19/20 | 279/280 (99.6 %); details in docs/task2_record.md |

Targets on the 60 real test lines: plain 20/25, scripts 14/20, fractions 6/10, and 95 % of
held-out real crops. The test lines are evaluated only at the gate and for the final
measurement (see docs/tasks_guide.pdf, Tasks 3 and 4).

## Status

Tested without the board: the unit tests pass, and on fake photos of the 60 test lines
(24 px capitals) the sklearn fallback model trained on synthetic data alone reads 70 % of
lines exactly (80 % at 30 px capitals). The Keras CNN trained on synthetic data reads 55 of
the 80 fake photos exactly (row above). Changes of 24 Nov 2026, not yet run on the board:
the sketch selects the OV7675, `tools/crop_sheet.py` tolerates a hollow corner square whose
hole has filled in and rejects photos with a second block in view, and
`tools/make_test_lines.py` has the option `--font-pt`.

Changes of 29 Nov 2026, made after the first photographs from the board were committed
(80 lines on 27 Nov, the retrained classifier on 28 Nov): the camera's stretch is corrected
in the code (section "The camera's proportions"), and `tools/review_results.py`, which both
guides use, is now in the repository. Without the correction the committed photographs of
the 20 development lines were read as nonsense (1 line exact); with it, a check made without
TensorFlow (the committed classifier re-computed in NumPy) read 15 of the 20 exactly. Repeat
that figure with `python -m tools.eval_pipeline --split dev` before relying on it. The 60
test lines were not read. The classifier of 28 Nov was trained on sheet photographs that had
been stretched 1.95 times by hand (320 to 624 pixels wide); `tools/crop_sheet.py` now widens
photographs from the board itself and still accepts photographs stretched that way.

Second change of 29 Nov 2026 (Task 3, symbol cutting), tried on the 20 development
photographs and on simulated photographs only: a radical is taken apart from what stands
under its bar when the two were cut as one symbol; an exponent that touches its base is
separated with the help of the frame's full detail; a hesitant reading no longer lowers the
capital height of the line when a surer symbol is there; in formulas the italic capital I is
told from the letter l by its width; a tall radical over a fraction takes the fraction as its
content. With the committed classifier re-computed in NumPy, the development lines went from
15 to 19 of 20 (the remaining one, hbar next to omega, is printed closer than one pixel of
the camera), two simulated sets of 80 from 63 to 66 each and a third from 55 to 59, with no
line lost. These changes were chosen by looking at the development lines, so that figure is
optimistic; the measurement that counts is the one on the 60 test lines.

Third change of 29 Nov 2026, for fractions and scripts: a fraction bar now ties its numerator
and denominator into the line whichever rows they fell into (a letter beside the fraction, or
a minus between two fractions, used to cost one of the two); a long bar that comes out a pixel
or two thicker is still a bar; the bar of a fraction and possible scripts tell where the
baseline is, so a letter after a fraction is no longer taken for a superscript; a numerator
or denominator keeps the capital height of the line unless its own size explains it better
(an exponent inside a fraction); letters with a descender tell the scale; a line whose only
size clues are scripts (x_1 + x_2) is read with larger capitals; and a letter whose strokes
came apart is joined when one piece lies inside the other's box, also in a numerator. Tried
without TensorFlow and without reading the 60 test lines: the 20 development photographs
stayed at 19; three simulated sets of 80 went from 66, 66 and 59 to 74, 75 and 65, their
fraction lines from 10, 9 and 10 of 12 to 12, 12 and 11; of 59 fraction lines written for
practice (36 used while making the change, 23 kept aside), each on three simulated
photographs, 131 of 177 were right before and 176 after. No line was lost in any set.

The sketch no longer passes the camera model to the library: version 0.0.2 does not accept
it, and the sketch of 24 Nov did not compile with that version.

## Corrections to the guides

- **Tasks guide, Task 1, table "Predicted size of printed material".** The depth of the
  camera's view is not three quarters of its width. At the line position the camera sees a
  strip about 10.6 cm wide and 4.0 cm deep. The line position (line T39 between 280 and 300
  pixels wide) is not affected. The sheet position is: a block only fits once the camera is
  high enough for all four corner squares, the scale read from a ruler lying across the
  picture is then about half of the 18 to 23 px/cm of the checkpoint, and the capital height
  reported by `tools.crop_sheet` is the figure to compare with 18 to 21 pixels.
- **Both guides, `python -m tools.review_results`** (set-up guide, step 8.8; tasks guide,
  steps 3.3 and 4.12). The file `tools/review_results.py` was missing from the repository
  until 29 Nov 2026, so the command failed with "No module named tools.review_results".
- **Set-up guide, quick start.** Fake photos now have the camera's stretch: opened in an
  image viewer they look tall and thin, and capitals are 24 pixels tall after the correction.
- **Both guides, `python -m pytest -q`.** The run now ends with "78 passed", not "48 passed".
- **Tasks guide, Task 1, step "Check that the sketch names the right camera".** The line
  `#define CAMERA_MODEL  OV7675` no longer exists in the sketch; skip the step.
