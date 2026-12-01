# Task 2 record: symbol sheets and retraining

The record of Task 2 (tasks guide, step "Fill in the record") for the classifier in the repository,
`models/symbols_v1` (Kai Lincoln, trained 28 Nov 2026 02:44, commit c6ecbec). Measured on 30 Nov 2026
by Sasank Kalapatapu with the code of commit 362661f (camera stretch corrected, Task 3 changes of
29-30 Nov in place), on a MacBook Air (M2), Python 3.12, TensorFlow 2.22.

Sources: **T** = the training summary saved with the classifier (`models/symbols_v1.json`);
**M** = measured again on 30 Nov with `python -m tools.eval_pipeline --split dev` on the 20 committed
photographs of the development lines (Eddie Xu, 27 Nov).

| Quantity | Value | Source |
|---|---|---|
| Date; photographs taken; photographs retaken | by 28 Nov 2026; 54; not recorded | T |
| Crops (of 1,890); photographs with empty cells | 1,890 (1,610 for training + 280 held out); 0 | T |
| Capital height reported by the cropping program (range) | not recorded (needs the photographs) | - |
| Held-out crops | 280, from the 8 held-out photographs (121 of 159 classes) | T |
| Accuracy on held-out real crops before retraining (v0) | not recorded | - |
| Accuracy on held-out real crops after retraining (v1) | **99.6 % (279 of 280)**, standard error 0.4 points | T |
| `synthetic_val_accuracy` after retraining | 97.1 % | T |
| Duration of the training | 12.1 min | T |
| Three most common confusions after retraining | not recorded (printed during training only) | - |
| Development lines read exactly, v0; v1 (of 20) | not recorded; **19 of 20** | M |
| Simulated lines read exactly, v0; v1 (of 80) | not measured | - |

Development lines in detail (M): plain 12 of 13, scripts 3 of 3, fractions 2 of 2, mixed 2 of 2;
capitals 27-31 px (median 29) after the camera's stretch is undone; 106 symbols, 2 flagged as
uncertain; 0.09 s per line from photo to LaTeX (pdflatex not counted). The one line read wrongly is
D20, `\hbar\omega`, read as `W`: the two symbols are printed closer together than one pixel of the
camera and are cut as one, so this is a segmentation error, not a classifier error (README, Status).
This repeats, with TensorFlow, the 19 of 20 that the README reports from the classifier re-computed in
NumPy.

## Decision (tasks guide, steps "Decide" and "Compare the two classifiers on whole lines")

- **Target met:** 99.6 % of the held-out real crops are read correctly, above the 95 % target. With 280
  crops one crop is 0.36 points, so the figure means "279 of 280", not "better than 99 %" in general.
- **Kept:** the classifier is the one in the repository. No retrained classifier has replaced it.
- The 60 test lines were not read; they are kept for the final measurement (Task 4, part B).

## Limits of this record

1. **The sheet photographs predate the fix of the camera's stretch.** They were widened 1.95 times by a
   script; `tools/crop_sheet.py` now widens frames from the board 2.0 times itself and still accepts
   photographs widened by hand as they are. The 280 held-out crops were cut from those photographs, so
   the 99.6 % describes crops made the old way. Whole lines read through the corrected code (19 of 20)
   are the better evidence that the classifier works with the fix.
2. **What was not recorded at training time cannot be filled in now**: the accuracy before retraining,
   the confusions, and the capital height of the sheet photographs. All three come out of
   `python -m tools.task2 check` and `python -m tools.task2 train` in one run if the sheets are
   photographed again (the guide's "second round", or a retake with the corrected viewfinder).
3. **Development lines are 20 lines**: one line is 5 points, and the standard error near 95 % is about
   5 points. They were also looked at while the cutting was tuned (Task 3), so the figure is optimistic.

## For the final report

> **Classifier.** The CNN (149,311 weights, 159 classes) was trained for 12 minutes on 61,385
> synthetic crops and 1,610 crops cut from 46 board photographs of the printed symbol sheets, each
> real crop repeated five times. On 280 crops from 8 sheet photographs that training never saw it
> reads 279 correctly (99.6 %, target 95 %). On the 20 development lines photographed with the board
> it reads 19 lines exactly; the one failure (ħω read as W) comes from cutting two symbols that touch
> at the camera's resolution, not from the classifier.

| Measurement | Result | Target |
|---|---|---|
| Held-out real crops (8 photos, 121 classes) | 279 / 280 (99.6 %) | 95 % |
| Development lines, real photos | 19 / 20 | - |
| ... plain / scripts / fractions / mixed | 12/13, 3/3, 2/2, 2/2 | - |
| Time per line, photo to LaTeX | 0.09 s | - |
