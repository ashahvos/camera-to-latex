"""Task 2 in two commands: check the sheet photos, then retrain and judge the classifier.

  python -m tools.task2 check        # after photographing: crop, find problems, build the inspection page
  python -m tools.task2 train        # keep the old classifier, measure, retrain, measure, compare, record
  python -m tools.task2 record       # the measurements and the record again, without training

These follow docs/tasks_guide.pdf, Task 2, and replace its steps from "Run the cropping
program" to "Fill in the record"; the photography before and the upload after are unchanged.

check
  Moves any earlier crops aside (data/crops_real.prev), crops every photo in data/sheets,
  and lists the photos to take again by the guide's rules: skipped, or three or more empty
  cells. If a classifier exists it also reads every crop, and names photos whose crops it
  mostly disagrees with: the sign of a page that lay turned, whose 35 labels are all wrong.
  Writes data/sheets/debug/index.html: every debug picture with its verdict, and every crop
  sorted by class, for the inspection of the guide in one scrolling page.

train
  1. models/symbols_v1 is copied to symbols_v0 (the classifier before retraining), unless
     symbols_v0 exists already: a second run must not overwrite the old classifier with the new.
  2. both are measured on the crops of the held-out photos (before: v0, after: v1);
  3. python -m model.train runs (extra arguments are passed on, e.g. --epochs 40);
  4. both classifiers read the development lines (real photos in test_set/images) and, if
     present, the simulated lines in test_set/synthetic. The 60 test lines are never read
     here: they are kept for the final measurement (Task 4).
  5. results/task2_record.md is written: the record table of the guide, filled in, with the
     decision of its step "Decide" and the verdict of "Compare the two classifiers on whole
     lines" (upload only if it passes).
"""
from __future__ import annotations

import argparse
import html
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import config
from model.data import holdout_mask, load_real_crops
from pipeline.symbols import load_symbols
from tools.crop_sheet import SheetError, crop_photo, load_layout

OLD, NEW = "symbols_v0", config.MODEL_NAME
CHECK_JSON = "task2_check.json"
RECORD_MD = "task2_record.md"
TURNED_AGREEMENT = 0.5          # a photo whose crops the classifier agrees with less often looks turned


# ------------------------------------------------------------------ check ---
def crop_all(photos: Path, crops: Path, layout: dict, table) -> dict:
    """Crop every <block>_<k>.png in `photos` into a fresh `crops`; one entry per photo."""
    blocks = {b["id"]: b for b in layout["blocks"]}
    files = sorted(p for p in photos.glob("*.png") if p.stem.split("_")[0] in blocks)
    if crops.exists():
        prev = crops.with_name(crops.name + ".prev")
        if prev.exists():
            shutil.rmtree(prev)
        crops.rename(prev)
        print(f"earlier crops moved aside to {prev}")
    per_photo = {}
    for p in files:
        try:
            saved, empty, scale, hollow = crop_photo(p, blocks[p.stem.split("_")[0]], layout, table,
                                                     crops, photos / "debug")
            per_photo[p.stem] = {"crops": saved, "empty": empty, "caps_px": round(scale, 1), "hollow_seen": hollow}
        except SheetError as exc:
            per_photo[p.stem] = {"crops": 0, "skipped": str(exc)}
    return per_photo


def agreement_by_photo(crops: Path, table, model: str) -> dict:
    """Share of each photo's crops that the classifier `model` reads as their label."""
    from pipeline.classify import Classifier
    X, y, groups = load_real_crops(crops, table)
    if not len(X):
        return {}
    pred = Classifier.load(model).predict(X.astype(np.float32) / 255.0).argmax(axis=1)
    out: dict[str, list] = {}
    for g, ok in zip(groups, pred == y):
        out.setdefault(g, []).append(bool(ok))
    return {g: float(np.mean(v)) for g, v in out.items()}


def problems_of(per_photo: dict, agreement: dict) -> dict:
    """Photo -> reason to take it again (the guide's rules, plus a turned page)."""
    bad = {}
    for name, r in per_photo.items():
        if "skipped" in r:
            bad[name] = f"skipped: {r['skipped']}"
        elif len(r["empty"]) >= 3:
            bad[name] = f"{len(r['empty'])} empty cells ({', '.join(r['empty'])})"
        elif name in agreement and agreement[name] < TURNED_AGREEMENT:
            bad[name] = (f"the classifier agrees with only {agreement[name]:.0%} of its labels: "
                         "was the page turned?")
    return bad


def inspection_page(photos: Path, crops: Path, per_photo: dict, agreement: dict, bad: dict) -> Path:
    """data/sheets/debug/index.html: debug pictures with verdicts, then every crop by class."""
    debug = photos / "debug"
    debug.mkdir(parents=True, exist_ok=True)
    rel = Path(os.path.relpath(crops, debug))
    held = {g for g in per_photo if holdout_mask([g])[0]}
    cards = []
    for name, r in per_photo.items():
        if "skipped" in r:
            line = f"skipped: {html.escape(r['skipped'])}"
        else:
            line = f"{r['crops']} crops, capitals {r['caps_px']:.0f} px"
            if r["empty"]:
                line += f"; empty: {html.escape(', '.join(r['empty']))}"
            if not r["hollow_seen"]:
                line += "; read as upright"
        if name in agreement:
            line += f"; classifier agrees {agreement[name]:.0%}"
        if name in held:
            line += "; held out"
        cls = "bad" if name in bad else "ok"
        img = f'<img src="{html.escape(name)}.png">' if (debug / f"{name}.png").exists() else ""
        cards.append(f'<figure class="{cls}">{img}<figcaption><b>{html.escape(name)}</b> {line}</figcaption></figure>')
    rows = []
    for cls_dir in sorted(p for p in crops.iterdir() if p.is_dir()) if crops.is_dir() else []:
        imgs = "".join(f'<img title="{html.escape(f.stem)}" src="{html.escape((rel / cls_dir.name / f.name).as_posix())}">'
                       for f in sorted(cls_dir.glob("*.png")))
        rows.append(f"<tr><th>{html.escape(cls_dir.name)}</th><td>{imgs}</td></tr>")
    n_ok = sum(1 for n in per_photo if n not in bad)
    page = f"""<!doctype html><meta charset="utf-8"><title>Task 2: sheet photos</title>
<style>
body{{font:14px system-ui,sans-serif;margin:24px;color:#222}} h1{{font-size:20px}} h2{{font-size:16px;margin-top:32px}}
.grid{{display:grid;grid-template-columns:repeat(auto-fill,minmax(420px,1fr));gap:12px}}
figure{{margin:0;padding:6px;border:3px solid #4a4;border-radius:6px}} figure.bad{{border-color:#d33;background:#fee}}
figure img{{width:100%;image-rendering:pixelated}} figcaption{{font-size:12px;margin-top:4px}}
table{{border-collapse:collapse}} th{{text-align:right;padding:2px 8px;font:12px monospace;vertical-align:middle}}
td img{{width:48px;height:48px;image-rendering:pixelated;border:1px solid #ddd;margin:1px}}
</style>
<h1>Task 2: {len(per_photo)} sheet photos, {n_ok} fine, {len(bad)} to take again</h1>
<p>Check each picture (tasks guide, step "Inspect the debug pictures"): symbols upright with the hollow square
top left; orange grid lines in the white space between symbols; exactly one green box per cell, around the
whole symbol. Red frames are photos to take again.</p>
<div class="grid">{''.join(cards)}</div>
<h2>Crops by class</h2>
<p>Every image in a row must show the symbol (or group) the row is named after: black on white, upright, complete.
Hover an image for its member, photo and cell.</p>
<table>{''.join(rows)}</table>
"""
    path = debug / "index.html"
    path.write_text(page)
    return path


def cmd_check(args) -> int:
    layout, table = load_layout(), load_symbols()
    per_photo = crop_all(args.photos, args.crops, layout, table)
    if not per_photo:
        print(f"no sheet photos (<block>_<k>.png) in {args.photos}")
        return 1
    agreement = {}
    model_json = Path(config.MODELS_DIR) / f"{args.model}.json"
    if model_json.exists():
        agreement = agreement_by_photo(args.crops, table, args.model)
    bad = problems_of(per_photo, agreement)
    wanted = (Path(config.ROOT) / "sheets" / "photo_names.txt").read_text().split()
    expected = len(wanted)
    missing = sorted(set(wanted) - set(per_photo))
    caps = [r["caps_px"] for r in per_photo.values() if "caps_px" in r]
    n_crops = sum(r["crops"] for r in per_photo.values())
    n_empty = sum(1 for r in per_photo.values() if r.get("empty"))
    upright = [n for n, r in per_photo.items() if r.get("hollow_seen") is False]
    for name, r in per_photo.items():
        if "skipped" in r:
            print(f"{name}: skipped ({r['skipped']})")
        else:
            note = f"; empty: {', '.join(r['empty'])}" if r["empty"] else ""
            if name in agreement:
                note += f"; classifier agrees {agreement[name]:.0%}"
            print(f"{name}: {r['crops']} crops, capitals {r['caps_px']:.0f} px{note}")
    page = inspection_page(args.photos, args.crops, per_photo, agreement, bad)
    out = Path(config.RESULTS_DIR)
    out.mkdir(parents=True, exist_ok=True)
    (out / CHECK_JSON).write_text(json.dumps({
        "date": time.strftime("%Y-%m-%d %H:%M"), "photos_dir": str(args.photos), "crops_dir": str(args.crops),
        "photos": len(per_photo), "expected": expected,
        "missing": missing, "crops": n_crops, "photos_with_empty_cells": n_empty,
        "caps_px": [min(caps), max(caps)] if caps else None, "upright_assumed": upright,
        "retake": bad, "agreement_model": args.model if agreement else None, "per_photo": per_photo}, indent=1))
    print(f"\n{n_crops} crops from {len(per_photo) - sum('skipped' in r for r in per_photo.values())} "
          f"of {len(per_photo)} photos -> {args.crops}")
    if caps:
        print(f"capitals {min(caps):.0f}-{max(caps):.0f} px; photos with empty cells: {n_empty}")
    if missing:
        print(f"not photographed yet ({len(missing)}): {', '.join(missing)}")
    if bad:
        print("\ntake these again:")
        for name, why in bad.items():
            print(f"  {name}: {why}")
        names = ",".join(bad)
        print(f'\n  python -m pipeline.capture --series {args.photos} --names "{names}"')
    print(f"\ninspection page: {page}")
    if not bad and not missing:
        print("all photos crop. Look through the inspection page, then: python -m tools.task2 train")
    return 0 if not bad and not missing else 2


# ------------------------------------------------------------------ train ---
def crop_scores(model: str, crops: Path, table) -> dict:
    from model.train import per_class_report
    from pipeline.classify import Classifier
    X, y, groups = load_real_crops(crops, table)
    keep = holdout_mask(groups) if len(X) else np.zeros(0, bool)
    X, y = X[keep], y[keep]
    if not len(X):
        return {"n": 0}
    probs = Classifier.load(model).predict(X.astype(np.float32) / 255.0)
    pred = probs.argmax(axis=1)
    return {"n": int(len(X)), "correct": int((pred == y).sum()), "accuracy": float((pred == y).mean()),
            "classes": int(len(set(y.tolist()))), "flagged": float((probs.max(axis=1) < config.CONF_MIN).mean()),
            "confusions": per_class_report(y, pred, table.classes, top=5).splitlines()}


def line_scores(model: str, images: Path, split: str) -> dict | None:
    """Lines of `split` read exactly by `model` from the photos in `images` (None: no photos)."""
    import cv2
    from pipeline.classify import Classifier
    from pipeline.latexnorm import same_line
    from pipeline.recognize import recognize
    from tools.make_test_lines import read_lines
    if split == "test":
        raise ValueError("the test lines are kept for the final measurement")
    clf = Classifier.load(model)
    exact, n, wrong, by_cat = 0, 0, [], {}
    for r in read_lines(split=split):
        path = images / f"{r['id']}.png"
        if not path.exists():
            continue
        res = recognize(cv2.imread(str(path), cv2.IMREAD_GRAYSCALE), clf, mode=r["mode"])
        ok = same_line(res.latex, r["latex"], r["mode"]) and res.mode == r["mode"]
        n += 1
        exact += ok
        c = by_cat.setdefault(r["category"], [0, 0])
        c[0] += ok
        c[1] += 1
        if not ok:
            wrong.append(f"{r['id']}: expected {r['latex']}, got {res.latex}")
    return {"exact": exact, "n": n, "by_category": by_cat, "wrong": wrong} if n else None


def measure(args, table) -> dict:
    m = {"crops": {}, "dev": {}, "sim": {}}
    sim = Path(config.TEST_SET_DIR) / "synthetic"
    for name in (OLD, NEW):
        print(f"measuring {name} ...")
        m["crops"][name] = crop_scores(name, args.crops, table)
        m["dev"][name] = line_scores(name, Path(config.TEST_SET_DIR) / "images", "dev")
        m["sim"][name] = line_scores(name, sim, "all") if sim.is_dir() else None
    return m


def _pct(s: dict) -> str:
    return f"{s['accuracy']:.1%} ({s['correct']} of {s['n']})" if s.get("n") else "no held-out crops"


def _lines(s) -> str:
    return f"{s['exact']} of {s['n']}" if s else "no photos"


def decision(m: dict) -> tuple[str, bool]:
    """The guide's step "Decide" and its step "Compare the two classifiers on whole lines"."""
    new, old = m["crops"][NEW], m["crops"][OLD]
    if not new.get("n"):
        verdict = "No held-out crops: the photos A6_3, B5_1, B6_3, C2_1, C2_3, C3_1, C3_2 and C6_3 are missing."
    elif new["accuracy"] >= 0.95:
        verdict = "Target met: 95 % or more of the held-out real crops are read correctly."
    elif new["accuracy"] >= 0.85 and new["accuracy"] >= old.get("accuracy", 0):
        verdict = ("Between 85 and 95 %: look at the confusions. If they fall on a few pairs of similar shapes, "
                   "record the pairs and continue; if they are scattered, carry out the second round of photographs.")
    else:
        verdict = ("Below 85 %, or lower than before retraining: labels are probably wrong. Inspect the debug "
                   "pictures again, retake faulty photos, crop and train again.")
    dev_new, dev_old = m["dev"][NEW], m["dev"][OLD]
    sim_new, sim_old = m["sim"][NEW], m["sim"][OLD]
    if dev_new and dev_old:
        passes = dev_new["exact"] >= dev_old["exact"]
        why = f"development lines {dev_new['exact']} vs {dev_old['exact']} of {dev_new['n']}"
    elif sim_new and sim_old:
        passes = sim_new["exact"] >= sim_old["exact"] - 4
        why = f"simulated lines {sim_new['exact']} vs {sim_old['exact']} of {sim_new['n']} (at most 4 fewer allowed)"
    else:
        passes, why = False, "no line photos to compare on"
    verdict += (f"\n\nWhole lines: the new classifier {'PASSES' if passes else 'DOES NOT PASS'} ({why}). "
                + ("Upload it." if passes else "Do not upload it; restore symbols_v0 and report both tables to the lead."))
    return verdict, passes


def write_record(m: dict, info: dict) -> Path:
    chk_path = Path(config.RESULTS_DIR) / CHECK_JSON
    chk = json.loads(chk_path.read_text()) if chk_path.exists() else {}
    verdict, passes = decision(m)
    new, old = m["crops"][NEW], m["crops"][OLD]
    caps = chk.get("caps_px")
    conf = "; ".join(c.strip() for c in new.get("confusions", [])[:3]) or "none"
    retaken = "(fill in)"
    rows = [
        ("Date; photographs taken; photographs retaken",
         f"{chk.get('date', '?')[:10]}; {chk.get('photos', '?')}; {retaken}"),
        (f"Crops (of {35 * chk.get('expected', 54)}); photographs with empty cells",
         f"{chk.get('crops', '?')}; {chk.get('photos_with_empty_cells', '?')}"),
        ("Capital height reported by the cropping program (range)",
         f"{caps[0]:.0f}-{caps[1]:.0f} px" if caps else "?"),
        ("Held-out crops", f"{new.get('n', 0)} ({new.get('classes', 0)} classes)"),
        ("Accuracy on held-out real crops before retraining (v0)", _pct(old)),
        ("Accuracy on held-out real crops after retraining (v1)", _pct(new)),
        ("`synthetic_val_accuracy` after retraining", f"{info.get('synthetic_val_accuracy', float('nan')):.1%}"),
        ("Duration of the training", f"{info.get('minutes', '?')} min"),
        ("Three most common confusions after retraining", conf),
        ("Development lines read exactly, v0; v1 (of 20)", f"{_lines(m['dev'][OLD])}; {_lines(m['dev'][NEW])}"),
        ("Simulated lines read exactly, v0; v1 (of 80)", f"{_lines(m['sim'][OLD])}; {_lines(m['sim'][NEW])}"),
    ]
    se = (new["accuracy"] * (1 - new["accuracy"]) / new["n"]) ** 0.5 if new.get("n") else float("nan")
    wrong = "\n".join(f"- {w}" for w in (m["dev"][NEW] or {}).get("wrong", [])) or "- none"
    dev = m["dev"][NEW]
    def cat(c):
        return f"{dev['by_category'][c][0]}/{dev['by_category'][c][1]}" if dev and c in dev["by_category"] else "-"
    readme_row = (f"| {time.strftime('%Y-%m-%d')} | v1 retrained on retaken sheets | 20 real (dev lines) | "
                  "as photographed | "
                  f"CNN, synthetic + {info.get('data', {}).get('real', '?')} real crops x{info.get('data', {}).get('real_repeat', '?')} | "
                  f"{cat('plain')} | {cat('scripts')} | {cat('fractions')} | {cat('mixed')} | "
                  f"{_lines(dev).replace(' of ', '/')} | {_pct(new)} |")
    text = f"""# Task 2 record: symbol sheets and retraining

Written by `python -m tools.task2` on {time.strftime('%Y-%m-%d %H:%M')}. Classifier before: `{OLD}`
(trained {m.get('old_trained', '?')}); after: `{NEW}` (trained {info.get('trained', '?')}).
Photos: `{chk.get('photos_dir', '?')}` (checked {chk.get('date', '?')}); crops measured: `{m.get('crops_dir', '?')}`.

| Quantity | Value |
|---|---|
""" + "\n".join(f"| {q} | {v} |" for q, v in rows) + f"""

Standard error of the held-out accuracy: {se * 100:.1f} points (one crop is {100 / max(1, new.get('n', 1)):.2f} points).

## Decision

{verdict}

## Development lines the new classifier read wrongly

{wrong}

## Row for the Results table of README.md

{readme_row}
"""
    path = Path(config.RESULTS_DIR) / RECORD_MD
    path.write_text(text)
    return path


def keep_old_classifier() -> None:
    models = Path(config.MODELS_DIR)
    if (models / f"{OLD}.json").exists():
        print(f"{OLD} exists already and is kept as the classifier before retraining")
        return
    for ext in (".keras", ".joblib", ".json"):
        src = models / f"{NEW}{ext}"
        if src.exists():
            shutil.copy2(src, models / f"{OLD}{ext}")
    if not (models / f"{OLD}.json").exists():
        raise SystemExit(f"no classifier {NEW} in {models} to keep as {OLD}: git pull, or run the quick start")
    print(f"kept the current classifier as {OLD}")


def _trained(name: str) -> str:
    p = Path(config.MODELS_DIR) / f"{name}.json"
    return json.loads(p.read_text()).get("trained", "?") if p.exists() else "?"


def cmd_train(args, extra: list[str]) -> int:
    keep_old_classifier()
    if not args.skip_training:
        cmd = [sys.executable, "-m", "model.train", "--real", str(args.crops)] + extra
        print("running: " + " ".join(cmd), flush=True)
        if subprocess.run(cmd, cwd=config.ROOT).returncode != 0:
            print("training failed; the old classifier is still models/symbols_v0")
            return 1
    return cmd_record(args)


def cmd_record(args) -> int:
    if not (Path(config.MODELS_DIR) / f"{OLD}.json").exists():
        print(f"no {OLD}: run python -m tools.task2 train first (it keeps the old classifier under that name)")
        return 1
    table = load_symbols()
    m = measure(args, table)
    m["old_trained"] = _trained(OLD)
    m["crops_dir"] = str(args.crops)
    info = json.loads((Path(config.MODELS_DIR) / f"{NEW}.json").read_text())
    path = write_record(m, info)
    print("\n" + path.read_text())
    print(f"record: {path}")
    return 0 if decision(m)[1] else 3


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=("check", "train", "record"))
    ap.add_argument("--photos", type=Path, default=Path(config.SHEETS_DIR))
    ap.add_argument("--crops", type=Path, default=Path(config.CROPS_REAL_DIR))
    ap.add_argument("--model", default=NEW, help="check: the classifier that reads the crops to spot turned pages")
    ap.add_argument("--skip-training", action="store_true", help="train: measure and record only")
    args, extra = ap.parse_known_args(argv)
    if extra and args.stage != "train":
        ap.error(f"unrecognized arguments: {' '.join(extra)}")
    if args.stage == "check":
        return cmd_check(args)
    if args.stage == "train":
        return cmd_train(args, extra)
    return cmd_record(args)


if __name__ == "__main__":
    sys.exit(main())
