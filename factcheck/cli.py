"""Command-line interface.

  python -m factcheck generate            # (re)build synthetic corpus, claims and drafts in data/
  python -m factcheck evaluate            # 5-fold CV metrics -> outputs/metrics.json + docs/*.png
  python -m factcheck verify "The Veltrix Aero lasts 6 hours on one charge."
  python -m factcheck check data/drafts/product_copy_earbuds.txt --html out.html --json out.json
  python -m factcheck demo                # all of the above for the bundled drafts
  python -m factcheck serve --port 8000   # FastAPI (needs uvicorn)
"""
from __future__ import annotations

import argparse
import json
import sys
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def main(argv: list[str] | None = None) -> int:
    warnings.filterwarnings("ignore", category=FutureWarning)
    ap = argparse.ArgumentParser(prog="factcheck", description="Claim fact-checker with evidence retrieval")
    ap.add_argument("--data", default=str(ROOT / "data"))
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("generate")
    ev = sub.add_parser("evaluate")
    ev.add_argument("--out", default=str(ROOT / "outputs"))
    ev.add_argument("--docs", default=str(ROOT / "docs"))
    v = sub.add_parser("verify")
    v.add_argument("claim")
    c = sub.add_parser("check")
    c.add_argument("file")
    c.add_argument("--html")
    c.add_argument("--json")
    d = sub.add_parser("demo")
    d.add_argument("--out", default=str(ROOT / "outputs"))
    d.add_argument("--docs", default=str(ROOT / "docs"))
    s = sub.add_parser("serve")
    s.add_argument("--port", type=int, default=8000)
    a = ap.parse_args(argv)

    from .corpus import write_dataset
    if a.cmd == "generate":
        print(json.dumps(write_dataset(Path(a.data))))
        return 0
    if a.cmd == "serve":
        import uvicorn
        from .api import create_app
        uvicorn.run(create_app(a.data), host="127.0.0.1", port=a.port)
        return 0

    from .checker import FactChecker
    from .report import to_html, to_json
    if a.cmd == "verify":
        print(to_json(FactChecker.from_data_dir(a.data).verify(a.claim).to_dict()))
        return 0
    if a.cmd == "check":
        rep = FactChecker.from_data_dir(a.data).check_draft(Path(a.file).read_text())
        if a.html:
            Path(a.html).write_text(to_html(rep, f"Fact-check: {Path(a.file).name}"))
        if a.json:
            Path(a.json).write_text(to_json(rep))
        s = rep["summary"]
        print(f"{s['checked_claims']} claims: {s['SUPPORTED']} supported, {s['REFUTED']} refuted, "
              f"{s['NOT ENOUGH INFO']} not enough info; publish_ready={s['publish_ready']}")
        return 0 if s["publish_ready"] else 2

    from .evaluate import plot_annotated_draft, plot_confusion, plot_per_class_f1, run_evaluation
    out, docs = Path(a.out), Path(a.docs)
    out.mkdir(parents=True, exist_ok=True)
    docs.mkdir(parents=True, exist_ok=True)
    if a.cmd == "demo":
        print("dataset:", json.dumps(write_dataset(Path(a.data))))
    res = run_evaluation(a.data, out)
    plot_confusion(res, docs / "confusion_matrices.png")
    plot_per_class_f1(res, docs / "per_class_f1.png")
    lr, base = res["cv"]["logistic_regression"], res["cv"]["overlap_baseline"]
    print(f"CV macro-F1: signals+LR {lr['macro_f1']:.4f} (acc {lr['accuracy']:.4f}) | "
          f"overlap baseline {base['macro_f1']:.4f} (acc {base['accuracy']:.4f})")
    print("retrieval:", json.dumps(res["retrieval"]))
    if a.cmd == "demo":
        fc = FactChecker.from_data_dir(a.data)
        summaries = {}
        for f in sorted((Path(a.data) / "drafts").glob("*.txt")):
            rep = fc.check_draft(f.read_text())
            (out / f"{f.stem}.report.json").write_text(to_json(rep))
            (out / f"{f.stem}.annotated.html").write_text(to_html(rep, f"Fact-check: {f.name}"))
            plot_annotated_draft(rep, docs / f"annotated_{f.stem}.png", f"Annotated draft: {f.name}")
            summaries[f.name] = rep["summary"]
            print(f.name, json.dumps(rep["summary"]))
        (out / "draft_summaries.json").write_text(json.dumps(summaries, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
