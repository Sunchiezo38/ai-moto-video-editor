from __future__ import annotations
import argparse, csv
from pathlib import Path
from .core import ArtifactStore
from .editorial.config import validate_config
import json

def main(argv=None):
    p=argparse.ArgumentParser(prog="moto"); sub=p.add_subparsers(dest="command",required=True)
    for name in ("ingest","analyze","story","music","plan","render","benchmark","run"):
        child=sub.add_parser(name)
        child.add_argument("--root",default=None); child.add_argument("--source-root",default=None); child.add_argument("--output",default=None)
    p.add_argument("--root",default="."); p.add_argument("--source-root"); p.add_argument("--output",default="Result")
    a=p.parse_args(argv); root=a.root or "."; output=a.output or "Result"; store=ArtifactStore(root,output,a.source_root)
    config=Path(root)/"config/global_footage_matcher_v1.json"
    if config.exists(): validate_config(json.loads(config.read_text(encoding="utf-8")))
    if a.command=="benchmark":
        pth=store.path("benchmark/gold_labels.csv"); pth.parent.mkdir(parents=True,exist_ok=True)
        if not pth.exists():
            with pth.open("w",newline="",encoding="utf-8") as f: csv.writer(f).writerow(["source_file","start","end","label","importance","keep_for_story","notes"])
        review=store.path("benchmark/shot_review.csv")
        if not review.exists():
            with review.open("w",newline="",encoding="utf-8") as f: csv.writer(f).writerow(["shot_id","decision","notes"])
        store.path("benchmark/BENCHMARK_REPORT.md").write_text("# Benchmark report\n\nHuman labels are required before AUTO_SHOT_KEEP_RATE is available.\n",encoding="utf-8")
        print(f"GOLD TEMPLATE: {pth}"); print(f"REVIEW: {review}"); return 0
    print(f"product core command={a.command} output={store.output}")
    return 0
if __name__=="__main__": raise SystemExit(main())
