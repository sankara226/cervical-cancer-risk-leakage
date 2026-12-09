from __future__ import annotations

import argparse
import logging
from pathlib import Path

from . import pipeline, report
from .config import load_config

DISCLAIMER = ("Educational project on target leakage and honest evaluation. "
              "Not a diagnostic or clinical tool; never use it for medical decisions.")
STAGES = ("data", "audit", "compare", "threshold", "test", "report", "all")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="python -m cervical_risk", description=DISCLAIMER)
    p.add_argument("stage", choices=STAGES)
    p.add_argument("--config", type=Path, default=Path("configs/default.yaml"))
    p.add_argument("--data-path", type=Path, default=None, help="local CSV instead of downloading")
    p.add_argument("--docs", type=Path, nargs="+", default=[Path("README.md"), Path("docs/MODEL_CARD.md")],
                   help="markdown files whose results blocks are regenerated")
    p.add_argument("--part1-results", type=Path, default=Path("reports/part1_results.json"))
    p.add_argument("-v", "--verbose", action="store_true")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO,
                        format="%(levelname)s %(name)s: %(message)s")
    logging.getLogger("matplotlib").setLevel(logging.WARNING)
    cfg = load_config(args.config)
    stages = {
        "data": pipeline.run_data,
        "audit": pipeline.run_audit,
        "compare": pipeline.run_compare,
        "threshold": pipeline.run_threshold,
        "test": pipeline.run_test,
    }
    order = list(stages) if args.stage == "all" else [args.stage] if args.stage in stages else []
    for name in order:
        logging.info("Stage %s", name)
        stages[name](cfg, args.data_path)
    if args.stage in ("report", "all"):
        pipeline.run_figures(cfg, args.part1_results)
        results = pipeline.load_results(cfg)
        for doc in args.docs:
            logging.info("Updated %s blocks in %s", report.update_file(doc, results), doc)
    return 0
