"""Command-line interface: ``ddeg synth`` and ``ddeg run``."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from .pipeline import run
from .synthetic import make_synthetic


def main(argv=None) -> None:
    p = argparse.ArgumentParser(prog="ddeg", description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("synth", help="write a synthetic indicator file")
    s.add_argument("--out", default="data/synthetic/indicators_synthetic.csv")
    s.add_argument("--n", type=int, default=492)
    s.add_argument("--seed", type=int, default=2025)

    r = sub.add_parser("run", help="run the full two-stage analysis")
    r.add_argument("--indicators", required=True, help="CSV/XLSX with columns I001..I198")
    r.add_argument("--out", default="outputs")
    r.add_argument("--legacy-group-scores", default=None,
                   help="optional table of group scores used by the exploratory single-stage solution")
    r.add_argument("--model", default="models/typology_model.joblib")
    r.add_argument("--n-rep", type=int, default=100)

    a = p.parse_args(argv)
    if a.cmd == "synth":
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        make_synthetic(a.n, a.seed).to_csv(a.out, index=False)
        print(f"written {a.out}")
    else:
        summary = run(a.indicators, a.out, a.legacy_group_scores, a.model, a.n_rep)
        print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
