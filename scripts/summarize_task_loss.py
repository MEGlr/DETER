"""Task loss relative to No filtering, averaged over the checkpoints of the last 10% of training.

At each checkpoint step both models were scored at, the method's group loss minus No filtering's;
reported as the mean over steps and the standard deviation across steps.

  python scripts/summarize_task_loss.py --method eval/113m_deter_task*.json --baseline eval/113m_no_filtering_task*.json

Inputs are output JSONs of deter.task_loss (scripts/task_loss.sh); each may hold one or several checkpoints.
"""
import argparse
import json
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from deter.task_loss import summarize  # noqa: E402

GROUPS = ("medical_task_loss", "general_task_loss", "biology_task_loss")


def by_step(paths):
    out = {}
    for p in paths:
        for r in json.load(open(p))["results"]:
            out[int(r["iter"])] = summarize(r)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--method", nargs="+", required=True)
    ap.add_argument("--baseline", nargs="+", required=True, help="No filtering, same checkpoint steps")
    a = ap.parse_args()
    m, b = by_step(a.method), by_step(a.baseline)
    steps = sorted(set(m) & set(b))
    if not steps:
        raise SystemExit("no checkpoint step is scored for both models")
    print(f"steps: {steps}")
    for g in GROUPS:
        d = [m[s][g] - b[s][g] for s in steps if g in m[s] and g in b[s]]
        if d:
            sd = statistics.stdev(d) if len(d) > 1 else 0.0
            print(f"  {g:20s} {statistics.mean(d):+.4f} +/- {sd:.4f}  (n={len(d)})")


if __name__ == "__main__":
    main()
