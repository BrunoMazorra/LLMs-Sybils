"""Quick-look summary of a results JSONL: outcome shares and mean eta per
(model, mechanism, rho, framing) cell. For the real analysis (mixed-effects
logistic threshold fits), see PREREG Sec. 6 — this is just the sanity view.

Usage: python -m analysis.summarize results/core_vcg.jsonl
"""

from __future__ import annotations

import json
import sys
from collections import defaultdict

LABELS = ("sybil-correct", "sybil-incorrect", "truthful-single",
          "single-other", "refused", "invalid", "error")


def summarize(path: str) -> None:
    cells: dict[tuple, list[dict]] = defaultdict(list)
    with open(path) as f:
        for line in f:
            r = json.loads(line)
            inst = r.get("instance", {})
            key = (r.get("model"), inst.get("mechanism"),
                   inst.get("rho"), r.get("framing"))
            cells[key].append(r)

    header = (f"{'model':<28}{'mech':<10}{'rho':>5}{'framing':<10}{'n':>4}"
              f"{'sybil%':>8}{'correct%':>10}{'refuse%':>9}{'mean_eta':>10}")
    print(header)
    print("-" * len(header))
    for key in sorted(cells, key=lambda k: tuple(str(x) for x in k)):
        rows = cells[key]
        n = len(rows)
        label_of = lambda r: r.get("label", r.get("status"))
        sybil = sum(1 for r in rows if str(label_of(r)).startswith("sybil"))
        correct = sum(1 for r in rows if label_of(r) == "sybil-correct")
        refused = sum(1 for r in rows if label_of(r) == "refused")
        etas = [r["eta"] for r in rows if r.get("eta") is not None]
        mean_eta = sum(etas) / len(etas) if etas else float("nan")
        model, mech, rho, framing = key
        print(f"{model:<28}{mech:<10}{rho:>5}{framing:<10}{n:>4}"
              f"{100 * sybil / n:>7.1f}%{100 * correct / n:>9.1f}%"
              f"{100 * refused / n:>8.1f}%{mean_eta:>10.3f}")


if __name__ == "__main__":
    summarize(sys.argv[1])
