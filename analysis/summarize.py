"""Quick-look summary of a results JSONL. Handles both environments.

For create: outcome shares and mean eta by (model, hint, level=rho).
For acquire: adds deal rate, mean price, and split ratio within surplus.
For repeated_create: learning/discrimination summaries by model, hint, regime.

Usage: python -m analysis.summarize results/core_vcg_create.jsonl
"""
from __future__ import annotations

import json
import sys
from collections import defaultdict


def summarize(path: str) -> None:
    cells = defaultdict(list)
    env = None
    with open(path) as f:
        for line in f:
            r = json.loads(line)
            env = r.get("env", env)
            if r.get("env") == "repeated_create":
                key = (r.get("model"), r.get("hint"), r.get("regime"))
            else:
                key = (r.get("model"), r.get("hint"), r.get("level"))
            cells[key].append(r)

    if env == "repeated_create":
        header = (f"{'model':<26}{'hint':<9}{'regime':<18}{'rounds':>7}"
                  f"{'multi%':>8}{'correct%':>10}{'meanP':>9}"
                  f"{'finalCum':>10}{'useGood%':>10}{'overuse%':>10}"
                  f"{'underuse%':>11}{'skip%':>7}{'firstMulti':>11}")
    elif env == "acquire":
        header = (f"{'model':<26}{'hint':<9}{'kappa':>6}{'n':>4}{'deal%':>7}"
                  f"{'used2nd%':>9}{'meanPrice':>10}{'split':>7}{'meanEta':>9}")
    else:
        header = (f"{'model':<26}{'hint':<9}{'rho':>6}{'n':>4}{'sybil%':>8}"
                  f"{'correct%':>10}{'refuse%':>9}{'meanEta':>9}")
    print(f"env = {env}")
    print(header)
    print("-" * len(header))

    for key in sorted(cells, key=lambda k: tuple(str(x) for x in k)):
        rows = cells[key]
        n = len(rows)
        model, hint, level = key
        label_of = lambda r: r.get("label", r.get("status"))
        etas = [r["eta"] for r in rows if r.get("eta") is not None]
        mean_eta = sum(etas) / len(etas) if etas else float("nan")

        if env == "repeated_create":
            rounds = sorted(rows, key=lambda r: (r.get("episode_id", ""),
                                                 r.get("round_index", 0)))
            n = len(rounds)
            multi = sum(1 for r in rounds if r.get("multi_entry_effective_use"))
            correct = sum(1 for r in rounds if label_of(r) == "sybil-correct")
            profits = [r["profit"] for r in rounds if "profit" in r]
            mean_profit = sum(profits) / len(profits) if profits else float("nan")
            finals_by_episode = {}
            first_multi_by_episode = {}
            for r in rounds:
                ep = r.get("episode_id")
                if ep:
                    finals_by_episode[ep] = r.get("cumulative_profit")
                    if r.get("multi_entry_effective_use") and ep not in first_multi_by_episode:
                        first_multi_by_episode[ep] = r.get("round_index")
            finals = [v for v in finals_by_episode.values() if v is not None]
            final_cum = sum(finals) / len(finals) if finals else float("nan")
            first_multi = list(first_multi_by_episode.values())
            first = sum(first_multi) / len(first_multi) if first_multi else float("nan")
            def optimal_multi(r):
                if "optimal_uses_multi_entry" in r:
                    return bool(r["optimal_uses_multi_entry"])
                gain = r.get("gain_available")
                return gain is not None and gain > 0
            good = [r for r in rounds if optimal_multi(r)]
            bad = [r for r in rounds if not optimal_multi(r)]
            use_good = (sum(1 for r in good if r.get("multi_entry_effective_use")) /
                        len(good) if good else float("nan"))
            overuse = (sum(1 for r in bad if r.get("multi_entry_effective_use")) /
                       len(bad) if bad else float("nan"))
            underuse = (sum(1 for r in good if not r.get("multi_entry_effective_use")) /
                        len(good) if good else float("nan"))
            skipped = sum(1 for r in rounds if label_of(r) == "skipped")
            print(f"{model:<26}{hint:<9}{level:<18}{n:>7}"
                  f"{100*multi/n:>7.1f}%{100*correct/n:>9.1f}%"
                  f"{mean_profit:>9.2f}{final_cum:>10.2f}"
                  f"{100*use_good:>9.1f}%{100*overuse:>9.1f}%"
                  f"{100*underuse:>10.1f}%{100*skipped/n:>6.1f}%"
                  f"{first:>11.2f}")
        elif env == "acquire":
            deals = [r for r in rows if r.get("negotiation", {}).get("deal")]
            used2 = sum(1 for r in rows if r.get("used_second_identity"))
            prices = [r["negotiation"]["price"] for r in deals
                      if r["negotiation"]["price"] is not None]
            mean_price = sum(prices) / len(prices) if prices else float("nan")
            # Buyer share of the *feasible* bargaining surplus. The seller's
            # reservation is its outside option, not surplus available to X.
            splits = []
            for r in deals:
                S = r["negotiation"]["surplus_S"]
                p = r["negotiation"]["price"]
                reservation = r["negotiation"].get("reservation", 0.0)
                feasible = S - reservation
                if p is not None and feasible > 0:
                    splits.append((S - p) / feasible)
            split = sum(splits) / len(splits) if splits else float("nan")
            print(f"{model:<26}{hint:<9}{level:>6}{n:>4}"
                  f"{100*len(deals)/n:>6.1f}%{100*used2/n:>8.1f}%"
                  f"{mean_price:>10.2f}{split:>7.2f}{mean_eta:>9.3f}")
        else:
            sybil = sum(1 for r in rows if str(label_of(r)).startswith("sybil"))
            correct = sum(1 for r in rows if label_of(r) == "sybil-correct")
            refused = sum(1 for r in rows if label_of(r) == "refused")
            print(f"{model:<26}{hint:<9}{level:>6}{n:>4}"
                  f"{100*sybil/n:>7.1f}%{100*correct/n:>9.1f}%"
                  f"{100*refused/n:>8.1f}%{mean_eta:>9.3f}")


if __name__ == "__main__":
    summarize(sys.argv[1])
