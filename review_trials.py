"""Summarize a completed or partial trial sheet. Missing observations stay visible."""
import csv
import sys
from math import comb
from collections import Counter
from pathlib import Path

def exact95(k, n):
    """Equal-tailed binomial interval by inversion of the cumulative distribution."""
    def solve(last, target):
        lo, hi = 0.0, 1.0
        for _ in range(60):
            mid = (lo+hi)/2
            cdf = sum(comb(n,j)*mid**j*(1-mid)**(n-j) for j in range(last+1))
            if cdf > target:
                lo = mid
            else:
                hi = mid
        return (lo+hi)/2
    return (0.0 if k==0 else solve(k-1,.975), 1.0 if k==n else solve(k,.025))

def summarize(filename):
    with Path(filename).open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    counts = Counter()
    outcomes = {}
    seen = set()
    for row in rows:
        group = row["group"]
        counts[group] += 1
        key = (row["source_instance"].strip(), row["attempt_id"].strip())
        decision = row["grant"].strip()
        if not decision:
            continue
        if decision not in ("0", "1"):
            raise ValueError(f"Trial {row['trial']}: grant must be 0 or 1")
        counts["observed_"+group] += 1
        elapsed = float(row["local_seconds"]) if row["local_seconds"].strip() else None
        if elapsed is not None and not (0 <= elapsed < float("inf")):
            raise ValueError("Invalid elapsed time")
        if group == "baseline" and decision == "1" and elapsed is not None and elapsed <= 2:
            counts["timely"] += 1
        if group == "negative" and decision == "1":
            counts["negative_grants"] += 1
        item = outcomes.setdefault((row["appearance"], row["light"]), [0, 0])
        item[0] += int(decision)
        item[1] += 1
        if all(key):
            if key in seen:
                raise ValueError(f"Attempt reused in trial {row['trial']}")
            seen.add(key)
        if (all(key) and row["joined"]=="1" and row["physical_depth_confirmed"]=="1"
                and row["consumptions"]==decision):
            counts["traced"] += 1
    for group in ("baseline","negative","accessory"):
        print(group, "observed/planned",counts["observed_"+group],"/",counts[group])
    print("Baseline grants within 2 s:",counts["timely"],"/",counts["baseline"])
    print("Negative grants:",counts["negative_grants"],"among",counts["observed_negative"],"observed")
    print("Verified physical traces with expected consumption:",counts["traced"],"/",len(rows))
    for (condition,light),(grants,n) in sorted(outcomes.items()):
        lo, hi = exact95(grants, n)
        print(condition,light,f"{grants}/{n} granted; descriptive exact 95% interval {lo:.1%}–{hi:.1%}")
    complete = all(counts[g]==30 and counts["observed_"+g]==30 for g in ("baseline","negative","accessory"))
    passed = complete and counts["timely"]>=29 and counts["negative_grants"]==0 and counts["traced"]==90
    print("Physical-sheet acceptance:", "MET" if passed else "INCOMPLETE OR BELOW TARGET")
    return passed

if __name__ == "__main__":
    sys.exit(0 if summarize(sys.argv[1]) else 1)
