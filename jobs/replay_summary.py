# Table 2 format: arithmetic answers split by whether the model called the calculator.
import json, glob
print(f"{'model':18}{'calls':>7}{'correct':>9}{'typed':>7}{'correct':>9}{'acc':>7}{'TheAnswerIs':>13}")
for f in sorted(glob.glob("results/replay/*.jsonl")):
    rows = [json.loads(l) for l in open(f)]
    ar = [r for r in rows if "arithmetic" in r["subset"]]
    c = [r for r in ar if r["calls"] > 0]; t = [r for r in ar if r["calls"] == 0]
    tai = sum("The answer is:" in r["raw"] for r in ar)
    print(f"{f.split('/')[-1][:-6]:18}{len(c):7}{sum(r['correct'] for r in c):9}{len(t):7}"
          f"{sum(r['correct'] for r in t):9}{100*sum(r['correct'] for r in ar)/len(ar):6.1f}%{tai:13}")
