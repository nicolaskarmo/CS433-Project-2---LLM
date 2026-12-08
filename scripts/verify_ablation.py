"""Check the measured d12 lineage and all predictions before accepting a Table II result."""
import json
import os
import sys
from pathlib import Path

def read(path):
    return json.loads(path.read_text())

# Pretraining steps for each stage, SFT updates and global SFT batch.
recipes = {
    "scaled-baseline": ([3672], 85, 512),
    "small-batch": ([2520, 1157], 640, 64),
    "longer-sft": ([2520, 1077], 1280, 64),
    "domain-continuation": ([2520, 1077], 1280, 64),
}
name = sys.argv[1]
base_steps, updates, batch = recipes[name]
root = Path(os.environ["NANOCHAT_BASE_DIR"])
out = root / "results" / name
meta = root / "chatsft_checkpoints" / name / f"meta_{updates:06}.json"
stages = read(meta)["compute_ledger"]["stages"]
assert [s["step"] for s in stages] == base_steps + [updates]
assert [s["stage"] for s in stages] == ["base_train"] * len(base_steps) + ["sft"]
assert stages[-1]["tokens"] == updates * batch * 1024
ev = read(out / "evaluation.json")
spent = int(ev["budget"]["total_flops"])
assert spent == sum(int(s["flops"]) for s in stages) == 1_524_294_642_705_629_184
target = 1_524_427_364_263_081_472  # archived cross-RL checkpoint
assert abs(spent - target) * 10000 <= target
assert ev["budget"]["within_budget"] and ev["budget"]["data_flops"] == 0
rows = [json.loads(line) for line in (out / "outputs.jsonl").read_text().splitlines()]
assert len(rows) == len({r["id"] for r in rows}) == 638
assert ev["config"]["num_samples"] == 1 and ev["config"]["temperature"] == 0
assert ev["config"]["max_new_tokens"] == 512
assert ev["summary"]["inference_tokens_per_problem"]["over_allowance"] == 0
print(f"{name}: {ev['summary']['final_score']:.8f}, {spent} FLOPs, signed residual {spent-target}")
(out / "verified").touch(exist_ok=False)
