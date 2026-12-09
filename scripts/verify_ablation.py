"""Check the d12 lineage, the calculator mask, the data order and all predictions before accepting an ablation result.

python -m scripts.verify_ablation <recipe>    (after runs/ablations/<recipe>.sh, with the same NANOCHAT_BASE_DIR)
"""
import json
import os
import sys
from pathlib import Path


def read(path):
    return json.loads(path.read_text())


# Training FLOPs of the measured checkpoints.
FINAL = 2_385_640_803_595_714_560   # runs/experiment.sh and the no-mask ablation
SCALED = 1_524_294_642_705_629_184  # the course baseline with 3,672 web updates
# Pretraining steps per stage, SFT updates per stage, global SFT batch, training FLOPs and the --calc-mask per SFT stage.
recipes = {
    "no-mask": ([2520, 3072], [1280, 1024], 64, FINAL, [None, None]),
    "scaled-baseline": ([3672], [85], 512, SCALED, [None]),
}
name = sys.argv[1]
base_steps, sft_steps, batch, flops, masks = recipes[name]
root = Path(os.environ["NANOCHAT_BASE_DIR"])
out = root / "results" / name
meta = root / "chatsft_checkpoints" / name / f"meta_{sft_steps[-1]:06}.json"
stages = read(meta)["compute_ledger"]["stages"]
sft = stages[len(base_steps):]
assert [s["step"] for s in stages] == base_steps + sft_steps
assert [s["stage"] for s in stages] == ["base_train"] * len(base_steps) + ["sft"] * len(sft_steps)
assert [s["tokens"] for s in sft] == [n * batch * 1024 for n in sft_steps]
assert [s.get("calc_mask") for s in sft] == masks
assert all("gsm_schedule" not in s for s in sft)  # default data order
ev = read(out / "evaluation.json")
spent = int(ev["budget"]["total_flops"])
assert spent == sum(int(s["flops"]) for s in stages) == flops
assert ev["budget"]["within_budget"] and ev["budget"]["data_flops"] == 0
rows = [json.loads(line) for line in (out / "outputs.jsonl").read_text().splitlines()]
assert len(rows) == len({r["id"] for r in rows}) == 638
assert ev["config"]["num_samples"] == 1 and ev["config"]["temperature"] == 0
assert ev["config"]["max_new_tokens"] == 512
assert ev["summary"]["inference_tokens_per_problem"]["over_allowance"] == 0
print(f"{name}: {ev['summary']['final_score']:.8f}, {spent} FLOPs")
(out / "verified").touch(exist_ok=False)
