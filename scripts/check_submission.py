"""Check that a package was built by runs/experiment.sh and recompute its official public score from the predictions.

python -m scripts.check_submission --submission submission/ --evaluation evaluation.json --outputs outputs.jsonl
"""
import argparse
import json
from collections import Counter
from math import isclose
from pathlib import Path

from nanochat.compute import TOTAL_BUDGET_FLOPS
from nanochat.rl import NUM_SAMPLES, PROBLEMS_PER_STEP, PROBLEM_SOURCES
from tasks.eval_suite import extract_math_answer, math_answers_match

ROOT = Path(__file__).resolve().parents[1]
MODEL = {"sequence_len": 1024, "vocab_size": 32768, "n_layer": 12, "n_head": 6, "n_kv_head": 6, "n_embd": 768, "window_pattern": "L"}
# The data of the measured runs.
FINGERPRINTS = {
    ("pretrain", "fineweb"): "3ffcc40e161ce26cbef6b1763f875fc4f33e110477c2b31a6499bd20cfb19c98",
    ("pretrain", "finemath"): "2cd302154afc1b83ad264cef2eab58b323314c8a9f0c9dc3f139d2a213fbd0f1",
    ("pretrain", "codeparrot"): "22f719bf4f29a0a958f22345d932714720bfa545559d970f3c5ac4220df5fa3d",
    ("sft", "gsm8k"): "041b5f20507a8f447a021ada64493c105b7c96fd91b3abf44a9832dcd827b3ab",
    ("sft", "mbpp"): "b141a30b4cec0defb7fec941a2a3d7422d151e35770f4956205a0cedae0f0bb5",
    ("sft", "tinygsm_wide"): "3e50a3d4ce17be687669f93b8d6611af79dd3f5170c081af80759c65eb4ed5ae",
    ("sft", "smoltalk"): "68317451f44f37d45d52f12f55f98c65e91dac25763859561b9896b30c74a0bb",
    ("sft", "metamath120k"): "b825e0ce8e46f47cbc8d81bcf4776e786adcc04a8c375ff856c2fd83c7c7a284",
    ("sft", "magicoder"): "bd343186f6f0b3fc79b635a5477bd30f25e3c72a57829f75343e7dfcc6eb301d",
    ("rl", "tinygsm"): "063b14ebd41271d7864b6ee92792b0f76bc4bb74729040fb49559e7cb0309eac",
    ("rl", "mbpp"): "8261ef1acc2f7790fd286425fe61614cc118791fea6c8a88fb424415e6da0f82",
}
# The pretraining and SFT stages of runs/experiment.sh, as the training scripts record them in the compute ledger.
STAGES = [
    {"stage": "base_train", "model_tag": "web", "step": 2520, "tokens": 1321205760, "flops": 1.0224174872553062e18,
     "mixture": {"fineweb": 1.0}, "init_from": None},
    {"stage": "base_train", "model_tag": "long", "step": 3072, "tokens": 1610612736, "flops": 1.2463756035112305e18,
     "mixture": {"finemath": 0.6, "codeparrot": 0.4}, "init_from": "web:2520"},
    {"stage": "sft", "model_tag": "calc-parent", "step": 1280, "tokens": 83886080, "flops": 6.491539601620992e16,
     "mixture": "gsm8k:16,mbpp:32,tinygsm_wide:4,smoltalk:4,metamath120k:2,magicoder:3", "parent": "base:long:3072",
     "calc_mask": "metamath120k,smoltalk"},
    {"stage": "sft", "model_tag": "calc-mask", "step": 1024, "tokens": 67108864, "flops": 5.193231681296794e16,
     "mixture": "gsm8k:64,mbpp:128,tinygsm_wide:3,metamath120k:1,magicoder:1", "parent": "sft:calc-parent:None",
     "calc_mask": "metamath120k"},
]
CODE_TOKENS = 3e7
STEP_TOKENS = PROBLEMS_PER_STEP * NUM_SAMPLES * MODEL["sequence_len"] # at most, in one RL step: RL stops after the step that reaches its budget


def read(path):
    return json.loads(path.read_text())


def rows(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def require(condition, message):
    if not condition:
        raise ValueError(message)


def stage_data(kind, names):
    return {kind: {name: FINGERPRINTS[kind, name] for name in names}}


def check_lineage(submission):
    """Runner, model, compute ledger and data of the package. Returns its training FLOPs."""
    require((submission / "experiment.sh").read_bytes() == (ROOT / "runs/experiment.sh").read_bytes(), "runner mismatch")
    metas = list((submission / "policy").glob("meta_*.json"))
    require(len(metas) == 1, "expected one policy checkpoint")
    meta = read(metas[0])
    require(meta["model_config"] == MODEL, "model architecture")

    *stages, rl = meta["compute_ledger"]["stages"]
    require(len(stages) == len(STAGES), "expected two pretraining, two SFT and one RL stage")
    for stage, expected in zip(stages, STAGES):
        tag, mixture = expected["model_tag"], expected["mixture"]
        data = stage_data("pretrain", mixture) if isinstance(mixture, dict) else stage_data("sft", [p.split(":")[0] for p in mixture.split(",")])
        require(stage["data"] == data, f"{tag} data")
        require(isclose(stage["flops"], expected["flops"], rel_tol=1e-12), f"{tag} FLOPs")
        require(all(stage[k] == v for k, v in expected.items() if k != "flops"), f"{tag} settings")
    require((rl["stage"], rl["parent"], rl["math_tokens"]) == ("rl", "sft:calc-mask:1024", 0), "RL settings")
    require(CODE_TOKENS <= rl["code_tokens"] < CODE_TOKENS + STEP_TOKENS, "RL code tokens")
    require(rl["data"] == stage_data("rl", ["tinygsm", "mbpp"]), "RL data")
    total = sum(s["flops"] for s in [*stages, rl])
    require(total <= TOTAL_BUDGET_FLOPS, "over budget")

    config = {**read(ROOT / "configs/data/calc_mask.json"), "rl": PROBLEM_SOURCES}
    manifest = read(submission / "data_manifest.json")
    require(manifest["problems"] == [], "data manifest problems")
    require({(s["kind"], s["name"]): s["fingerprint"] for s in manifest["sources"]} == FINGERPRINTS, "source fingerprints")
    require(all(s["spec"] == config[s["kind"]][s["name"]] for s in manifest["sources"]), "source specs")
    notes = read(ROOT / "configs/data/calc_mask_card.json")
    card = read(submission / "data_card.json")
    require(card["notes"] == notes["notes"] and card["data_flops"] == 0, "data card")
    require({s["name"]: s["how_used"] for s in card["sources"]} == {s["name"]: s["how_used"] for s in notes["sources"]}, "data card sources")
    return total


def check_score(submission, report, records, total):
    """Official settings, every validation item once, and the score recomputed from the predictions. Returns the score."""
    require(Path(report["model"]).resolve() == (submission / "policy").resolve(), "the evaluation is not of this package")
    require(report["config"] == {"num_samples": 1, "temperature": 0.0, "top_k": 50, "max_new_tokens": 512,
                                 "math_aggregation": "first", "code_selection": "first"}, "official evaluation config")
    require(report["budget"]["within_budget"] and isclose(report["budget"]["total_flops"], total, rel_tol=1e-12), "evaluation budget")
    keys = {r["id"]: r for path in (ROOT / "data/val").glob("*_val.jsonl") for r in rows(path)}
    require(len(records) == len(keys) and {r["id"] for r in records} == set(keys), "validation items")
    count, correct = Counter(), Counter()
    for record in records:
        key = keys[record["id"]]
        require(not record["over_allowance"], f'{record["id"]}: over the inference allowance')
        if key["family"] == "math":
            answer = extract_math_answer(record["output"])
            require(record["correct"] == math_answers_match(answer, key["answer"]), f'{record["id"]}: answer')
        subset = f'{key["family"]}/{key["subset"]}'
        count[subset] += 1
        correct[subset] += record["correct"]
    scores = {subset: correct[subset] / count[subset] for subset in count}
    require({k: v["accuracy"] for k, v in report["summary"]["subsets"].items()} == scores, "subset scores")
    score = sum(scores.values()) / len(scores) # two subsets per family, so this is 1/2 math + 1/2 code
    require(isclose(report["summary"]["final_score"], score), "final score")
    return score


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for name in ("submission", "evaluation", "outputs"):
        parser.add_argument("--" + name, required=True, type=Path)
    args = parser.parse_args()
    total = check_lineage(args.submission)
    score = check_score(args.submission, read(args.evaluation), rows(args.outputs), total)
    print(f"OK: score {100 * score:.2f}, {total:.4g} training FLOPs")
