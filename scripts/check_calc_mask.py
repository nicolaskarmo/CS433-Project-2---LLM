"""Verify a packaged calc-mask run and reconstruct its official public score."""
import argparse
from collections import Counter
import hashlib
import json
from math import isclose
from pathlib import Path

from tasks.eval_suite import extract_math_answer, math_answers_match

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "configs/data"
# Measured lineage of the selected checkpoint, independent of run UUIDs and wall clock.
FINGERPRINTS = {
    "fineweb": "3ffcc40e161ce26cbef6b1763f875fc4f33e110477c2b31a6499bd20cfb19c98",
    "finemath": "2cd302154afc1b83ad264cef2eab58b323314c8a9f0c9dc3f139d2a213fbd0f1",
    "codeparrot": "22f719bf4f29a0a958f22345d932714720bfa545559d970f3c5ac4220df5fa3d",
    "gsm8k": "041b5f20507a8f447a021ada64493c105b7c96fd91b3abf44a9832dcd827b3ab",
    "mbpp": "b141a30b4cec0defb7fec941a2a3d7422d151e35770f4956205a0cedae0f0bb5",
    "tinygsm_wide": "3e50a3d4ce17be687669f93b8d6611af79dd3f5170c081af80759c65eb4ed5ae",
    "smoltalk": "68317451f44f37d45d52f12f55f98c65e91dac25763859561b9896b30c74a0bb",
    "metamath120k": "b825e0ce8e46f47cbc8d81bcf4776e786adcc04a8c375ff856c2fd83c7c7a284",
    "magicoder": "bd343186f6f0b3fc79b635a5477bd30f25e3c72a57829f75343e7dfcc6eb301d",
}
STAGES = [
    ("web", 2520, 1321205760, 1.0224174872553062e18, {"fineweb": 1.0}, None),
    ("long", 3072, 1610612736, 1.2463756035112305e18, {"finemath": 0.6, "codeparrot": 0.4}, "web:2520"),
    ("calc-parent", 1280, 83886080, 6.491539601620992e16, "gsm8k:16,mbpp:32,tinygsm_wide:4,smoltalk:4,metamath120k:2,magicoder:3", "base:long:3072"),
    ("calc-mask", 1024, 67108864, 5.193231681296794e16, "gsm8k:64,mbpp:128,tinygsm_wide:3,metamath120k:1,magicoder:1", "sft:calc-parent:None"),
]
CALC_MASK = {"calc-parent": "metamath120k,smoltalk", "calc-mask": "metamath120k"}


def retag(broad, final):
    """Model tags of the two SFT stages (the runner uses calc-parent and calc-mask)."""
    global STAGES, CALC_MASK
    STAGES = STAGES[:2] + [(broad,) + STAGES[2][1:], (final,) + STAGES[3][1:5] + (f"sft:{broad}:None",)]
    CALC_MASK = {broad: CALC_MASK["calc-parent"], final: CALC_MASK["calc-mask"]}


def read(path):
    return json.loads(path.read_text())


def rows(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(path):
    hasher = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            hasher.update(block)
    return hasher.hexdigest()


def check_lineage(submission):
    manifest = read(submission / "submission.json")
    require(manifest == {"models": {"policy": "policy"}, "data_card": "data_card.json",
                         "data_manifest": "data_manifest.json", "runner": "experiment.sh"}, "submission layout")
    require((submission / "experiment.sh").read_bytes() == (ROOT / "runs/experiment.sh").read_bytes(), "runner mismatch")
    policy = submission / "policy"
    require({p.name for p in policy.iterdir()} == {"model_001024.pt", "meta_001024.json", "tokenizer"}, "unexpected policy contents")
    require((policy / "model_001024.pt").stat().st_size > 0, "missing weights")
    for file in ("tokenizer.pkl", "token_bytes.pt"):
        require((policy / "tokenizer" / file).stat().st_size > 0, f"missing tokenizer file {file}")
    meta = read(policy / "meta_001024.json")
    require(meta["model_config"] == {"sequence_len": 1024, "vocab_size": 32768, "n_layer": 12, "n_head": 6,
                                     "n_kv_head": 6, "n_embd": 768, "window_pattern": "L"}, "model architecture")
    require(meta["max_seq_len"] == 1024 and meta["total_batch_size"] == 65536, "training tokens per step")
    options = meta["user_config"]
    broad, final = STAGES[2][0], STAGES[3][0]
    # the mask may come from --calc-mask or, in the experiment trainer, from CALC_MASK_SOURCES; the ledger records it
    require(options.get("calc_mask") in (None, CALC_MASK[final]), "final SFT mask option")
    final_settings = {"source": "sft", "model_tag": broad, "model_step": None, "output_tag": final,
                      "batch_size": 64, "load_optimizer": 1, "num_iterations": 1024, "init_lr_frac": 0.3,
                      "warmup_ratio": 0.0, "warmdown_ratio": 0.5, "final_lr_frac": 0.0, "val_every": -1,
                      "embedding_lr": None, "unembedding_lr": None, "matrix_lr": None,
                      "mixture": STAGES[-1][4]}
    require(all(options[k] == v for k, v in final_settings.items()), "final SFT settings")
    ledger = meta["compute_ledger"]
    stages = ledger["stages"]
    require(len(stages) == 4 and len({s["uid"] for s in stages}) == 4, "expected four distinct stages")
    for stage, (tag, step, tokens, flops, mixture, parent) in zip(stages, STAGES):
        pretraining = isinstance(mixture, dict)
        kind = "pretrain" if pretraining else "sft"
        names = list(mixture) if pretraining else [p.split(":")[0] for p in mixture.split(",")]
        expected = {"stage": "base_train" if pretraining else "sft", "model_tag": tag, "step": step,
                    "tokens": tokens, "mixture": mixture, "init_from" if pretraining else "parent": parent,
                    "data": {kind: {name: FINGERPRINTS[name] for name in names}}}
        if not pretraining:
            expected["specialist"] = "standard"
            expected["calc_mask"] = CALC_MASK[tag]
        require(all(stage[k] == v for k, v in expected.items()) and isclose(stage["flops"], flops, rel_tol=1e-12), f"{tag} ledger")
    require(all("gsm_schedule" not in s for s in stages), "SFT must use the default data order")
    total = sum(s["flops"] for s in stages)
    require(isclose(ledger["train_flops"], total, rel_tol=1e-12) and total <= 3e18, "ledger total")
    manifests = read(submission / "data_manifest.json")
    card = read(submission / "data_card.json")
    notes = read(DATA / "calc_mask_card.json")
    config = read(DATA / "calc_mask.json")
    require(manifests["problems"] == [] and len(manifests["sources"]) == 9, "missing or mismatched source manifest")
    require(len(card["sources"]) == 9 and card["data_flops"] == 0 and card["notes"] == notes["notes"], "data card")
    require({s["name"]: s["how_used"] for s in card["sources"]} == {s["name"]: s["how_used"] for s in notes["sources"]}, "source notes")
    require({s["name"]: s["fingerprint"] for s in manifests["sources"]} == FINGERPRINTS, "source fingerprints")
    for source in manifests["sources"]:
        require(source["spec"] == config[source["kind"]][source["name"]] and source["data_flops"] == 0, source["name"])
    return total


def check_score(args, total):
    report = read(args.evaluation)
    require(Path(report["model"]).resolve() == (args.submission / "policy").resolve(), "evaluation must use this package")
    require(report["suite"] == "data/val" and report["config"] == {
        "num_samples": 1, "temperature": 0.0, "top_k": 50, "max_new_tokens": 512,
        "math_aggregation": "first", "code_selection": "first"}, "official evaluation config")
    require(report["budget"]["within_budget"] and report["budget"]["data_flops"] == 0 and
            isclose(report["budget"]["total_flops"], total, rel_tol=1e-12), "evaluation budget")
    keys = {r["id"]: r for p in (ROOT / "data/val").glob("*_val.jsonl") for r in rows(p)}
    records = rows(args.outputs)
    require(len(keys) == len(records) == 638 and {r["id"] for r in records} == set(keys), "validation item IDs")
    counts, correct = Counter(), Counter()
    for record in records:
        key = keys[record["id"]]
        subset = f'{key["family"]}/{key["subset"]}'
        require((record["family"], record["subset"]) == (key["family"], key["subset"]) and
                type(record["correct"]) is bool and not record["over_allowance"], record["id"])
        if key["family"] == "math":
            answer = extract_math_answer(record["output"])
            require(record["extracted"] == answer and record["correct"] == math_answers_match(answer, key["answer"]), record["id"])
        counts[subset] += 1
        correct[subset] += record["correct"]
    scores = {k: correct[k] / count for k, count in counts.items()}
    summary = report["summary"]
    require(counts == {"code/mbpp_easy": 91, "code/python_math": 200, "math/arithmetic": 200, "math/gsm8k_easy": 147}, "subset counts")
    for key, score in scores.items():
        require(summary["subsets"][key] == {"accuracy": score, "n": counts[key]}, key)
    for family in ("math", "code"):
        require(isclose(summary["families"][family], sum(v for k, v in scores.items() if k.startswith(family + "/")) / 2), family)
    macro = sum(scores.values()) / len(scores)
    require(isclose(summary["final_score"], macro) and summary["num_problems"] == len(records), "macro score")
    if args.reference_outputs:
        reference = rows(args.reference_outputs)
        require(len(reference) == len(records) and {r["id"]: r for r in reference} == {r["id"]: r for r in records},
                "item-level differences from the checkpoint evaluation")
    print(f"{len(records)} items, macro {macro:.6%}, training FLOPs {total:.12g}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("submission", "evaluation", "outputs"):
        parser.add_argument("--" + name, required=True, type=Path)
    parser.add_argument("--reference-outputs", type=Path, help="also require the checkpoint evaluation's exact outputs")
    parser.add_argument("--tags", default="calc-parent,calc-mask", help="model tags of the two SFT stages")
    args = parser.parse_args()
    retag(*args.tags.split(","))
    check_score(args, check_lineage(args.submission))


if __name__ == "__main__":
    main()
