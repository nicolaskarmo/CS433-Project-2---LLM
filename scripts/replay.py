"""Replay the first public evaluation batch before the solver extracts final answers."""
import argparse
import json
import re
from pathlib import Path


def replay(model_spec):
    import torch
    from nanochat.checkpoint_manager import load_model_spec
    from nanochat.common import autodetect_device_type, compute_init
    from nanochat.inference import MeteredLM, item_seed, load_solver_class
    from scripts.evaluate import OFFICIAL_CONFIG, SOLVER
    from tasks.eval_suite import load_suite, public_view, score_item

    *_, device = compute_init(autodetect_device_type())
    model, tokenizer, _ = load_model_spec(model_spec, device, phase="eval")
    lm = MeteredLM(model, tokenizer)
    solver = load_solver_class(SOLVER)({"policy": lm}, OFFICIAL_CONFIG)
    # Preserve the official batch shape (200 arithmetic and 56 GSM8K questions).
    items = load_suite("data/val", families=("math", "code"))[:256]
    views = [public_view(item) for item in items]
    with torch.inference_mode():
        lm.reset()
        completions = lm.generate_many(
            [lm.render_chat(v["question"]) for v in views], keys=[v["id"] for v in views],
            num_samples=solver.num_samples, max_tokens=solver.max_new_tokens,
            temperature=solver.temperature, top_k=solver.top_k, seeds=[item_seed(v["id"]) for v in views],
        )
    for item, samples in zip(items, completions):
        raw = lm.decode(samples[0])
        correct, extracted = score_item(item, solver.aggregate_math([raw]))
        yield {"id": item["id"], "subset": item["subset"], "question": item["question"],
               "answer": item["answer"], "correct": bool(correct), "extracted": extracted,
               "calls": raw.count("<|python_start|>"), "raw": raw}


def summarise(records):
    rows = [r for r in records if r["subset"] == "arithmetic"]
    if len(rows) != 200 or len({r["id"] for r in rows}) != 200:
        raise ValueError("Expected 200 distinct public arithmetic questions")
    calls = [r for r in rows if r["calls"] > 0]
    expression = re.compile(r"####\s*-?\d+\s*[-+*/x×]\s*\d")
    return {
        "problems": len(rows),
        "correct": sum(r["correct"] for r in rows),
        "with_call": len(calls),
        "correct_with_call": sum(r["correct"] for r in calls),
        "answer_phrase": sum("The answer is:" in r["raw"] for r in rows),
        "expression": sum(bool(expression.search(r["raw"])) for r in rows),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("model", nargs="?", help="Checkpoint spec or packaged policy directory")
    source.add_argument("--input", type=Path, help="Previously saved replay JSONL")
    parser.add_argument("output", nargs="?", type=Path, help="Save the raw batch to a new JSONL file")
    args = parser.parse_args()
    if args.input:
        records = [json.loads(line) for line in args.input.read_text().splitlines()]
    else:
        if args.output and args.output.exists():
            parser.error(f"Output already exists: {args.output}")
        records = list(replay(args.model))
    summary = summarise(records)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("x") as out:
            for row in records:
                print(json.dumps(row), file=out)
    print(json.dumps(summary, indent=2))
