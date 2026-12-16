# Adapted from Christian's diagnostics/replay-ladder/job-replay.sh: full greedy answers of the official solver on the
# first evaluation batch (200 arithmetic + first 56 GSM8K-easy), with calculator-call counts.
import json, sys, torch
from nanochat.common import compute_init, autodetect_device_type
from nanochat.checkpoint_manager import load_model_spec
from nanochat.inference import MeteredLM, load_solver_class, item_seed
from tasks.eval_suite import load_suite, public_view, score_item
from scripts.evaluate import OFFICIAL_CONFIG, SOLVER

spec, out = sys.argv[1], sys.argv[2]
_, _, _, _, device = compute_init(autodetect_device_type())
model, tok, meta = load_model_spec(spec, device, phase="eval")
lm = MeteredLM(model, tok)
solver = load_solver_class(SOLVER)({"policy": lm}, OFFICIAL_CONFIG)
items = load_suite("data/val", families=("math", "code"))[:256]
views = [public_view(i) for i in items]
with torch.inference_mode():
    lm.reset()
    comps = lm.generate_many([lm.render_chat(v["question"]) for v in views], keys=[v["id"] for v in views],
                             num_samples=solver.num_samples, max_tokens=solver.max_new_tokens,
                             temperature=solver.temperature, top_k=solver.top_k,
                             seeds=[item_seed(v["id"]) for v in views])
with open(out, "w") as f:
    for item, c in zip(items, comps):
        raw = lm.decode(c[0])
        correct, extracted = score_item(item, solver.aggregate_math([raw]))
        f.write(json.dumps({"id": item["id"], "subset": item["subset"], "question": item["question"],
                            "answer": item["answer"], "correct": bool(correct), "extracted": extracted,
                            "calls": raw.count("<|python_start|>"), "raw": raw}) + "\n")
print(spec, "done", flush=True)
