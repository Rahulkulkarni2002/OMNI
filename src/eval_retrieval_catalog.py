"""Check the catalog TOOL on its own: does query_model_catalog return the right models?

eval_correctness_catalog.py checks the final answer. This script checks one step earlier: it calls
the tool directly with fixed filters and compares the models it returns with the models
worked out from data/model_catalog/model_catalog.csv in plain Python (no SQL).
If an answer is wrong, this shows whether the tool or the LLM made the mistake.
No LLM is called. It needs the database running.

Run from src/:
    python eval_retrieval_catalog.py
"""
import csv
import re

from tools import query_model_catalog

CATALOG = list(csv.DictReader(open("../data/model_catalog/model_catalog.csv", encoding="utf-8")))


def norm(text):
    return re.sub(r"[^a-z0-9]", "", text.lower())


def names(test):
    return {r["model_name"] for r in CATALOG if test(r)}


def by_name(text):
    return names(lambda r: norm(text) in norm(r["model_name"]) or norm(text) in norm(r["model_id"]))


def on_gpu(gpu):
    return names(lambda r: norm(gpu) in norm(r["verified_gpus"]))


def with_precision(p):
    return names(lambda r: p in r["precisions"].split("; "))


def returned_models(output):
    """Model names in the tool's text output. Each result line starts with 'name (id, type):'."""
    if output.startswith("No models"):
        return set()
    return {line.split(" (")[0] for line in output.splitlines()[1:] if " (" in line}


# (label, filters sent to the tool, expected models from the CSV)
CASES = [
    ("one model by name", {"model_name": "Llama 3.1 8B Instruct"}, by_name("Llama 3.1 8B Instruct")),
    ("one model by name", {"model_name": "Llama 3.3 70B Instruct"}, by_name("Llama 3.3 70B Instruct")),
    ("two variants by name", {"model_name": "Nemotron 3 Ultra 550B"}, by_name("Nemotron 3 Ultra 550B")),
    ("verified on A10G", {"required_gpu": "A10G"}, on_gpu("A10G")),
    ("verified on L40S", {"required_gpu": "L40S"}, on_gpu("L40S")),
    ("L40S written as 'L40S GPU'", {"required_gpu": "L40S GPU"}, on_gpu("L40S")),
    ("L40S with empty and zero filters (the old bug)",
     {"required_gpu": "L40S", "model_name": "", "precision": "", "needs_at_least_gpus": 0, "offers_gpu_count": 0},
     on_gpu("L40S")),
    ("supports FP8", {"precision": "FP8"}, with_precision("FP8")),
    ("FP8 and verified on H100", {"precision": "FP8", "required_gpu": "H100"}, with_precision("FP8") & on_gpu("H100")),
    ("needs at least 8 GPUs", {"needs_at_least_gpus": 8},
     names(lambda r: r["min_gpu_count"] and int(r["min_gpu_count"]) >= 8)),
    ("offers a 2-GPU configuration", {"offers_gpu_count": 2}, names(lambda r: "2" in r["gpu_counts"].split("; "))),
    ("a model that does not exist", {"model_name": "no-such-model-xyz"}, set()),
]


def main():
    passed = 0
    for i, (label, filters, expected) in enumerate(CASES, start=1):
        got = returned_models(query_model_catalog(**filters))
        ok = got == expected
        passed += ok
        print(f"[{i:>2}] {'PASS' if ok else 'FAIL'}  {label}: expected {len(expected)}, returned {len(got)}"
              + ("" if ok else f", missing {sorted(expected - got)}, extra {sorted(got - expected)}"))
    print(f"\nCatalog tool: {passed}/{len(CASES)} checks return exactly the right models")


if __name__ == "__main__":
    main()
