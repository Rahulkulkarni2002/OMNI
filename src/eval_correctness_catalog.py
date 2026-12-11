"""Check answers for CORRECTNESS, not just faithfulness.

For the questions whose right answer can be computed from the model catalog, this script
works out the expected answer from data/model_catalog/model_catalog.csv and compares it
with what the agent said (the answers saved by evaluate.py in eval_raw_results.json).
No LLM is involved, so the result is exact and repeatable.

It covers the catalog part of 10 of the 15 questions. Docs answers have no computable
expected answer; eval_correctness_docs.py checks those against an answer key.

Run from src/ (after evaluate.py):
    python eval_correctness_catalog.py
"""
import csv
import json
import re

CATALOG = list(csv.DictReader(open("../data/model_catalog/model_catalog.csv", encoding="utf-8")))
ANSWERS = {r["id"]: r for r in json.load(open("eval_raw_results.json", encoding="utf-8"))}
MODEL_NAMES = [r["model_name"] for r in CATALOG]
ALL_PRECISIONS = sorted({p for r in CATALOG for p in r["precisions"].split("; ") if p})


def row(model_name):
    return next(r for r in CATALOG if r["model_name"] == model_name)


def models_where(test):
    return {r["model_name"] for r in CATALOG if test(r)}


def models_mentioned(answer):
    """Catalog models named in the answer. Longer names are matched first and blanked out,
    so 'inkling-small' is not also counted as 'Inkling'."""
    text, found = answer.lower(), set()
    for name in sorted(MODEL_NAMES, key=len, reverse=True):
        pattern = re.escape(name.lower())
        if re.search(pattern, text):
            found.add(name)
            text = re.sub(pattern, " " * len(name), text)
    return found


def norm(text):
    return re.sub(r"[^a-z0-9]", "", text.lower())


def check_model_set(answer, expected):
    got = models_mentioned(answer)
    return got == expected, f"expected {len(expected)}, listed {len(got)}, missing {sorted(expected - got)}, extra {sorted(got - expected)}"


def check_precisions(answer, model_names):
    """Every precision of the model(s) must be named, and no precision they do not support."""
    expected = {p for m in model_names for p in row(m)["precisions"].split("; ")}
    named = {p for p in ALL_PRECISIONS if re.search(r"(?<![a-z0-9])" + re.escape(p.lower()) + r"(?![a-z0-9])", answer.lower())}
    return named == expected, f"expected {sorted(expected)}, named {sorted(named)}"


def check_gpus(answer, model_name):
    expected = [g.replace("NVIDIA-", "") for g in row(model_name)["verified_gpus"].split("; ")]
    missing = [g for g in expected if norm(g) not in norm(answer)]
    return not missing, f"expected {len(expected)} GPUs, missing {missing}"


def check_number(answer, number):
    words = {1: "one", 2: "two", 4: "four", 8: "eight"}
    ok = bool(re.search(rf"(?<![0-9.]){number}(?![0-9]|\.[0-9])", answer)) or words.get(number, "~") in answer.lower()
    return ok, f"expected the number {number}"


ULTRA = ["nemotron-3-ultra-550b-a55b", "nemotron-3-ultra-550b-a55b-vr-nvl72"]
CHECKS = {
    1: ("precisions of Llama 3.1 8B Instruct", lambda a: check_precisions(a, ["llama-3.1-8b-instruct"])),
    2: ("GPUs Llama 3.3 70B Instruct is verified on", lambda a: check_gpus(a, "llama-3.3-70b-instruct")),
    3: ("precisions of Nemotron 3 Ultra 550B", lambda a: check_precisions(a, ULTRA)),
    4: ("models verified on A10G", lambda a: check_model_set(a, models_where(lambda r: "A10G" in r["verified_gpus"]))),
    5: ("smallest GPU count for Nemotron 3 Ultra 550B", lambda a: check_number(a, int(row(ULTRA[0])["min_gpu_count"]))),
    11: ("GPUs Llama 3.3 70B Instruct is verified on", lambda a: check_gpus(a, "llama-3.3-70b-instruct")),
    12: ("precisions of Llama 3.1 8B Instruct", lambda a: check_precisions(a, ["llama-3.1-8b-instruct"])),
    13: ("models supporting FP8", lambda a: check_model_set(a, models_where(lambda r: "FP8" in r["precisions"].split("; ")))),
    14: ("models needing at least 8 GPUs", lambda a: check_model_set(a, models_where(lambda r: r["min_gpu_count"] and int(r["min_gpu_count"]) >= 8))),
    15: ("models verified on L40S", lambda a: check_model_set(a, models_where(lambda r: "L40S" in r["verified_gpus"]))),
}


def main():
    passed = 0
    for qid, (label, check) in CHECKS.items():
        answer = (ANSWERS.get(qid) or {}).get("answer") or ""
        ok, detail = check(answer) if answer else (False, "no answer saved")
        passed += ok
        print(f"[{qid:>2}] {'PASS' if ok else 'FAIL'}  {label}: {detail}")
    print(f"\nCorrect: {passed}/{len(CHECKS)} catalog-checkable answers "
          f"(docs answers are checked by eval_correctness_docs.py)")


if __name__ == "__main__":
    main()
