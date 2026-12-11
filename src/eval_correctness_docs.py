"""Check the DOCS part of the answers for correctness, with an answer key.

eval_correctness_catalog.py can compute the right answer from the catalog. Docs answers are text, so
there is nothing to compute. Instead docs_answer_key.json lists, for each question, a few key
facts from the docs page that a correct answer must contain ("must_say"), and claims the page
contradicts ("must_not_say"). This script checks the saved answers (eval_raw_results.json)
against that key. No LLM is involved.

What it does NOT do: it does not prove every sentence of an answer is right. It checks that
the key facts are there and that a known wrong claim is not.

The key is also checked against the saved docs pages (data/raw_docs/nim_docs.json), so a key
fact that is not on the page is reported. That step is skipped if the docs are not downloaded.

Questions 13 and 15 ask open questions ("what does that mean", "simplest way") with no single
checkable answer, so their docs part is not in the key.

Run from src/ (after evaluate.py):
    python eval_correctness_docs.py
"""
import json
import os

KEY = json.load(open("docs_answer_key.json", encoding="utf-8"))
ANSWERS = {r["id"]: r for r in json.load(open("eval_raw_results.json", encoding="utf-8"))}
DOCS_FILE = "../data/raw_docs/nim_docs.json"


def load_pages():
    if not os.path.exists(DOCS_FILE):
        return None
    return {p["url"]: p["content"].lower() for p in json.load(open(DOCS_FILE, encoding="utf-8"))}


def page_text(pages, page):
    return next((text for url, text in pages.items() if url.endswith(f"/{page}.html")), "")


def check_key_against_docs(pages):
    """Every key fact must be findable on its docs page, otherwise the key itself is wrong."""
    problems = []
    for q in KEY:
        text = page_text(pages, q["page"])
        for f in q["must_say"]:
            if not any(p in text for p in f["any_of"]):
                problems.append(f"question {q['id']}: '{f['fact']}' not found on page {q['page']}")
        for w in q.get("must_not_say", []):
            if w["page_says"] not in text:
                problems.append(f"question {q['id']}: '{w['page_says']}' not found on page {q['page']}")
    return problems


def main():
    pages = load_pages()
    if pages is None:
        print("Docs not downloaded, so the key was not checked against the pages (run ingest.py for that).\n")
    else:
        problems = check_key_against_docs(pages)
        facts = sum(len(q["must_say"]) + len(q.get("must_not_say", [])) for q in KEY)
        print(f"Answer key: {facts - len(problems)}/{facts} entries found on their docs page")
        for p in problems:
            print("  KEY PROBLEM:", p)
        print()

    passed = 0
    for q in KEY:
        answer = ((ANSWERS.get(q["id"]) or {}).get("answer") or "").lower()
        missing = [f["fact"] for f in q["must_say"] if not any(p in answer for p in f["any_of"])]
        wrong = [w["claim"] for w in q.get("must_not_say", []) if w["pattern"] in answer]
        ok = bool(answer) and not missing and not wrong
        passed += ok
        detail = f"{len(q['must_say']) - len(missing)}/{len(q['must_say'])} key facts"
        if missing:
            detail += f", missing {missing}"
        if wrong:
            detail += f", says something the docs contradict: {wrong}"
        print(f"[{q['id']:>2}] {'PASS' if ok else 'FAIL'}  {q['page']}: {detail}")
    print(f"\nCorrect: {passed}/{len(KEY)} docs answers contain the key facts and no contradicted claim")


if __name__ == "__main__":
    main()
