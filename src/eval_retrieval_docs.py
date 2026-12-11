"""Measure retrieval: does the search find the right docs page?

For each query in retrieval_questions.json, runs the search and checks whether a chunk from
the expected page is in the top 5 results (hit@5), and where the first correct chunk ranks.
It compares the original merge ("score") with reciprocal rank fusion ("rrf").
No LLM is called, so it is fast, free and gives the same result every time.

Run from src/:
    python eval_retrieval_docs.py
"""
import json
import os

import psycopg2
from dotenv import load_dotenv

from retrieve import hybrid_search

load_dotenv()
TOP_K = 5


def first_hit_rank(results, expected):
    for rank, r in enumerate(results, start=1):
        if any(f"/{page}.html" in r["url"] for page in expected):
            return rank
    return None


def main():
    questions = json.load(open("retrieval_questions.json", encoding="utf-8"))
    conn = psycopg2.connect(os.getenv("DATABASE_URL"))
    methods = ["score", "rrf"]
    ranks = {m: [] for m in methods}

    print(f"{'score':>6} {'rrf':>5}   query")
    for q in questions:
        row = []
        for m in methods:
            rank = first_hit_rank(hybrid_search(q["query"], conn, top_k=TOP_K, method=m), q["expected"])
            ranks[m].append(rank)
            row.append(str(rank) if rank else "miss")
        print(f"{row[0]:>6} {row[1]:>5}   {q['query']}")
    conn.close()

    print(f"\n(number = position of the first chunk from the expected page; miss = not in the top {TOP_K})")
    for m in methods:
        hits = [r for r in ranks[m] if r]
        mrr = sum(1 / r for r in hits) / len(ranks[m])
        print(f"{m:>6}: hit@{TOP_K} = {len(hits)}/{len(ranks[m])} ({len(hits) / len(ranks[m]):.0%}) | "
              f"top result correct = {sum(1 for r in hits if r == 1)}/{len(ranks[m])} | MRR = {mrr:.2f}")


if __name__ == "__main__":
    main()
