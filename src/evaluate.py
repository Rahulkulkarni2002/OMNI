import json
import os
import sys
import time
import csv
from dotenv import load_dotenv
from google import genai
from google.genai import types

load_dotenv()

judge_client = genai.Client(
    api_key=os.getenv("GEMINI_API_KEY"),
    http_options=types.HttpOptions(timeout=45000),
)

def with_retry(fn, *args, attempts=3, delay=8, **kwargs):
    last_error = None
    for i in range(attempts):
        try:
            return fn(*args, **kwargs), None
        except Exception as e:
            last_error = e
            if i < attempts - 1:
                print(f"      (attempt {i+1} failed: {e} -- retrying in {delay}s)")
                time.sleep(delay)
    return None, last_error


JUDGE_MODEL = "gemini-3.1-flash-lite"
RESCORE = "--rescore" in sys.argv  # score the saved answers again, without re-running the agent
# --only N (with --rescore): judge question N only and keep every other saved score as it is
ONLY = int(sys.argv[sys.argv.index("--only") + 1]) if "--only" in sys.argv else None
if ONLY is not None and not RESCORE:
    sys.exit("--only must be used together with --rescore")

if RESCORE:
    print("Re-scoring the answers saved in eval_raw_results.json (agent is not run)...")
    with open("eval_raw_results.json", "r") as f:
        samples_data = json.load(f)
else:
    from agent import run_agent  # imported here so --rescore does not load the embedding model

    print("Loading test questions...")
    with open("eval_questions.json", "r") as f:
        questions = json.load(f)

    print(f"Running {len(questions)} questions through the live agent (with retries)...\n")
    samples_data = []
    for q in questions:
        print(f"  [{q['id']}] {q['question'][:60]}...")
        result, error = with_retry(run_agent, q["question"])
        if result is not None:
            samples_data.append({
                "id": q["id"], "category": q["category"], "question": q["question"],
                "answer": result["answer"], "agent_ok": True,
                "retrieved_contexts": result["retrieved_contexts"] or ["No context retrieved."],
                "reasoning": result["reasoning"],  # which tools were called, with which arguments
            })
            print(f"      -> OK ({len(result['retrieved_contexts'])} context pieces)")
        else:
            samples_data.append({
                "id": q["id"], "category": q["category"], "question": q["question"],
                "answer": None, "agent_ok": False, "retrieved_contexts": [],
            })
            print(f"      -> FAILED after retries: {error}")
        time.sleep(3)

    with open("eval_raw_results.json", "w") as f:
        json.dump(samples_data, f, indent=2)

print("\nScoring faithfulness claim by claim, with Gemini as judge (successful answers only)...\n")

def score_faithfulness(question, answer, contexts):
    """Claim-by-claim faithfulness (the method RAGAS uses): the judge lists every factual
    claim in the answer and marks each one supported or not by the retrieved context.
    Score = supported claims / all claims. Returns (score, list of unsupported claims)."""
    context_text = "\n\n---\n\n".join(contexts)
    prompt = f"""You are checking whether an AI answer is supported by its retrieved context.

CONTEXT:
{context_text}

QUESTION: {question}
ANSWER: {answer}

Steps:
1. List every factual claim the ANSWER makes, one short sentence each. Ignore greetings, headings and formatting.
2. For each claim, decide whether the CONTEXT supports it. A claim is supported only if the CONTEXT states it or it follows directly from the CONTEXT. Rewording is fine. Knowledge from outside the CONTEXT does not count, even if it is true.

Return JSON only, in this shape:
{{"claims": [{{"claim": "...", "supported": true}}]}}"""
    response = judge_client.models.generate_content(
        model=JUDGE_MODEL,
        contents=prompt,
        # temperature 0 = the same input gives the same verdict; JSON so it can be parsed
        config=types.GenerateContentConfig(temperature=0, response_mime_type="application/json"),
    )
    claims = json.loads(response.text)["claims"]
    if not claims:
        return 1.0, []  # nothing was claimed, so nothing is unsupported
    unsupported = [c["claim"] for c in claims if not c["supported"]]
    return round(1 - len(unsupported) / len(claims), 2), unsupported

previous = {}
if ONLY is not None:
    with open("eval_results.csv", newline="", encoding="utf-8") as f:
        previous = {int(row["id"]): row for row in csv.DictReader(f)}

results = []
for s in samples_data:
    if ONLY is not None and s["id"] != ONLY:
        # keep the score this question already has
        prev = previous.get(s["id"], {})
        results.append({
            **s,
            "faithfulness": float(prev["faithfulness"]) if prev.get("faithfulness") else None,
            "unsupported_claims": [c for c in (prev.get("unsupported_claims") or "").split(" | ") if c],
        })
        continue
    if not s["agent_ok"]:
        print(f"  Skipping [{s['id']}] -- agent failed, nothing to score.")
        results.append({**s, "faithfulness": None, "unsupported_claims": []})
        continue
    print(f"  Scoring [{s['id']}]...")
    scored, error = with_retry(score_faithfulness, s["question"], s["answer"], s["retrieved_contexts"])
    score, unsupported = scored if scored is not None else (None, [])
    print(f"      -> {score if score is not None else f'FAILED: {error}'}")
    for claim in unsupported:
        print(f"         not supported: {claim}")
    results.append({**s, "faithfulness": score, "unsupported_claims": unsupported})
    time.sleep(3)

print("\n=== RESULTS ===")
for r in results:
    print(f"[{r['id']}] {r['category']:9s} agent_ok={r['agent_ok']!s:5s} faithfulness={r['faithfulness']}  {r['question'][:45]}")

agent_ok_count = sum(1 for r in results if r["agent_ok"])
print(f"\nAgent completion rate: {agent_ok_count}/{len(results)} ({agent_ok_count/len(results)*100:.0f}%)")

valid = [r["faithfulness"] for r in results if r["faithfulness"] is not None]
if valid:
    print(f"Faithfulness (successfully scored): {sum(valid)/len(valid):.2f} ({len(valid)} questions)")

with open("eval_results.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=["id", "category", "question", "answer", "agent_ok", "faithfulness", "unsupported_claims"])
    writer.writeheader()
    for r in results:
        writer.writerow({
            "id": r["id"], "category": r["category"], "question": r["question"], "answer": r["answer"],
            "agent_ok": r["agent_ok"], "faithfulness": r["faithfulness"],
            "unsupported_claims": " | ".join(r["unsupported_claims"]),
        })
print("Saved to eval_results.csv")
