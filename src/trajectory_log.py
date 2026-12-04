"""Save every question the API answers as one line of JSON (a "trajectory"):
the question, each tool call with its arguments, what the tools returned, and the answer.

These records are the raw material for later work: debugging, building more test
questions, or a fine-tuning dataset. The file is git-ignored because it holds user questions.
"""
import json
import os
import time
from datetime import datetime, timezone

LOG_PATH = os.path.join(os.path.dirname(__file__), "..", "data", "logs", "trajectories.jsonl")


def log_trajectory(question: str, result: dict, seconds: float) -> None:
    record = {
        "time": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "question": question,
        "tool_calls": result.get("reasoning", []),
        "tool_results": result.get("retrieved_contexts", []),
        "sources": result.get("sources", []),
        "answer": result.get("answer"),
        "seconds": round(seconds, 1),
    }
    try:
        os.makedirs(os.path.dirname(LOG_PATH), exist_ok=True)
        with open(LOG_PATH, "a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
    except OSError as e:
        print(f"Could not write trajectory log: {e}")  # logging must never break an answer
