import os
import re
import psycopg2
from dotenv import load_dotenv

load_dotenv()
DATABASE_URL = os.getenv("DATABASE_URL")


def _norm(text: str) -> str:
    """Lowercase and keep only letters and digits, so 'Llama 3.1 8B' matches 'llama-3.1-8b-instruct'."""
    return re.sub(r"[^a-z0-9]", "", text.lower())


# The same normalisation done inside Postgres
_SQL_NORM = "regexp_replace(lower({col}), '[^a-z0-9]', '', 'g')"


def query_model_catalog(model_name: str = None, required_gpu: str = None, precision: str = None,
                        needs_at_least_gpus: int = None, offers_gpu_count: int = None) -> str:
    """Query structured facts about NIM-supported models from NVIDIA's Support Matrix:
    supported precisions, GPU counts (tensor-parallel sizes), LoRA support and verified GPUs.
    Use this for specific model/GPU facts, not general explanations. Combine filters as needed;
    the database does the filtering, so the result contains only the matching models.

    Args:
        model_name: Optional partial model name to filter by (e.g. "Llama 3.3 70B").
        required_gpu: Optional GPU name (e.g. "H100"); returns models verified on that GPU.
        precision: Optional precision (e.g. "FP8", "BF16", "NVFP4"); returns models that support it.
        needs_at_least_gpus: Optional number N; returns models whose SMALLEST listed GPU count is N or more
            (models that cannot run on fewer than N GPUs).
        offers_gpu_count: Optional number N; returns models that offer a configuration using exactly N GPUs.
    """
    # The LLM sometimes fills unused filters with empty strings or 0; treat those as "no filter"
    model_name = (model_name or "").strip() or None
    required_gpu = re.sub(r"(?i)\bgpus?\b", "", required_gpu or "").strip() or None
    precision = re.sub(r"(?i)\bprecision\b", "", precision or "").strip() or None
    needs_at_least_gpus = int(needs_at_least_gpus) if needs_at_least_gpus and int(needs_at_least_gpus) >= 1 else None
    offers_gpu_count = int(offers_gpu_count) if offers_gpu_count and int(offers_gpu_count) >= 1 else None
    applied = {k: v for k, v in [("model_name", model_name), ("required_gpu", required_gpu),
                                 ("precision", precision), ("needs_at_least_gpus", needs_at_least_gpus),
                                 ("offers_gpu_count", offers_gpu_count)] if v is not None}

    conn = psycopg2.connect(DATABASE_URL)
    with conn.cursor() as cur:
        query = ("SELECT model_name, model_id, model_type, precisions, lora_support, "
                 "gpu_counts, min_gpu_count, verified_gpus FROM model_catalog WHERE TRUE")
        params = []
        if model_name:
            query += (f" AND ({_SQL_NORM.format(col='model_name')} LIKE %s"
                      f" OR {_SQL_NORM.format(col='model_id')} LIKE %s)")
            params += [f"%{_norm(model_name)}%"] * 2
        if required_gpu:
            query += f" AND {_SQL_NORM.format(col='verified_gpus')} LIKE %s"
            params.append(f"%{_norm(required_gpu)}%")
        if precision:
            # precisions are stored as "BF16; FP8; NVFP4"; match one whole entry, not a substring
            query += " AND ('; ' || lower(precisions) || ';') LIKE %s"
            params.append(f"%; {precision.strip().lower()};%")
        if needs_at_least_gpus is not None:
            query += " AND min_gpu_count >= %s"
            params.append(needs_at_least_gpus)
        if offers_gpu_count is not None:
            query += " AND ('; ' || gpu_counts || ';') LIKE %s"
            params.append(f"%; {offers_gpu_count};%")
        query += " ORDER BY model_type, model_name"
        cur.execute(query, params)
        rows = cur.fetchall()
    conn.close()
    if not rows:
        return (f"No models in the catalog match these filters: {applied}. "
                "If a filter looks wrong, call the tool again with different filters.")
    lines = [
        f"{r[0]} ({r[1]}, {r[2]}): precisions: {r[3]}; LoRA profiles: {r[4]}; "
        f"GPU counts offered (tensor-parallel sizes): {r[5]}; smallest GPU count listed: {r[6]}; "
        f"verified GPUs: {r[7]}"
        for r in rows
    ]
    return f"{len(rows)} matching models for filters {applied} (complete list):\n" + "\n".join(lines)
