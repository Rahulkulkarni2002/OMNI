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


def query_model_catalog(model_name: str = None, required_gpu: str = None) -> str:
    """Query structured facts about NIM-supported models from NVIDIA's Support Matrix:
    supported precisions, GPU counts (tensor-parallel sizes), LoRA support and verified GPUs.
    Use this for specific model/GPU facts, not general explanations.

    Args:
        model_name: Optional partial model name to filter by (e.g. "Llama 3.3 70B").
        required_gpu: Optional GPU name to filter by (e.g. "H100"); returns models verified on it.
    """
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
        query += " ORDER BY model_type, model_name"
        cur.execute(query, params)
        rows = cur.fetchall()
    conn.close()
    if not rows:
        return "No matching models found in the catalog (built from the NIM Support Matrix)."
    return "\n".join(
        f"{r[0]} ({r[1]}, {r[2]}): precisions: {r[3]}; LoRA profiles: {r[4]}; "
        f"GPU counts offered (tensor-parallel sizes): {r[5]}; smallest GPU count listed: {r[6]}; "
        f"verified GPUs: {r[7]}"
        for r in rows
    )
