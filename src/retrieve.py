import os
import psycopg2
from dotenv import load_dotenv
from sentence_transformers import SentenceTransformer

load_dotenv()
DATABASE_URL = os.getenv("DATABASE_URL")
model = SentenceTransformer("all-MiniLM-L6-v2")


def semantic_search(query, conn, top_k=5):
    """Find chunks whose MEANING is closest to the query, using pgvector."""
    query_embedding = model.encode(query).tolist()
    with conn.cursor() as cur:
        cur.execute("""
            SELECT chunk_id, title, url, text,
                   1 - (embedding <=> %s::vector) AS score
            FROM doc_chunks
            ORDER BY embedding <=> %s::vector
            LIMIT %s;
        """, (query_embedding, query_embedding, top_k))
        rows = cur.fetchall()
    return [
        {"chunk_id": r[0], "title": r[1], "url": r[2], "text": r[3], "score": r[4]}
        for r in rows
    ]


def keyword_search(query, conn, top_k=5, match="any"):
    """Find chunks containing the actual WORDS in the query, using Postgres full-text search.

    match="any": a chunk matches if it has ANY of the query's words; chunks with more of
                 them rank higher. The page title is searched together with the text.
    match="all": the original behaviour: every word must appear in the chunk text.
    """
    if match == "all":
        sql = """
            SELECT chunk_id, title, url, text,
                   ts_rank(to_tsvector('english', text), plainto_tsquery('english', %s)) AS score
            FROM doc_chunks
            WHERE to_tsvector('english', text) @@ plainto_tsquery('english', %s)
            ORDER BY score DESC
            LIMIT %s;
        """
        params = (query, query, top_k)
    else:
        # plainto_tsquery joins the words with AND ("a & b"); swapping & for | makes it OR
        sql = """
            WITH q AS (
                SELECT replace(plainto_tsquery('english', %s)::text, '&', '|')::tsquery AS tsq
            )
            SELECT chunk_id, title, url, text,
                   ts_rank(to_tsvector('english', title || ' ' || text), q.tsq) AS score
            FROM doc_chunks, q
            WHERE to_tsvector('english', title || ' ' || text) @@ q.tsq
            ORDER BY score DESC
            LIMIT %s;
        """
        params = (query, top_k)
    with conn.cursor() as cur:
        cur.execute(sql, params)
        rows = cur.fetchall()
    return [
        {"chunk_id": r[0], "title": r[1], "url": r[2], "text": r[3], "score": r[4]}
        for r in rows
    ]


def hybrid_search(query, conn, top_k=5, method="rrf", candidates=20, rrf_k=60):
    """Combine semantic + keyword results and return the best matches.

    method="rrf" (default): reciprocal rank fusion. Each search returns its top `candidates`;
        a chunk earns 1 / (rrf_k + rank) from every list it appears in, and the totals decide
        the order. Ranks are comparable between the two searches; their raw scores are not.
    method="score": the original merge, kept for comparison: sort both lists together by raw
        score (cosine similarity and ts_rank are on different scales, so semantic dominates).
    """
    if method == "score":
        semantic_results = semantic_search(query, conn, top_k=top_k)
        keyword_results = keyword_search(query, conn, top_k=top_k, match="all")
        combined = {}
        for r in semantic_results + keyword_results:
            if r["chunk_id"] not in combined:
                combined[r["chunk_id"]] = r
        results = sorted(combined.values(), key=lambda r: r["score"], reverse=True)
        return results[:top_k]

    fused = {}
    for results in (semantic_search(query, conn, top_k=candidates),
                    keyword_search(query, conn, top_k=candidates, match="any")):
        for rank, r in enumerate(results, start=1):
            entry = fused.setdefault(r["chunk_id"], {**r, "score": 0.0})
            entry["score"] += 1.0 / (rrf_k + rank)
    return sorted(fused.values(), key=lambda r: r["score"], reverse=True)[:top_k]
