"""Audit: are we capturing ALL the information on the NIM docs pages?

For every page it compares what ingest.py saved with the docs site's own clean Markdown
version of that page (the page URL + ".md"), then checks the chunks and, optionally, the
database.

Run from src/:
    python audit_ingest.py          # saved pages + chunks vs the live docs
    python audit_ingest.py --db     # also compare with the Postgres doc_chunks table
"""
import json
import os
import re
import sys
import time
from collections import Counter

import requests
from urllib.parse import urljoin

BASE = "https://docs.nvidia.com/nim/large-language-models/latest/"
INDEX_URL = BASE + "llms.txt"
DOCS_PATH = "../data/raw_docs/nim_docs.json"
CHUNKS_PATH = "../data/raw_docs/nim_chunks.json"
HEADERS = {"User-Agent": "Mozilla/5.0 (omni-docs-audit)"}
RECALL_FLAG = 0.90  # pages below this are listed for a manual look


def _links(text, index_url):
    """All Markdown links in an index file as (title, absolute URL)."""
    return [(t, urljoin(index_url, h)) for t, h in re.findall(r"\[([^\]]+)\]\(([^)\s]+)\)", text)]


def _pages(text, index_url):
    """Page links in an index as (title, key). The key is the page path without
    extension, e.g. 'get-started/quickstart'."""
    root = index_url.rsplit("/", 1)[0] + "/"
    out, seen = [], set()
    for title, url in _links(text, index_url):
        if not url.startswith(root) or not url.endswith((".md", ".html")):
            continue
        key = url[len(root):]
        for ext in (".md", ".html"):
            if key.endswith(ext):
                key = key[: -len(ext)]
        if key and key not in seen:
            seen.add(key)
            out.append((title, key))
    return root, out


def _pick_version_index(text, index_url):
    """If the index only lists per-version indexes, return the newest one's URL
    (marked 'Latest', else the first)."""
    versions = [(t, u) for t, u in _links(text, index_url) if u.endswith("/llms.txt") and u != index_url]
    if not versions:
        return None
    for t, u in versions:
        if "latest" in t.lower():
            return u
    return versions[0][1]


def key_of(url):
    """Page key for a saved URL, e.g. '.../latest/get-started/quickstart.html' -> 'get-started/quickstart'."""
    key = url.replace(BASE, "")
    return key[:-5] if key.endswith(".html") else key


def tokens(text):
    """Count the words (3+ characters) in a text, ignoring case and formatting."""
    return Counter(re.findall(r"[a-z0-9_]{3,}", text.lower()))


def clean_markdown(md):
    """Remove Markdown syntax that is not page content, so it does not count as 'missing'."""
    lines = md.split("\n")
    for i, line in enumerate(lines):          # skip the site boilerplate above the page title,
        if line.startswith("# "):             # the same way ingest.py does
            md = "\n".join(lines[i:])
            break
    md = re.sub(r"\]\([^)]*\)", "]", md)        # keep link text, drop the link target
    md = re.sub(r"```[a-zA-Z0-9_-]*", " ", md)  # code fence markers
    return md


def recall(reference, saved):
    """Share of the reference words (repeats counted) that also appear in the saved text.
    1.00 means nothing from the reference is missing."""
    total = sum(reference.values())
    if total == 0:
        return 1.0
    return sum(min(n, saved[t]) for t, n in reference.items()) / total


def main():
    use_db = "--db" in sys.argv

    # 1. Which pages should exist?
    resp = requests.get(INDEX_URL, timeout=30, headers=HEADERS)
    root, pages = _pages(resp.text, INDEX_URL)
    if not pages:
        # The top index lists one index per docs version; follow the newest one
        version_index = _pick_version_index(resp.text, INDEX_URL)
        if version_index:
            print(f"Following version index: {version_index}")
            resp = requests.get(version_index, timeout=30, headers=HEADERS)
            root, pages = _pages(resp.text, version_index)
    if not pages:
        print(f"Could not read the page index. HTTP status: {resp.status_code}, length: {len(resp.text)}")
        print("First 1500 characters of what came back:")
        print(resp.text[:1500])
        sys.exit(1)
    live = {k for _, k in pages}
    docs = {key_of(d["url"]): d for d in json.load(open(DOCS_PATH, encoding="utf-8"))}
    print(f"Pages in the docs index: {len(live)} | pages saved: {len(docs)}")
    for label, keys in (("MISSING (in index, not saved)", live - set(docs)),
                        ("NOT IN INDEX (saved, but the docs no longer list it)", set(docs) - live)):
        print(f"\n{label}: {len(keys)}")
        for k in sorted(keys):
            print("   ", k)

    # 2. For each saved page: is all of its content there?
    print("\nChecking page content against the Markdown version (about 1 minute)...")
    rows = []
    for key in sorted(live & set(docs)):
        content = docs[key].get("content") or ""
        try:
            md = requests.get(root + key + ".md", timeout=30, headers=HEADERS).text
        except Exception as e:
            rows.append((key, None, len(content.split()), f"could not fetch .md ({e})"))
            continue
        rec = recall(tokens(clean_markdown(md)), tokens(content))
        rows.append((key, rec, len(content.split()), ""))
        time.sleep(0.2)  # be polite to the docs server

    checked = [r for r in rows if r[1] is not None]
    flagged = sorted([r for r in checked if r[1] < RECALL_FLAG or r[2] == 0], key=lambda r: r[1])
    print(f"\nPages checked: {len(checked)} | complete (>= {RECALL_FLAG:.0%} of words present): "
          f"{len(checked) - len(flagged)} | need a look: {len(flagged)}")
    for url, rec, words, _ in flagged:
        print(f"   {rec:6.1%} of words present | {words:5d} words saved | {url}")
    for url, _, _, note in [r for r in rows if r[1] is None]:
        print(f"   {note}: {url}")

    # 3. Did chunking lose anything?
    chunks = json.load(open(CHUNKS_PATH, encoding="utf-8"))
    chunk_urls = Counter(c["url"] for c in chunks)
    no_chunks = [d["url"] for d in docs.values() if d.get("content") and d["url"] not in chunk_urls]
    doc_words = tokens(" ".join(d.get("content") or "" for d in docs.values()))
    chunk_words = tokens(" ".join(c["text"] for c in chunks))
    print(f"\nChunks: {len(chunks)} across {len(chunk_urls)} pages | pages with content but no chunks: {len(no_chunks)}")
    print(f"Words from saved pages present in the chunks: {recall(doc_words, chunk_words):.1%}")
    short = sum(1 for c in chunks if len(c["text"].split()) < 40)
    print(f"Very short chunks (< 40 words): {short}")

    # 4. Does the database match the chunks?
    if use_db:
        import psycopg2
        from dotenv import load_dotenv
        load_dotenv("../.env")
        cur = psycopg2.connect(os.getenv("DATABASE_URL")).cursor()
        cur.execute("SELECT count(*), count(DISTINCT url) FROM doc_chunks")
        n_rows, n_urls = cur.fetchone()
        print(f"\nDatabase: {n_rows} rows across {n_urls} pages | chunk file: {len(chunks)} chunks across {len(chunk_urls)} pages")
        cur.execute("SELECT DISTINCT url FROM doc_chunks")
        stale = sorted({r[0] for r in cur.fetchall()} - set(chunk_urls))
        print(f"Pages in the database but NOT in the chunk file (stale): {len(stale)}")
        for u in stale:
            print("   ", u.replace(BASE, ""))


if __name__ == "__main__":
    main()
