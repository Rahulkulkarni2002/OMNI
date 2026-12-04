import asyncio
import aiohttp
import ssl
import certifi
import json
import os
import re
from urllib.parse import urljoin

# The docs publish an official index of every page (llms.txt) and a clean Markdown
# copy of each page (page address + ".md"). We read the page list from the index and
# download the Markdown, which keeps tables and code blocks intact.
LATEST_ROOT = "https://docs.nvidia.com/nim/large-language-models/latest/"
INDEX_URL = LATEST_ROOT + "llms.txt"

ssl_context = ssl.create_default_context(cafile=certifi.where())


async def fetch(session, url):
    async with session.get(url, ssl=ssl_context) as response:
        response.raise_for_status()
        return await response.text()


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


async def get_all_doc_links(session, index_url):
    """Return [{"title", "key", "md_url"}] for every page in the official index.
    If the top index only lists per-version indexes, follow the newest version."""
    text = await fetch(session, index_url)
    root, pages = _pages(text, index_url)
    if not pages:
        version_index = _pick_version_index(text, index_url)
        if version_index:
            print(f"Following version index: {version_index}")
            text = await fetch(session, version_index)
            root, pages = _pages(text, version_index)
    return [{"title": t, "key": k, "md_url": root + k + ".md"} for t, k in pages]


async def pick_page_suffix(session, key):
    """Find which public address works for citations: '<page>.html' or '<page>'."""
    for suffix in (".html", ""):
        try:
            await fetch(session, LATEST_ROOT + key + suffix)
            return suffix
        except Exception:
            continue
    return None


def clean_markdown(md):
    """Drop the site boilerplate at the top of every Markdown page (a list of docs
    versions and notes) by starting the page at its first '# ' title line."""
    lines = md.split("\n")
    for i, line in enumerate(lines):
        if line.startswith("# "):
            return "\n".join(lines[i:]).strip()
    return md.strip()  # no title found: keep the page as it is


async def fetch_and_extract(session, doc, suffix):
    try:
        md = await fetch(session, doc["md_url"])
        # Cite the stable /latest/ page address when it works, else the versioned one
        url = LATEST_ROOT + doc["key"] + suffix if suffix is not None else doc["md_url"][:-3]
        return {"title": doc["title"], "url": url, "content": clean_markdown(md)}
    except Exception as e:
        print(f"Failed: {doc['md_url']} -> {e}")
        return None


async def main():
    async with aiohttp.ClientSession() as session:
        # Step 1: get the full page list from the official index
        doc_links = await get_all_doc_links(session, INDEX_URL)
        print(f"Found {len(doc_links)} pages\n")
        if len(doc_links) < 40:
            # Safety check: never overwrite the saved docs with an empty or partial list
            print("ERROR: the page index returned too few pages. nim_docs.json was NOT changed.")
            return

        suffix = await pick_page_suffix(session, doc_links[0]["key"])
        print(f"Citation address style: {'<page>' + suffix if suffix is not None else 'versioned address'}")

        # Step 2: download the Markdown of ALL pages concurrently
        tasks = [fetch_and_extract(session, doc, suffix) for doc in doc_links]
        results = await asyncio.gather(*tasks)

        # Step 3: drop any that failed (None values) or came back empty
        dataset = [r for r in results if r is not None and r["content"]]

        # Step 4: save to JSON
        os.makedirs("../data/raw_docs", exist_ok=True)
        with open("../data/raw_docs/nim_docs.json", "w", encoding="utf-8") as f:
            json.dump(dataset, f, indent=2, ensure_ascii=False)

        print(f"Saved {len(dataset)} of {len(doc_links)} pages to nim_docs.json")
        if len(dataset) < len(doc_links):
            print("WARNING: some pages failed (see 'Failed:' lines above); re-run before embedding.")


if __name__ == "__main__":
    asyncio.run(main())
