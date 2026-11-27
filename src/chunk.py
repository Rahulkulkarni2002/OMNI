import json


def chunk_text(text, max_words=400, overlap_lines=3):
    """Split text into chunks of about max_words, breaking only at line boundaries so
    code blocks and lists stay readable. The last few lines of each chunk are repeated
    at the start of the next one (overlap) so context is not cut off."""
    lines = [l for l in text.split("\n") if l.strip()]
    chunks, current, count = [], [], 0
    for line in lines:
        w = len(line.split())
        if current and count + w > max_words:
            chunks.append("\n".join(current))
            current = current[-overlap_lines:]
            count = sum(len(l.split()) for l in current)
        current.append(line)
        count += w
    if current:
        chunks.append("\n".join(current))
    return chunks


def chunk_all_docs(input_path, output_path):
    with open(input_path, "r", encoding="utf-8") as f:
        docs = json.load(f)

    all_chunks = []
    for doc in docs:
        if not doc.get("content"):
            continue
        text_chunks = chunk_text(doc["content"])
        for i, chunk in enumerate(text_chunks):
            all_chunks.append(
                {
                    "title": doc["title"],
                    "url": doc["url"],
                    "chunk_id": f"{doc['url']}#{i}",  # URL is unique; titles can repeat
                    "text": chunk,
                }
            )

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(all_chunks, f, indent=2, ensure_ascii=False)

    print(f"Created {len(all_chunks)} chunks from {len(docs)} docs")


if __name__ == "__main__":
    chunk_all_docs("../data/raw_docs/nim_docs.json", "../data/raw_docs/nim_chunks.json")
