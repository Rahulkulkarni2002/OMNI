"""Build the model catalog from NVIDIA's official Support Matrix page.

Reads the Support Matrix that ingest.py saved (data/raw_docs/nim_docs.json), parses the
per-model sections under "LLMs" and "VLMs", and writes one row per model to
data/model_catalog/model_catalog.csv. Every value comes from that page; nothing is typed by hand.

Run from src/ (after ingest.py):
    python build_catalog.py
"""
import csv
import json
import re

DOCS_PATH = "../data/raw_docs/nim_docs.json"
OUT_PATH = "../data/model_catalog/model_catalog.csv"
FIELDS = ["model_name", "model_id", "model_type", "precisions", "lora_support",
          "gpu_counts", "min_gpu_count", "verified_gpus", "source_url"]


def table_rows(lines):
    """Yield (header_cells, row_cells) for every Markdown table row in a block of lines."""
    header = None
    for line in lines:
        if not line.startswith("|"):
            header = None
            continue
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if header is None:
            header = cells
        elif set("".join(cells)) <= set(":- "):
            continue  # the |:---|:---| separator row
        else:
            yield header, cells


def parse_model(name, model_type, lines, source_url):
    text = "\n".join(lines)
    model_id = re.search(r"\[`([^`\s]+/[^`\s]+)`\]\(https://catalog\.ngc", text)
    precisions, gpu_counts, lora = set(), set(), False

    for header, cells in table_rows(lines):
        if "Precision" not in header or len(cells) != len(header):
            continue
        row = dict(zip(header, cells))
        precision = row["Precision"]
        if "LoRA" in precision:
            lora = True
            precision = precision.replace("+ LoRA", "").strip()
        tp_columns = [h for h in header if re.fullmatch(r"TP\d+", h)]
        if tp_columns:
            # generic profile table: one column per tensor-parallel size, "--" = not offered
            offered = [int(h[2:]) for h in tp_columns if row[h] not in ("--", "")]
            if offered:
                precisions.add(precision)
                gpu_counts.update(offered)
        elif "TP" in row and row["TP"].isdigit():
            # profile list: one row per profile
            precisions.add(precision)
            gpu_counts.add(int(row["TP"]))
            if row.get("LoRA", "").lower() == "yes":
                lora = True

    # Verified GPUs: usually a bullet list, sometimes tables, under "#### Verified GPUs"
    verified = []
    for i, line in enumerate(lines):
        if line.startswith("#### Verified GPUs"):
            block = []
            for nxt in lines[i + 1:]:
                if nxt.startswith("#"):
                    break
                block.append(nxt)
            names = re.findall(r"`(NVIDIA-[^`]+)`", "\n".join(block))
            for header, cells in table_rows(block):
                if "GPU" in header and len(cells) == len(header):
                    names.append(cells[header.index("GPU")].strip("`"))
            for n in names:
                if n not in verified:
                    verified.append(n)
            break

    return {
        "model_name": name,
        "model_id": model_id.group(1) if model_id else "",
        "model_type": model_type,
        "precisions": "; ".join(sorted(precisions)),
        "lora_support": "yes" if lora else "no",
        "gpu_counts": "; ".join(str(n) for n in sorted(gpu_counts)),
        "min_gpu_count": min(gpu_counts) if gpu_counts else "",
        "verified_gpus": "; ".join(verified),
        "source_url": source_url,
    }


def main():
    docs = json.load(open(DOCS_PATH, encoding="utf-8"))
    page = next(d for d in docs if "support-matrix" in d["url"])
    lines = page["content"].split("\n")

    models, model_type, current, block = [], None, None, []
    for line in lines:
        if line.startswith("## "):
            if current:
                models.append(parse_model(current, model_type, block, page["url"]))
            current, block = None, []
            title = line[3:].strip()
            model_type = {"LLMs": "LLM", "VLMs": "VLM"}.get(title)  # other sections are skipped
        elif line.startswith("### ") and model_type:
            if current:
                models.append(parse_model(current, model_type, block, page["url"]))
            current, block = line[4:].strip(), []
        elif current:
            block.append(line)
    if current:
        models.append(parse_model(current, model_type, block, page["url"]))

    with open(OUT_PATH, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(models)

    print(f"Wrote {len(models)} models to {OUT_PATH}")
    incomplete = [m["model_name"] for m in models if not m["precisions"] or not m["verified_gpus"]]
    if incomplete:
        print("Check these by hand (no precisions or no verified GPUs parsed):", incomplete)


if __name__ == "__main__":
    main()
