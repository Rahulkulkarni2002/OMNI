"""Unit tests for the parts of Omni that need no database, no network and no LLM."""
import os
import sys

SRC = os.path.join(os.path.dirname(__file__), "..", "src")
sys.path.insert(0, SRC)
os.chdir(SRC)  # the scripts use paths relative to src/

import build_catalog  # noqa: E402
import chunk  # noqa: E402
import eval_correctness_catalog  # noqa: E402
import ingest  # noqa: E402


def test_chunks_keep_line_breaks_and_respect_size():
    text = "\n".join(f"line {i} " + "word " * 20 for i in range(100))
    chunks = chunk.chunk_text(text, max_words=400, overlap_lines=3)
    assert len(chunks) > 1
    assert all("\n" in c for c in chunks)
    assert all(len(c.split()) <= 400 for c in chunks)


def test_chunks_overlap():
    text = "\n".join(f"line{i} " + "word " * 50 for i in range(30))
    chunks = chunk.chunk_text(text, max_words=400, overlap_lines=3)
    assert chunks[1].split("\n")[0] in chunks[0]


def test_clean_markdown_starts_at_the_title():
    md = "> This page is for version 2.1.7\n> - other versions\n\n# Overview\n\nBody text."
    assert ingest.clean_markdown(md) == "# Overview\n\nBody text."


def test_index_pages_are_parsed():
    index_url = "https://example.com/docs/2.1.7/llms.txt"
    text = ("- [Overview](https://example.com/docs/2.1.7/about/overview.md): intro\n"
            "- [Quickstart](get-started/quickstart.md)\n"
            "- [Elsewhere](https://other.example.com/x.md)")
    root, pages = ingest._pages(text, index_url)
    assert root == "https://example.com/docs/2.1.7/"
    assert pages == [("Overview", "about/overview"), ("Quickstart", "get-started/quickstart")]


def test_latest_version_index_is_picked():
    index_url = "https://example.com/docs/latest/llms.txt"
    text = ("- [2.1.6](https://example.com/docs/2.1.6/llms.txt)\n"
            "- [2.1.7 (Latest)](https://example.com/docs/2.1.7/llms.txt): default")
    assert ingest._pick_version_index(text, index_url) == "https://example.com/docs/2.1.7/llms.txt"


SECTION = """
The following table lists the supported profile configurations for [`acme/model-x`](https://catalog.ngc.nvidia.com/x):

| Precision   | TP1 | TP2                  | TP4                  |
| :---------- | :-- | :------------------- | :------------------- |
| BF16        | --  | --                   | `vllm-bf16-tp4-pp1`  |
| BF16 + LoRA | --  | --                   | `vllm-bf16-tp4-lora` |
| NVFP4       | --  | `vllm-nvfp4-tp2-pp1` | `vllm-nvfp4-tp4-pp1` |

#### Verified GPUs

* `NVIDIA-H100-80GB-HBM3`
* `NVIDIA-H200`
""".split("\n")


def test_catalog_row_is_parsed_from_a_support_matrix_section():
    row = build_catalog.parse_model("model-x", "LLM", SECTION, "https://example.com/support-matrix.html")
    assert row["model_id"] == "acme/model-x"
    assert row["precisions"] == "BF16; NVFP4"
    assert row["lora_support"] == "yes"
    assert row["gpu_counts"] == "2; 4"
    assert row["min_gpu_count"] == 2
    assert row["verified_gpus"] == "NVIDIA-H100-80GB-HBM3; NVIDIA-H200"


def test_longer_model_names_are_matched_first():
    found = eval_correctness_catalog.models_mentioned("Only inkling-small is listed here.")
    assert "inkling-small" in found and "Inkling" not in found


def test_number_check_handles_sentence_endings():
    assert eval_correctness_catalog.check_number("The smallest count is 2.", 2)[0]
    assert not eval_correctness_catalog.check_number("It needs 2.5 units.", 2)[0]
