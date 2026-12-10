import os
import time
import psycopg2
from dotenv import load_dotenv
from google import genai
from google.genai import types
from retrieve import hybrid_search
from tools import query_model_catalog as _query_model_catalog

load_dotenv()
client = genai.Client(
    api_key=os.getenv("GEMINI_API_KEY"),
    http_options=types.HttpOptions(timeout=45000),
)
DATABASE_URL = os.getenv("DATABASE_URL")

SYSTEM_INSTRUCTION = (
    "You are Omni, an assistant for NVIDIA NIM for LLMs and VLMs. "
    # --- which tool to call ---
    "IMPORTANT: If the question mentions a specific model name, GPU, GPU count, "
    "LoRA or precision, you MUST call query_model_catalog first, even if you "
    "also plan to call search_documentation. Do not skip this tool for model-specific questions. "
    "Use search_documentation for conceptual or how-to questions, including 'what does X mean' questions. "
    "When in doubt, call BOTH tools rather than guessing which one is needed. "
    "For questions about which models have a property (a GPU, a precision, a GPU count), "
    "pass that property to query_model_catalog as a filter instead of filtering the rows yourself. "
    # --- grounding: answer only from tool results ---
    "GROUNDING RULES: Every factual statement in your answer must come from the tool results. "
    "Do not add background knowledge, explanations, benefits, recommendations or summaries of your own, "
    "even if you believe they are true. "
    "If the tool results do not cover a term or a part of the question, say plainly that the "
    "documentation or catalog does not cover it. Do not answer a similar question instead. "
    "If the question asks for a fact the catalog does not record, say so, then give the related facts it does have. "
    "Keep answers focused on what was asked."
)


def generate_with_retry(contents, config, attempts=3, wait_seconds=4):
    """Call Gemini, retrying when the free tier times out or is overloaded (503).
    One slow call should not fail the whole question."""
    for attempt in range(attempts):
        try:
            return client.models.generate_content(
                model="gemini-3.1-flash-lite",
                contents=contents,
                config=config,
            )
        except Exception as e:
            if attempt == attempts - 1:
                raise
            print(f"Gemini call failed ({type(e).__name__}); retrying in {wait_seconds}s...")
            time.sleep(wait_seconds)


# Shown under "Sources" when an answer used the model catalog (the catalog is built from this page)
CATALOG_SOURCE = {
    "title": "Support Matrix (model catalog)",
    "url": "https://docs.nvidia.com/nim/large-language-models/latest/reference/support-matrix.html",
}


def run_agent(question: str, max_turns: int = 5) -> dict:
    """Runs the full ReAct loop for one question. Returns answer, sources, reasoning,
    and the raw retrieved context text (needed for evaluation)."""
    sources = []
    reasoning = []
    retrieved_contexts = []  # raw text chunks, for evaluation

    def search_documentation(query: str) -> str:
        """Search NVIDIA NIM documentation for explanations, concepts, or how-to steps.

        Args:
            query: The question or topic to search for in the documentation.
        """
        conn = psycopg2.connect(DATABASE_URL)
        chunks = hybrid_search(query, conn, top_k=5)
        conn.close()
        seen_urls = {s["url"] for s in sources}
        for c in chunks:
            if c["url"] not in seen_urls:
                sources.append({"title": c["title"], "url": c["url"]})
                seen_urls.add(c["url"])
            retrieved_contexts.append(c["text"])
        if not chunks:
            return "No relevant documentation found."
        return "\n\n---\n\n".join(f"[{c['title']}]\n{c['text']}" for c in chunks)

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
        result = _query_model_catalog(
            model_name=model_name, required_gpu=required_gpu, precision=precision,
            needs_at_least_gpus=needs_at_least_gpus, offers_gpu_count=offers_gpu_count,
        )
        retrieved_contexts.append(result)
        # Catalog rows come from NVIDIA's Support Matrix, so list that page as the source
        if not result.startswith("No models") and all(s["url"] != CATALOG_SOURCE["url"] for s in sources):
            sources.append(dict(CATALOG_SOURCE))
        return result

    tool_functions = {
        "search_documentation": search_documentation,
        "query_model_catalog": query_model_catalog,
    }

    config = types.GenerateContentConfig(
        tools=[search_documentation, query_model_catalog],
        automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),
        system_instruction=SYSTEM_INSTRUCTION,
    )

    contents = [types.Content(role="user", parts=[types.Part.from_text(text=question)])]
    final_answer = "I couldn't determine an answer within the allowed reasoning steps."

    for turn in range(max_turns):
        response = generate_with_retry(contents, config)

        if not response.function_calls:
            final_answer = response.text
            break

        contents.append(response.candidates[0].content)

        function_response_parts = []
        for fc in response.function_calls:
            args = dict(fc.args) if fc.args else {}
            reasoning.append({"tool": fc.name, "detail": f"Called {fc.name} with {args}"})

            fn = tool_functions.get(fc.name)
            try:
                result = fn(**args) if fn else f"Unknown tool: {fc.name}"
            except Exception as e:
                result = f"Error running {fc.name}: {e}"

            function_response_parts.append(
                types.Part.from_function_response(name=fc.name, response={"result": result})
            )

        contents.append(types.Content(role="tool", parts=function_response_parts))

    return {
        "answer": final_answer,
        "sources": sources,
        "reasoning": reasoning,
        "retrieved_contexts": retrieved_contexts,
    }
