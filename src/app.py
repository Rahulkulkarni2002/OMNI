import os
import streamlit as st
import requests
import time

st.set_page_config(page_title="Omni — NVIDIA NIM Assistant", page_icon="🤖")
st.title("Omni")
st.caption("Ask about NVIDIA NIM deployment, models, and GPU requirements")

# Backend address; set OMNI_API_URL if the backend runs on another port
API_URL = os.getenv("OMNI_API_URL", "http://localhost:8000/ask")

CATALOG_PATH = os.path.join(os.path.dirname(__file__), "..", "data", "model_catalog", "model_catalog.csv")


@st.cache_data
def gpu_counts():
    """Number of catalog models verified on each GPU, read from the catalog CSV."""
    import pandas as pd
    catalog = pd.read_csv(CATALOG_PATH, keep_default_na=False)
    gpus = catalog["verified_gpus"].str.split("; ").explode()
    gpus = gpus[gpus != ""].str.replace("NVIDIA-", "", regex=False)
    # shorten the long RTX PRO names so they fit in the sidebar
    gpus = gpus.str.replace("-Blackwell-Server-Edition", " (server)", regex=False)
    gpus = gpus.str.replace("-Blackwell-Workstation-Edition", " (workstation)", regex=False)
    counts = gpus.value_counts().sort_values()
    return len(catalog), counts


with st.sidebar:
    st.subheader("Model catalog")
    try:
        import plotly.express as px
        n_models, counts = gpu_counts()
        st.caption(f"{n_models} models, from NVIDIA's NIM Support Matrix. Bars show how many models are verified on each GPU.")
        fig = px.bar(x=counts.values, y=counts.index, orientation="h",
                     labels={"x": "Models", "y": ""})
        fig.update_traces(marker_color="#3b6ea5", hovertemplate="%{y}: %{x} models<extra></extra>")
        fig.update_layout(height=520, margin=dict(l=0, r=10, t=10, b=0), showlegend=False)
        fig.update_yaxes(automargin=True)
        st.plotly_chart(fig, use_container_width=True)
    except Exception as e:  # the chat must still work if the chart cannot be drawn
        st.caption(f"Catalog chart unavailable ({e}).")

if "messages" not in st.session_state:
    st.session_state.messages = []

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg.get("reasoning"):
            with st.expander("Reasoning steps"):
                for step in msg["reasoning"]:
                    st.markdown(f"**{step['tool']}** — {step['detail']}")
        if msg.get("sources"):
            with st.expander("Sources"):
                for s in msg["sources"]:
                    st.markdown(f"- [{s['title']}]({s['url']})")

if question := st.chat_input("Ask a question..."):
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            try:
                response = requests.post(API_URL, json={"question": question}, timeout=300)  # the agent retries slow Gemini calls
                response.raise_for_status()
                data = response.json()
                answer = data["answer"]
                sources = data.get("sources", [])
                reasoning = data.get("reasoning", [])
            except Exception as e:
                answer = f"Couldn't reach Omni's backend — make sure main.py is running. ({e})"
                sources = []
                reasoning = []

        if reasoning:
            with st.expander("Reasoning steps", expanded=True):
                for step in reasoning:
                    st.markdown(f"**{step['tool']}** — {step['detail']}")

        def stream_words():
            for word in answer.split(" "):
                yield word + " "
                time.sleep(0.02)

        st.write_stream(stream_words)

        if sources:
            with st.expander("Sources"):
                for s in sources:
                    st.markdown(f"- [{s['title']}]({s['url']})")

    st.session_state.messages.append({"role": "assistant", "content": answer, "sources": sources, "reasoning": reasoning})
