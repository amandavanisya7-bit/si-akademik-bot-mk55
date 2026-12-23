"""Streamlit UI for SI-AkademikBot (MK55 Capstone Project - Kelompok 6)."""

import os
from pathlib import Path
import streamlit as st
from rag_pipeline import HybridRAGPipeline

st.set_page_config(
    page_title="SI-AkademikBot | RAG Layanan Akademik UINAM",
    page_icon="🎓",
    layout="wide",
)

# Header
st.title("SI-AkademikBot")
st.caption(
    "Chatbot Layanan Akademik Berbasis Hybrid RAG & Guardrail Anti-Halusinasi — "
    "Prodi Sistem Informasi FST UIN Alauddin Makassar (Kelompok 6 • MK55)"
)

with st.sidebar:
    st.header("Konfigurasi Model RAG")
    top_k = st.slider("Top-K Retrieval", min_value=1, max_value=5, value=3)
    threshold = st.slider(
        "Confidence Threshold (Guardrail)",
        min_value=0.05,
        max_value=0.60,
        value=0.22,
        step=0.01,
    )
    temperature = st.slider("Temperature LLM", min_value=0.0, max_value=0.5, value=0.2, step=0.05)
    mode_label = "Gemini API (Live)" if os.getenv("GEMINI_API_KEY") else "Extractive RAG (Offline)"
    st.info(f"**Mode Aktif:** {mode_label}")
    st.divider()
    st.markdown("**Tim Pengembang (Kelompok 6):**")
    st.markdown("- Amanda Vanisya M.Z (60900124074)\n- A. Hasriayu (60900124070)")

data_dir = Path(__file__).parent / "data"
pipeline = HybridRAGPipeline(
    data_dir=data_dir,
    top_k=top_k,
    confidence_threshold=threshold,
    temperature=temperature,
)

if "messages" not in st.session_state:
    st.session_state.messages = []

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg.get("citations"):
            with st.expander("Lihat Sumber & Skor Retrieval"):
                for c in msg["citations"]:
                    st.write(
                        f"- **`{c['chunk_id']}`** ({c['section']}) — "
                        f"TF-IDF: `{c['tfidf_score']}` | BM25: `{c['bm25_score']}` | "
                        f"Confidence: `{c['combined_score']}`"
                    )

prompt = st.chat_input("Tanyakan regulasi SKS, KRS, KP, Skripsi, UKT, Beasiswa, atau Surat...")
if prompt:
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    resp = pipeline.answer(prompt)
    meta = f"\n\n*Latensi: {resp.latency_ms:.2f} ms | Mode: `{resp.mode}` | Confidence: `{resp.confidence}`*"
    full_reply = resp.answer + meta

    with st.chat_message("assistant"):
        st.markdown(full_reply)
        if resp.citations:
            with st.expander("Lihat Sumber & Skor Retrieval"):
                for c in resp.citations:
                    st.write(
                        f"- **`{c['chunk_id']}`** ({c['section']}) — "
                        f"TF-IDF: `{c['tfidf_score']}` | BM25: `{c['bm25_score']}` | "
                        f"Confidence: `{c['combined_score']}`"
                    )

    st.session_state.messages.append(
        {"role": "assistant", "content": full_reply, "citations": resp.citations}
    )
