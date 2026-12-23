"""SI-AkademikBot Hybrid RAG Pipeline (BM25 + TF-IDF Cosine + RRF + Guardrail).

Designed for Program Studi Sistem Informasi, FST UIN Alauddin Makassar (MK55).
Supports optional live Gemini API (google-genai) when GEMINI_API_KEY is set,
and falls back cleanly to a deterministic, citation-grounded extractive engine
for offline reproducibility and zero-cost testing.
"""

from __future__ import annotations

import math
import os
import re
import time
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np


# Indonesian academic stopwords (concise, focused)
STOPWORDS_ID = {
    "yang", "dan", "di", "ke", "dari", "pada", "untuk", "dengan", "adalah",
    "ini", "itu", "atau", "juga", "sebagai", "dalam", "oleh", "tidak", "akan",
    "bisa", "dapat", "harus", "saya", "anda", "kita", "apa", "apakah", "siapa",
    "dimana", "kapan", "mengapa", "bagaimana", "berapa", "saja", "secara",
    "telah", "sudah", "belum", "lebih", "kurang", "sangat", "ada", "pun",
    "per", "bagi", "agar", "karena", "jika", "bila", "serta", "tentang",
    "mau", "tanya", "tolong", "dong", "ya", "kah", "nya", "lah", "mohon",
}

SYNONYM_MAP = {
    "sks": ["sks", "beban", "studi", "kredit"],
    "krs": ["krs", "rencana", "studi", "batal", "tambah"],
    "khs": ["khs", "hasil", "studi", "nilai"],
    "uas": ["uas", "ujian", "akhir", "semester", "absen", "kehadiran"],
    "kp": ["kp", "kerja", "praktik", "magang"],
    "skripsi": ["skripsi", "tugas", "akhir", "munaqasyah", "sidang", "proposal"],
    "ukt": ["ukt", "biaya", "kuliah", "bayar", "pembayaran", "spp"],
    "cuti": ["cuti", "akademik", "berhenti", "sementara"],
    "beasiswa": ["beasiswa", "kip", "bantuan", "baznas"],
    "surat": ["surat", "keterangan", "aktif", "izin", "penelitian", "legalisir", "transkrip"],
    "plagiarisme": ["plagiarisme", "turnitin", "kemiripan", "similarity", "plagiat"],
    "halusinasi": ["halusinasi", "rag", "sitasi", "guardrail"],
    "ai": ["ai", "kecerdasan", "buatan", "llm", "chatbot", "gemini"],
}


@dataclass
class Chunk:
    chunk_id: str
    source_file: str
    title: str
    section: str
    text: str
    tokens: List[str] = field(default_factory=list)


@dataclass
class RetrievalResult:
    chunk: Chunk
    bm25_score: float
    tfidf_score: float
    rrf_score: float
    combined_score: float


@dataclass
class RAGResponse:
    query: str
    answer: str
    citations: List[Dict[str, object]]
    is_refusal: bool
    refusal_reason: Optional[str]
    confidence: float
    latency_ms: float
    mode: str  # "gemini" | "extractive-rag" | "guardrail"


def tokenize(text: str, expand_synonyms: bool = False) -> List[str]:
    """Lowercase alphanumeric tokenizer with stopword filtering."""
    raw = re.findall(r"[a-z0-9]+", text.lower())
    filtered = [t for t in raw if t not in STOPWORDS_ID and len(t) > 1]
    if expand_synonyms:
        expanded = list(filtered)
        for tok in filtered:
            if tok in SYNONYM_MAP:
                expanded.extend(SYNONYM_MAP[tok])
        return expanded
    return filtered


def chunk_markdown(
    content: str,
    source_file: str,
    chunk_size: int = 500,
    overlap: int = 100,
) -> List[Chunk]:
    """Split Markdown document by heading sections with character overlap."""
    lines = content.strip().splitlines()
    title = source_file
    current_section = "Umum"
    sections: List[Tuple[str, str]] = []
    buffer: List[str] = []

    for line in lines:
        if line.startswith("# "):
            if buffer:
                sections.append((current_section, "\n".join(buffer).strip()))
                buffer = []
            title = line[2:].strip()
            current_section = title
        elif line.startswith("## "):
            if buffer:
                sections.append((current_section, "\n".join(buffer).strip()))
                buffer = []
            current_section = line[3:].strip()
        else:
            if line.strip():
                buffer.append(line.strip())

    if buffer:
        sections.append((current_section, "\n".join(buffer).strip()))

    chunks: List[Chunk] = []
    idx = 0
    for sec_name, sec_text in sections:
        if len(sec_text) <= chunk_size:
            idx += 1
            cid = f"{Path(source_file).stem}#c{idx}"
            full_text = f"{title} — {sec_name} {sec_name}\n{sec_text}"
            chunks.append(
                Chunk(
                    chunk_id=cid,
                    source_file=source_file,
                    title=title,
                    section=sec_name,
                    text=sec_text,
                    tokens=tokenize(full_text),
                )
            )
        else:
            step = max(chunk_size - overlap, 100)
            for start in range(0, len(sec_text), step):
                part = sec_text[start : start + chunk_size].strip()
                if not part:
                    continue
                idx += 1
                cid = f"{Path(source_file).stem}#c{idx}"
                full_text = f"{title} — {sec_name} {sec_name}\n{part}"
                chunks.append(
                    Chunk(
                        chunk_id=cid,
                        source_file=source_file,
                        title=title,
                        section=sec_name,
                        text=part,
                        tokens=tokenize(full_text),
                    )
                )
                if start + chunk_size >= len(sec_text):
                    break
    return chunks


class HybridRAGPipeline:
    """Hybrid Retriever (BM25 + TF-IDF Cosine + RRF) with Anti-Hallucination Guardrail."""

    SYSTEM_PROMPT = (
        "Anda adalah SI-AkademikBot, asisten layanan akademik resmi Program Studi "
        "Sistem Informasi FST UIN Alauddin Makassar. Jawablah HANYA berdasarkan "
        "konteks dokumen yang diberikan. Wajib menyertakan sitasi sumber dalam "
        "format [nama_file#chunk_id]. Jika pertanyaan berada di luar konteks "
        "dokumen atau tidak cukup bukti, tolak secara sopan dan jangan mengarang."
    )

    def __init__(
        self,
        data_dir: str | Path,
        chunk_size: int = 500,
        overlap: int = 100,
        top_k: int = 3,
        confidence_threshold: float = 0.22,
        temperature: float = 0.2,
    ) -> None:
        self.data_dir = Path(data_dir)
        self.chunk_size = chunk_size
        self.overlap = overlap
        self.top_k = top_k
        self.confidence_threshold = confidence_threshold
        self.temperature = temperature

        self.chunks: List[Chunk] = []
        self.vocab: Dict[str, int] = {}
        self.idf: Dict[str, float] = {}
        self.tfidf_matrix: Optional[np.ndarray] = None
        self.avg_dl: float = 1.0
        self.doc_freqs: List[Counter] = []
        self.doc_lens: List[int] = []

        self._build_index()

    def _build_index(self) -> None:
        self.chunks = []
        md_files = sorted(self.data_dir.glob("*.md"))
        for fp in md_files:
            content = fp.read_text(encoding="utf-8")
            self.chunks.extend(
                chunk_markdown(
                    content,
                    source_file=fp.name,
                    chunk_size=self.chunk_size,
                    overlap=self.overlap,
                )
            )

        if not self.chunks:
            return

        n_docs = len(self.chunks)
        self.doc_freqs = [Counter(c.tokens) for c in self.chunks]
        self.doc_lens = [len(c.tokens) for c in self.chunks]
        self.avg_dl = sum(self.doc_lens) / max(n_docs, 1)

        df_counter: Counter = Counter()
        for fc in self.doc_freqs:
            for term in fc.keys():
                df_counter[term] += 1

        self.vocab = {term: idx for idx, term in enumerate(sorted(df_counter.keys()))}
        self.idf = {
            term: math.log((n_docs + 1) / (df + 1)) + 1.0
            for term, df in df_counter.items()
        }

        mat = np.zeros((n_docs, len(self.vocab)), dtype=np.float32)
        for i, fc in enumerate(self.doc_freqs):
            total = max(self.doc_lens[i], 1)
            for term, count in fc.items():
                j = self.vocab[term]
                tf = 1.0 + math.log(count) if count > 0 else 0.0
                mat[i, j] = tf * self.idf[term]
            norm = float(np.linalg.norm(mat[i]))
            if norm > 0:
                mat[i] /= norm
        self.tfidf_matrix = mat

    def _bm25_scores(self, q_tokens: List[str], k1: float = 1.5, b: float = 0.75) -> np.ndarray:
        scores = np.zeros(len(self.chunks), dtype=np.float32)
        n_docs = len(self.chunks)
        for term in q_tokens:
            if term not in self.idf:
                continue
            df = sum(1 for fc in self.doc_freqs if term in fc)
            idf_bm25 = math.log((n_docs - df + 0.5) / (df + 0.5) + 1.0)
            for i, fc in enumerate(self.doc_freqs):
                tf = fc.get(term, 0)
                if tf == 0:
                    continue
                dl = self.doc_lens[i]
                denom = tf + k1 * (1.0 - b + b * (dl / max(self.avg_dl, 1.0)))
                scores[i] += idf_bm25 * (tf * (k1 + 1.0)) / denom
        return scores

    def _tfidf_scores(self, q_tokens: List[str]) -> np.ndarray:
        if self.tfidf_matrix is None or not q_tokens:
            return np.zeros(len(self.chunks), dtype=np.float32)
        q_vec = np.zeros(len(self.vocab), dtype=np.float32)
        q_counts = Counter(q_tokens)
        for term, count in q_counts.items():
            if term in self.vocab:
                tf = 1.0 + math.log(count)
                q_vec[self.vocab[term]] = tf * self.idf[term]
        norm = float(np.linalg.norm(q_vec))
        if norm > 0:
            q_vec /= norm
        return self.tfidf_matrix @ q_vec

    def retrieve(self, query: str, top_k: Optional[int] = None) -> List[RetrievalResult]:
        k = top_k or self.top_k
        q_tokens = tokenize(query, expand_synonyms=True)
        if not q_tokens or not self.chunks:
            return []

        bm25 = self._bm25_scores(q_tokens)
        tfidf = self._tfidf_scores(q_tokens)

        bm25_order = np.argsort(-bm25)
        tfidf_order = np.argsort(-tfidf)

        bm25_rank = {int(idx): r + 1 for r, idx in enumerate(bm25_order)}
        tfidf_rank = {int(idx): r + 1 for r, idx in enumerate(tfidf_order)}

        # Normalize raw scores for interpretable confidence
        bm25_max = float(np.max(bm25)) if np.max(bm25) > 0 else 1.0
        results: List[RetrievalResult] = []
        rrf_k = 60.0
        for i, chunk in enumerate(self.chunks):
            rrf = (1.0 / (rrf_k + bm25_rank[i])) + (1.0 / (rrf_k + tfidf_rank[i]))
            b_norm = float(bm25[i]) / bm25_max
            t_score = float(tfidf[i])
            # Combined confidence blends lexical + semantic cosine signal
            combined = 0.55 * t_score + 0.45 * min(b_norm * 0.6, 1.0) if (t_score > 0 or bm25[i] > 0) else 0.0
            results.append(
                RetrievalResult(
                    chunk=chunk,
                    bm25_score=float(bm25[i]),
                    tfidf_score=t_score,
                    rrf_score=rrf,
                    combined_score=combined,
                )
            )

        results.sort(key=lambda r: (r.rrf_score, r.tfidf_score), reverse=True)
        return results[:k]

    def _try_gemini_generate(self, query: str, contexts: List[RetrievalResult]) -> Optional[str]:
        api_key = os.getenv("GEMINI_API_KEY", "").strip()
        if not api_key:
            return None
        try:
            from google import genai  # type: ignore

            client = genai.Client(api_key=api_key)
            ctx_block = "\n\n".join(
                f"[{r.chunk.chunk_id}] ({r.chunk.title} - {r.chunk.section}):\n{r.chunk.text}"
                for r in contexts
            )
            prompt = (
                f"{self.SYSTEM_PROMPT}\n\n"
                f"=== KONTEKS DOKUMEN ===\n{ctx_block}\n\n"
                f"=== PERTANYAAN PENGGUNA ===\n{query}\n\n"
                f"Jawaban (ringkas, akurat, Bahasa Indonesia, wajib sertakan sitasi):"
            )
            model_name = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")
            resp = client.models.generate_content(
                model=model_name,
                contents=prompt,
                config={"temperature": self.temperature},
            )
            return (resp.text or "").strip() or None
        except Exception:
            return None

    def _extractive_generate(self, query: str, contexts: List[RetrievalResult]) -> str:
        """Deterministic citation-grounded answer synthesizer for offline mode."""
        q_raw_tokens = set(tokenize(query, expand_synonyms=False))
        top = contexts[0]
        sentences = re.split(r"(?<=[.!?])\s+|\n+", top.chunk.text.strip())
        scored: List[Tuple[int, str]] = []
        for s in sentences:
            s_clean = s.strip().lstrip("-•* ")
            if not s_clean:
                continue
            s_tokens = set(tokenize(s_clean, expand_synonyms=False))
            overlap = len(q_raw_tokens & s_tokens)
            scored.append((overlap, s_clean))
        scored_idx = [(idx, ov, s) for idx, (ov, s) in enumerate(scored)]
        scored_idx.sort(key=lambda x: (x[1], -x[0]), reverse=True)
        top3 = sorted(scored_idx[:3], key=lambda x: x[0])
        best_sents = [s for _, _, s in top3]
        summary = " ".join(best_sents) if best_sents else top.chunk.text.strip()
        return (
            f"Berdasarkan dokumen **{top.chunk.title}** bagian *{top.chunk.section}*: "
            f"{summary} `[{top.chunk.chunk_id}]`"
        )

    def answer(self, query: str) -> RAGResponse:
        t0 = time.perf_counter()
        cleaned = (query or "").strip()

        # Edge-case guardrail: empty or too-short input
        if len(cleaned) < 3:
            latency_ms = (time.perf_counter() - t0) * 1000.0
            return RAGResponse(
                query=cleaned,
                answer=(
                    "Mohon masukkan pertanyaan akademik yang lebih lengkap "
                    "(minimal 3 karakter), misalnya terkait beban SKS, KRS, KP, "
                    "Skripsi, UKT, Beasiswa, atau layanan surat."
                ),
                citations=[],
                is_refusal=True,
                refusal_reason="input_tidak_valid",
                confidence=0.0,
                latency_ms=latency_ms,
                mode="guardrail",
            )

        results = self.retrieve(cleaned, top_k=self.top_k)
        # Raw cosine check to prevent synonym-free out-of-domain leakage
        top_tfidf = results[0].tfidf_score if results else 0.0
        top_conf = results[0].combined_score if results else 0.0

        if not results or top_tfidf < 0.12 or top_conf < self.confidence_threshold:
            latency_ms = (time.perf_counter() - t0) * 1000.0
            return RAGResponse(
                query=cleaned,
                answer=(
                    "Maaf, pertanyaan tersebut berada di luar cakupan basis pengetahuan "
                    "layanan akademik Program Studi Sistem Informasi FST UINAM yang tersedia. "
                    "Silakan tanyakan seputar regulasi SKS, KRS/KHS, Kerja Praktik, Skripsi, "
                    "UKT, Beasiswa, Cuti Akademik, atau administrasi surat."
                ),
                citations=[],
                is_refusal=True,
                refusal_reason="di_luar_domain",
                confidence=round(top_conf, 4),
                latency_ms=latency_ms,
                mode="guardrail",
            )

        gemini_text = self._try_gemini_generate(cleaned, results)
        if gemini_text:
            ans_text = gemini_text
            mode = "gemini"
        else:
            ans_text = self._extractive_generate(cleaned, results)
            mode = "extractive-rag"

        citations = [
            {
                "chunk_id": r.chunk.chunk_id,
                "source_file": r.chunk.source_file,
                "title": r.chunk.title,
                "section": r.chunk.section,
                "bm25_score": round(r.bm25_score, 4),
                "tfidf_score": round(r.tfidf_score, 4),
                "rrf_score": round(r.rrf_score, 5),
                "combined_score": round(r.combined_score, 4),
            }
            for r in results
        ]
        latency_ms = (time.perf_counter() - t0) * 1000.0
        return RAGResponse(
            query=cleaned,
            answer=ans_text,
            citations=citations,
            is_refusal=False,
            refusal_reason=None,
            confidence=round(top_conf, 4),
            latency_ms=latency_ms,
            mode=mode,
        )
