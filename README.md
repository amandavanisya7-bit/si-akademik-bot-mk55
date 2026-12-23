# SI-AkademikBot — Chatbot Layanan Akademik Berbasis Hybrid RAG

Capstone Project Mata Kuliah Kecerdasan Buatan (MK55)  
Program Studi Sistem Informasi, Fakultas Sains dan Teknologi  
Universitas Islam Negeri Alauddin Makassar (2026)

## Tim Pengembang (Kelompok 6)
- **Amanda Vanisya M.Z** — NIM: `60900124074` (Project Lead, Backend AI / Hybrid RAG Pipeline, Data Engineering & Evaluasi)
- **A. Hasriayu** — NIM: `60900124070` (Frontend UI Streamlit, Kurasi Basis Pengetahuan, Dokumentasi, Pengujian & Naskah Ilmiah)

## Fitur Utama
- **Hybrid Retrieval (BM25 + TF-IDF Cosine Similarity + Reciprocal Rank Fusion)** atas basis pengetahuan akademik Markdown (`data/`).
- **Guardrail Anti-Halusinasi** berbasis ambang kepercayaan (*confidence threshold*), *negative constraint system prompt*, dan sitasi sumber wajib (`[nama_file#chunk_id]`).
- **Dual Mode Execution**: Mendukung mode **Live Gemini API** (`gemini-2.5-flash`) saat `GEMINI_API_KEY` dikonfigurasi di `.env`, serta **Extractive RAG Fallback (Offline)** agar tetap dapat dijalankan ulang secara deterministik tanpa biaya API.
- **Antarmuka Interaktif Streamlit** dengan transparansi skor retrieval dan pengaturan parameter `Top-K`, `Confidence Threshold`, dan `Temperature`.

## Struktur Repositori
```text
si_akademik_bot/
├── data/                  # 6 dokumen basis pengetahuan akademik (simulasi MK55)
├── tests/
│   ├── eval_rag.py        # Skrip evaluasi otomatis 15 skenario uji
│   └── eval_results.json  # Hasil pengukuran akurasi, Hit@3, dan latensi
├── rag_pipeline.py        # Engine chunking, BM25, TF-IDF, RRF, dan guardrail
├── app.py                 # Antarmuka web Streamlit
├── requirements.txt       # Daftar dependensi Python
├── .env.example           # Contoh konfigurasi kredensial (tanpa API key asli)
└── README.md
```

## Cara Menjalankan Proyek (Reproducibility)
```bash
git clone https://github.com/[username]/si-akademik-bot-mk55.git
cd si-akademik-bot-mk55
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# Opsional: aktifkan Gemini API live
cp .env.example .env

# Jalankan benchmark evaluasi 15 skenario
python tests/eval_rag.py

# Jalankan aplikasi web Streamlit
streamlit run app.py
```
