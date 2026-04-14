from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import pandas as pd
import numpy as np
import ast
import os

app = FastAPI(
    title="Nebula Health API",
    description="API rekomendasi obat berdasarkan gejala penyakit - Nebula Health v2",
    version="2.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Load & build model saat startup ─────────────────────────────────────────
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

df = pd.read_csv(os.path.join(BASE_DIR, "Dataset_Penyakit_Nebula.csv"))
df_filter = df[["Penyakit", "Deskripsi", "Gejala", "Obat"]].copy()

def clean_text(data: str) -> str:
    data = str(data).lower()
    for ch in ["[", "]", ",", "'"]:
        data = data.replace(ch, "")
    return data

# Build TF-IDF langsung dari CSV — tidak bergantung versi sklearn
gejala_clean = df_filter["Gejala"].apply(clean_text)
vector_tfidf = TfidfVectorizer()
matrix_tfidf = vector_tfidf.fit_transform(gejala_clean)

def parse_gejala(raw: str) -> list:
    try:
        return ast.literal_eval(raw)
    except Exception:
        return [g.strip() for g in raw.split(",") if g.strip()]

def parse_obat(raw: str) -> list:
    return [o.strip() for o in raw.split(",") if o.strip()]

# ── Endpoints ────────────────────────────────────────────────────────────────

@app.get("/")
def root():
    return {
        "app": "Nebula Health API",
        "version": "2.0.0",
        "status": "running",
        "total_penyakit": len(df_filter),
        "docs": "/docs"
    }

@app.post("/recommend")
def recommend(req: dict):
    gejala = req.get("gejala", "").strip()
    if not gejala:
        raise HTTPException(status_code=400, detail="Gejala tidak boleh kosong")

    input_clean = clean_text(gejala)
    input_vec = vector_tfidf.transform([input_clean])
    similarities = cosine_similarity(matrix_tfidf, input_vec).flatten()
    top_indices = np.argsort(similarities)[::-1][:5]

    results = []
    for idx in top_indices:
        row = df_filter.iloc[idx]
        results.append({
            "penyakit": row["Penyakit"],
            "deskripsi": row["Deskripsi"],
            "gejala": parse_gejala(row["Gejala"]),
            "obat": parse_obat(row["Obat"]),
            "similarity": round(float(similarities[idx]), 4)
        })

    return {"results": results, "query": gejala}

@app.get("/health")
def health():
    return {"status": "ok", "model": "tfidf-rebuilt", "records": len(df_filter)}
