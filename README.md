# Nebula Health — Backend API

Backend FastAPI untuk aplikasi rekomendasi obat berbasis gejala penyakit.

## Struktur File
```
nebula-backend/
├── main.py                        ← FastAPI app
├── Dataset_Penyakit_Nebula.csv    ← Database 198 penyakit
├── model_tfidf.pkl                ← Model TF-IDF terlatih
├── requirements.txt               ← Dependencies
├── Procfile                       ← Untuk Railway/Heroku
└── runtime.txt                    ← Versi Python
```

## Jalankan Lokal
```bash
pip install -r requirements.txt
uvicorn main:app --reload
```
API tersedia di: http://localhost:8000
Dokumentasi: http://localhost:8000/docs

## Endpoint
- GET  /         → info API
- GET  /health   → cek status
- POST /recommend → rekomendasi obat

## Contoh Request
```json
POST /recommend
{ "gejala": "demam, mual, pusing" }
```
