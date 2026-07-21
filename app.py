"""FastAPI backend for the visual search demo."""
import io
import json
from pathlib import Path

import truststore

truststore.inject_into_ssl()  # use the Windows cert store (fixes corporate SSL-inspection proxies)

import numpy as np
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.staticfiles import StaticFiles
from PIL import Image
from sentence_transformers import SentenceTransformer

ROOT = Path(__file__).resolve().parent
INDEX_DIR = ROOT / "index"
IMAGES_DIR = ROOT / "data" / "images"

app = FastAPI(title="Visual Search")

model: SentenceTransformer | None = None
embeddings: np.ndarray | None = None
metadata: list[dict] = []


@app.on_event("startup")
def load_index():
    global model, embeddings, metadata
    if not (INDEX_DIR / "embeddings.npy").exists():
        raise RuntimeError(
            "No index found. Run `python scripts/build_index.py` first."
        )
    embeddings = np.load(INDEX_DIR / "embeddings.npy")
    with open(INDEX_DIR / "metadata.json") as f:
        metadata = json.load(f)
    model = SentenceTransformer("clip-ViT-B-32")
    print(f"Loaded {len(metadata)} indexed images.")


def top_k(query_embedding: np.ndarray, k: int = 12):
    query_embedding = query_embedding / np.linalg.norm(query_embedding)
    scores = embeddings @ query_embedding
    top_idx = np.argsort(-scores)[:k]
    return [
        {
            "filename": metadata[i]["filename"],
            "label": metadata[i]["label"],
            "score": float(scores[i]),
            "url": f"/images/{metadata[i]['filename']}",
        }
        for i in top_idx
    ]


@app.post("/api/search")
async def search(file: UploadFile = File(...)):
    contents = await file.read()
    try:
        image = Image.open(io.BytesIO(contents)).convert("RGB")
    except Exception:
        raise HTTPException(400, "Could not read uploaded file as an image.")
    query_embedding = model.encode(image, convert_to_numpy=True)
    return {"results": top_k(query_embedding)}


@app.post("/api/search_by_id/{filename}")
def search_by_id(filename: str):
    match = next((m for m in metadata if m["filename"] == filename), None)
    if match is None:
        raise HTTPException(404, "Unknown image id.")
    idx = metadata.index(match)
    return {"results": top_k(embeddings[idx])}


@app.get("/api/samples")
def samples(n: int = 12):
    step = max(1, len(metadata) // n)
    picked = metadata[::step][:n]
    return {
        "samples": [
            {"filename": m["filename"], "label": m["label"], "url": f"/images/{m['filename']}"}
            for m in picked
        ]
    }


app.mount("/images", StaticFiles(directory=str(IMAGES_DIR)), name="images")
app.mount("/", StaticFiles(directory=str(ROOT / "static"), html=True), name="static")
