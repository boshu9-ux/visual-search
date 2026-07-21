# Visual Search Demo

A minimal Pinterest-style visual search system: upload an image (or click a
sample) and get back visually similar images, ranked by similarity.

Built for a hackathon-scale demo, not production. No model training —
it uses a pretrained CLIP model to embed images, and brute-force cosine
similarity over a few hundred images to retrieve nearest neighbors. That's
enough for a live demo; see "Scaling this up" below for what a production
version would add (approximate nearest neighbor index, re-ranking service,
online training data from clicks, etc. — see the system design this was
based on).

## How it works

- `scripts/build_index.py` downloads a subset of the Oxford-IIIT Pet dataset
  (real photos, 37 breed categories), embeds each image with a pretrained
  CLIP model (`clip-ViT-B-32` via `sentence-transformers`), and saves
  normalized embedding vectors + metadata to `index/`.
- `app.py` is a FastAPI server. On startup it loads the saved embeddings and
  the same CLIP model. `/api/search` embeds an uploaded query image and
  returns the top-k most similar indexed images by cosine similarity (a
  plain dot product, since embeddings are pre-normalized).
  `/api/search_by_id/<filename>` does the same but reuses an already-indexed
  image's embedding (instant — mimics "click an image to find similar ones").
- `static/index.html` is a single-page vanilla JS/HTML frontend: upload box +
  sample image grid + results grid.

## Setup

```
python -m venv .venv
.venv\Scripts\pip install -r requirements.txt
```

## Build the index (first time only)

```
.venv\Scripts\python scripts/build_index.py
```

This downloads the dataset (~800MB, cached after first run) and computes
embeddings for ~700 images (20 per breed x 37 breeds). Takes a few minutes
on CPU.

To index more/fewer images, change `MAX_PER_CLASS` in
`scripts/build_index.py` and re-run.

## Run the app

```
.venv\Scripts\uvicorn app:app --reload
```

Then open http://127.0.0.1:8000

## Scaling this up (if you have more hackathon time)

- Swap brute-force numpy search for FAISS/Annoy/HNSW once you have more than
  a few thousand images — this demo intentionally skips that since it's not
  needed at this scale.
- Add crop-to-search: let the user draw a bounding box on the query image
  and embed only that crop.
- Add a re-ranking step (dedupe near-identical results, filter by category).
- Replace the static pet dataset with your own image set by editing
  `scripts/build_index.py`.
