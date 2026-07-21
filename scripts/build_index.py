"""
Builds the visual search index:
1. Downloads the Imagenette dataset (real photos, 10 diverse categories, 160px variant for speed).
2. Copies a capped number of images per class into data/images/.
3. Encodes every image with a pretrained CLIP model (no training needed).
4. Saves normalized embeddings + metadata for the search API to load.
"""
import json
import shutil
from pathlib import Path

import truststore

truststore.inject_into_ssl()  # use the Windows cert store (fixes corporate SSL-inspection proxies)

import numpy as np
from PIL import Image
from sentence_transformers import SentenceTransformer
from torchvision.datasets import Imagenette

ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "data" / "raw"
IMAGES_DIR = ROOT / "data" / "images"
INDEX_DIR = ROOT / "index"
MAX_PER_CLASS = 40


def download_and_select_images():
    IMAGES_DIR.mkdir(parents=True, exist_ok=True)
    RAW_DIR.mkdir(parents=True, exist_ok=True)

    print("Downloading Imagenette dataset (first run only, ~100MB)...")
    dataset = Imagenette(root=str(RAW_DIR), split="train", size="160px", download=True)
    # dataset.classes is a list of tuples of human-readable synonyms per class.
    class_names = [names[0] for names in dataset.classes]

    per_class_count = {}
    records = []
    for img_path, class_idx in dataset._samples:
        label = class_names[class_idx]
        count = per_class_count.get(label, 0)
        if count >= MAX_PER_CLASS:
            continue
        per_class_count[label] = count + 1

        dest_name = f"{label.replace(' ', '_')}_{count}.jpg"
        dest_path = IMAGES_DIR / dest_name
        if not dest_path.exists():
            shutil.copy(img_path, dest_path)
        records.append({"filename": dest_name, "label": label})

    print(f"Selected {len(records)} images across {len(per_class_count)} categories.")
    return records


def build_embeddings(records):
    print("Loading CLIP model (clip-ViT-B-32)...")
    model = SentenceTransformer("clip-ViT-B-32")

    print("Encoding images...")
    images = [Image.open(IMAGES_DIR / r["filename"]).convert("RGB") for r in records]
    embeddings = model.encode(
        images, batch_size=32, show_progress_bar=True, convert_to_numpy=True
    )
    # Normalize so dot product == cosine similarity at query time.
    embeddings = embeddings / np.linalg.norm(embeddings, axis=1, keepdims=True)

    INDEX_DIR.mkdir(parents=True, exist_ok=True)
    np.save(INDEX_DIR / "embeddings.npy", embeddings.astype(np.float32))
    with open(INDEX_DIR / "metadata.json", "w") as f:
        json.dump(records, f, indent=2)

    print(f"Saved {embeddings.shape[0]} embeddings of dim {embeddings.shape[1]} to {INDEX_DIR}")


if __name__ == "__main__":
    records = download_and_select_images()
    build_embeddings(records)
