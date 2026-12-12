"""Phase de recherche : texte -> image et image -> image."""
from pathlib import Path
import numpy as np
from PIL import Image

import config
from src.indexer import load_index
from src.model import encode_images, encode_text

_embeddings = None
_names = None


def _get_index():
    """Charge l'index une seule fois, puis le garde en mémoire."""
    global _embeddings, _names
    if _embeddings is None:
        _embeddings, _names = load_index()
    return _embeddings, _names


def _top_k(query_vec, k, skip=None):
    """Compare un vecteur requête à toutes les images, retourne le top-K."""
    embeddings, names = _get_index()
    scores = embeddings @ query_vec                  # similarité cosinus (N,)
    order = np.argsort(-scores)                      # du plus similaire au moins
    results = []
    for i in order:
        if names[i] == skip:
            continue
        results.append((names[i], float(scores[i])))
        if len(results) == k:
            break
    return results


def search_text(query, k=config.TOP_K):
    """Recherche texte -> image. Retourne [(nom_image, score), ...]."""
    query_vec = encode_text([query])[0]
    return _top_k(query_vec, k)


def search_image(image_path, k=config.TOP_K):
    """Recherche image -> image (bonus BF7).

    Si l'image fait partie du dataset, elle est exclue des résultats.
    """
    image = Image.open(image_path).convert("RGB")
    query_vec = encode_images([image])[0]
    return _top_k(query_vec, k, skip=Path(image_path).name)