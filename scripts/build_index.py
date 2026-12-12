"""Lance l'indexation complète : python scripts/build_index.py"""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import config
from src.indexer import build_index


def main():
    start = time.time()
    embeddings, names = build_index()
    elapsed = time.time() - start

    print(f"\nImages indexées : {len(names)}")
    print(f"Shape des embeddings : {embeddings.shape}")
    print(f"Temps d'indexation : {elapsed:.0f} s")
    print(f"Fichier : {config.IMAGE_EMBEDDINGS_PATH}")


if __name__ == "__main__":
    main()