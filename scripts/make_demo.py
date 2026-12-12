"""Crée un petit jeu de démo pour le déploiement en ligne.

Prend un échantillon aléatoire d'images déjà indexées, les redimensionne
(pour alléger) et copie les embeddings correspondants dans demo/.

Usage :
    python scripts/make_demo.py            # 1000 images
    python scripts/make_demo.py --n 500
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import config


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=1000, help="nombre d'images de démo")
    parser.add_argument("--max-size", type=int, default=512, help="taille max en pixels")
    args = parser.parse_args()

    embeddings = np.load(config.IMAGE_EMBEDDINGS_PATH)
    names = json.loads(config.IMAGE_PATHS_JSON.read_text(encoding="utf-8"))
    names = [Path(n).name for n in names]

    rng = np.random.default_rng(42)
    n = min(args.n, len(names))
    idx = np.sort(rng.choice(len(names), size=n, replace=False))

    demo_dir = config.ROOT_DIR / "demo"
    img_dir = demo_dir / "Images"
    img_dir.mkdir(parents=True, exist_ok=True)

    kept_names = []
    kept_idx = []
    for i in idx:
        src = config.IMAGES_DIR / names[i]
        if not src.exists():
            continue
        img = Image.open(src).convert("RGB")
        img.thumbnail((args.max_size, args.max_size))
        img.save(img_dir / names[i], quality=85)
        kept_names.append(names[i])
        kept_idx.append(i)

    np.save(demo_dir / "image_embeddings.npy", embeddings[kept_idx])
    (demo_dir / "image_paths.json").write_text(
        json.dumps(kept_names, ensure_ascii=False), encoding="utf-8"
    )

    size_mb = sum(f.stat().st_size for f in demo_dir.rglob("*") if f.is_file()) / 1e6
    print(f"{len(kept_names)} images dans {demo_dir} ({size_mb:.0f} Mo)")


if __name__ == "__main__":
    main()
