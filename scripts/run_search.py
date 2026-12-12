"""Recherche depuis le terminal.

Exemples :
    python scripts/run_search.py "a dog running on the beach"
    python scripts/run_search.py "two children playing" --k 8
    python scripts/run_search.py --image data/raw/Images/1000268201_693b08cb0e.jpg
"""
import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import config
from src.search import search_image, search_text
from src.utils import show_results


def main():
    parser = argparse.ArgumentParser(description="Moteur de recherche d'images CLIP")
    parser.add_argument("query", nargs="?", help="requête texte")
    parser.add_argument("--image", help="chemin d'une image (recherche image -> image)")
    parser.add_argument("--k", type=int, default=config.TOP_K, help="nombre de résultats")
    parser.add_argument("--no-show", action="store_true", help="ne pas ouvrir la fenêtre")
    args = parser.parse_args()

    if not args.query and not args.image:
        parser.error("donne une requête texte ou --image")

    if args.image:
        label = f"image : {Path(args.image).name}"
        run = lambda: search_image(args.image, args.k)
    else:
        label = args.query
        run = lambda: search_text(args.query, args.k)

    run()                                   # 1er appel : charge modèle + index
    start = time.time()
    results = run()                         # 2e appel : temps réel de recherche
    elapsed = (time.time() - start) * 1000

    print(f'\nRequête : "{label}"  ({elapsed:.0f} ms)\n')
    for rank, (name, score) in enumerate(results, 1):
        print(f"{rank}. {score:.3f}  {name}")

    safe = "".join(c if c.isalnum() else "_" for c in label)[:50]
    save_path = config.FIGURES_DIR / f"search_{safe}.png"
    show_results(label, results, save_path=save_path, show=not args.no_show)
    print(f"\nFigure sauvegardée : {save_path}")


if __name__ == "__main__":
    main()