"""Fonctions annexes : affichage des résultats."""
import os

import matplotlib
matplotlib.use("Agg")          # pas de fenêtre Tkinter : on génère un PNG
import matplotlib.pyplot as plt
from PIL import Image

import config


def show_results(query, results, save_path=None, show=True):
    """Dessine les images trouvées avec leur score, sauvegarde le PNG,
    et l'ouvre avec la visionneuse Windows si show=True.

    results : liste de (nom_image, score).
    """
    n = len(results)
    fig, axes = plt.subplots(1, n, figsize=(3.2 * n, 3.8), squeeze=False)

    for ax, (name, score) in zip(axes[0], results):
        ax.imshow(Image.open(config.IMAGES_DIR / name).convert("RGB"))
        ax.set_title(f"{score:.3f}", fontsize=11)
        ax.axis("off")

    fig.suptitle(f'Requête : "{query}"', fontsize=13)
    plt.tight_layout()

    if save_path:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        if show:
            os.startfile(save_path)    # ouvre le PNG (Windows uniquement)
    plt.close(fig)