"""Lance l'évaluation : python scripts/run_evaluation.py"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import config
from src.evaluate import evaluate


def main():
    metrics, df = evaluate()

    config.METRICS_DIR.mkdir(parents=True, exist_ok=True)
    config.FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    # Métriques + rang de chaque requête (pour l'analyse des échecs)
    with open(config.METRICS_DIR / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)
    df.to_csv(config.METRICS_DIR / "ranks.csv", index=False)

    # Affichage
    print(f"\nModèle : {metrics['model']}")
    print(f"Requêtes : {metrics['n_queries']}  |  Images : {metrics['n_images']}")
    for k in config.RECALL_KS:
        print(f"Recall@{k:<2} : {metrics[f'Recall@{k}']:.3f}")
    print(f"Rang médian : {metrics['median_rank']:.0f}")

    # Quelques échecs pour l'analyse qualitative
    fails = df[df["rank"] > 10].sample(5, random_state=0)
    print("\nExemples d'échecs (bonne image au-delà du rang 10) :")
    for _, row in fails.iterrows():
        print(f'  rang {row["rank"]:>4} | "{row["caption"]}" -> {row["image"]}')

    # Graphique pour le rapport
    labels = [f"Recall@{k}" for k in config.RECALL_KS]
    values = [metrics[l] for l in labels]
    fig, ax = plt.subplots(figsize=(5, 4))
    bars = ax.bar(labels, values)
    ax.bar_label(bars, fmt="%.3f")
    ax.set_ylim(0, 1)
    ax.set_title("Recherche texte → image (Flickr8k)")
    fig.savefig(config.FIGURES_DIR / "recall_at_k.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    print(f"\nSauvegardé dans : {config.METRICS_DIR} et {config.FIGURES_DIR}")


if __name__ == "__main__":
    main()