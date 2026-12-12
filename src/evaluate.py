"""Évaluation : Recall@K en utilisant chaque légende comme requête."""
import numpy as np
import pandas as pd
from tqdm import tqdm

import config
from src.indexer import load_index
from src.model import encode_text


def compute_ranks(text_emb, img_emb, gt_idx, chunk=1000):
    """Pour chaque légende, rang (1 = meilleur) de sa bonne image."""
    ranks = np.empty(len(text_emb), dtype=np.int64)
    for s in range(0, len(text_emb), chunk):
        sim = text_emb[s:s + chunk] @ img_emb.T                    # (chunk, N)
        correct = sim[np.arange(len(sim)), gt_idx[s:s + chunk]]    # score de la bonne image
        ranks[s:s + chunk] = (sim > correct[:, None]).sum(axis=1) + 1
    return ranks


def evaluate(batch_size=256):
    """Retourne (métriques, DataFrame avec le rang de chaque requête)."""
    img_emb, names = load_index()
    name_to_idx = {n: i for i, n in enumerate(names)}

    df = pd.read_csv(config.CAPTIONS_CSV)
    df = df[df["image"].isin(name_to_idx)].reset_index(drop=True)
    gt_idx = df["image"].map(name_to_idx).to_numpy()
    captions = df["caption"].tolist()

    text_emb = []
    for i in tqdm(range(0, len(captions), batch_size), desc="Encodage des légendes"):
        text_emb.append(encode_text(captions[i:i + batch_size]))
    text_emb = np.concatenate(text_emb)

    ranks = compute_ranks(text_emb, img_emb, gt_idx)
    df["rank"] = ranks

    metrics = {f"Recall@{k}": float((ranks <= k).mean()) for k in config.RECALL_KS}
    metrics["median_rank"] = float(np.median(ranks))
    metrics["n_queries"] = int(len(ranks))
    metrics["n_images"] = int(len(names))
    metrics["model"] = config.MODEL_NAME
    return metrics, df