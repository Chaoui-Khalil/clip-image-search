"""Phase d'indexation : encode toutes les images et sauvegarde les embeddings."""
import json

import numpy as np
from torch.utils.data import DataLoader
from tqdm import tqdm

import config
from src.dataset import ImageDataset, collate_fn, get_image_names
from src.model import encode_images


def build_index():
    """Encode toutes les images par batchs, puis sauvegarde .npy et .json."""
    names = get_image_names()
    loader = DataLoader(
        ImageDataset(names),
        batch_size=config.BATCH_SIZE,
        shuffle=False,                 # indispensable : garde l'ordre des noms
        num_workers=config.NUM_WORKERS,
        collate_fn=collate_fn,
    )

    all_embeddings, all_names = [], []
    for images, batch_names in tqdm(loader, desc="Indexation"):
        all_embeddings.append(encode_images(images))
        all_names.extend(batch_names)

    embeddings = np.concatenate(all_embeddings, axis=0)   # (N, 512)

    config.EMBEDDINGS_DIR.mkdir(parents=True, exist_ok=True)
    np.save(config.IMAGE_EMBEDDINGS_PATH, embeddings)
    with open(config.IMAGE_PATHS_JSON, "w", encoding="utf-8") as f:
        json.dump(all_names, f)

    return embeddings, all_names


def load_index():
    """Recharge l'index sauvegardé (utilisé par la recherche et l'évaluation)."""
    embeddings = np.load(config.IMAGE_EMBEDDINGS_PATH)
    with open(config.IMAGE_PATHS_JSON, encoding="utf-8") as f:
        names = json.load(f)
    return embeddings, names