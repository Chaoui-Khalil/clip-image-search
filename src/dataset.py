"""Lecture des images et des légendes, nettoyage, vérification."""
import pandas as pd
from PIL import Image
from torch.utils.data import Dataset
from tqdm import tqdm

import config


def get_image_names():
    """Liste triée des noms de fichiers .jpg dans data/raw/Images."""
    return sorted(p.name for p in config.IMAGES_DIR.glob("*.jpg"))


def find_corrupted_images(image_names):
    """Retourne (images valides, images corrompues)."""
    valid, bad = [], []
    for name in tqdm(image_names, desc="Vérification des images"):
        try:
            with Image.open(config.IMAGES_DIR / name) as img:
                img.verify()
            valid.append(name)
        except Exception:
            bad.append(name)
    return valid, bad


def load_captions():
    """Charge captions.txt et nettoie le texte des légendes."""
    df = pd.read_csv(config.RAW_CAPTIONS)
    df["caption"] = (
        df["caption"].astype(str)
        .str.replace(r"\s*\.\s*$", "", regex=True)   # enlève le " ." final
        .str.replace(r"\s+", " ", regex=True)        # espaces multiples
        .str.strip()
    )
    df = df[df["caption"] != ""].drop_duplicates().reset_index(drop=True)
    return df


def build_processed_captions():
    """Garde seulement les légendes d'images valides et sauvegarde captions.csv."""
    valid, bad = find_corrupted_images(get_image_names())
    df = load_captions()
    df = df[df["image"].isin(valid)].reset_index(drop=True)

    config.PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(config.CAPTIONS_CSV, index=False)
    return df, valid, bad


class ImageDataset(Dataset):
    """Retourne (image PIL en RGB, nom du fichier). Utilisé par l'indexation."""

    def __init__(self, image_names):
        self.image_names = image_names

    def __len__(self):
        return len(self.image_names)

    def __getitem__(self, idx):
        name = self.image_names[idx]
        image = Image.open(config.IMAGES_DIR / name).convert("RGB")
        return image, name


def collate_fn(batch):
    """Regroupe un batch en deux listes : images et noms."""
    images, names = zip(*batch)
    return list(images), list(names)


if __name__ == "__main__":
    df, valid, bad = build_processed_captions()
    print(f"Images valides     : {len(valid)}")
    print(f"Images corrompues  : {len(bad)} {bad}")
    print(f"Légendes gardées   : {len(df)}")
    print(f"Légendes / image   : {len(df) / len(valid):.1f}")
    print("\nExemples :")
    print(df.head(5).to_string(index=False))
    print("\nSauvegardé dans :", config.CAPTIONS_CSV)