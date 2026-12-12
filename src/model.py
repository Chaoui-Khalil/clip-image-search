"""Chargement de CLIP et encodage des images / textes en embeddings."""
import numpy as np
import torch
from transformers import CLIPModel, CLIPProcessor

import config

_model = None
_processor = None


def get_model():
    """Charge CLIP une seule fois, puis le réutilise."""
    global _model, _processor
    if _model is None:
        print(f"Chargement de {config.MODEL_NAME} sur {config.DEVICE}...")
        _model = CLIPModel.from_pretrained(config.MODEL_NAME).to(config.DEVICE).eval()
        _processor = CLIPProcessor.from_pretrained(config.MODEL_NAME)
    return _model, _processor


@torch.no_grad()
def encode_images(images):
    """Liste d'images PIL -> tableau numpy (n, 512), vecteurs normalisés."""
    model, processor = get_model()
    inputs = processor(images=images, return_tensors="pt")
    pixel_values = inputs["pixel_values"].to(config.DEVICE)

    pooled = model.vision_model(pixel_values=pixel_values).pooler_output
    emb = model.visual_projection(pooled)          # projection vers l'espace partagé
    emb = emb / emb.norm(dim=-1, keepdim=True)     # normalisation
    return emb.cpu().numpy().astype(np.float32)


@torch.no_grad()
def encode_text(texts):
    """Liste de textes -> tableau numpy (n, 512), vecteurs normalisés."""
    model, processor = get_model()
    inputs = processor(text=texts, return_tensors="pt", padding=True, truncation=True)
    input_ids = inputs["input_ids"].to(config.DEVICE)
    attention_mask = inputs["attention_mask"].to(config.DEVICE)

    pooled = model.text_model(input_ids=input_ids, attention_mask=attention_mask).pooler_output
    emb = model.text_projection(pooled)            # projection vers l'espace partagé
    emb = emb / emb.norm(dim=-1, keepdim=True)
    return emb.cpu().numpy().astype(np.float32)


if __name__ == "__main__":
    # ---------- Mini-prototype sur 100 images ----------
    import pandas as pd
    from PIL import Image

    df = pd.read_csv(config.CAPTIONS_CSV)
    names = df["image"].drop_duplicates().tolist()[:100]
    first_caption = df.drop_duplicates("image").set_index("image").loc[names, "caption"].tolist()

    images = [Image.open(config.IMAGES_DIR / n).convert("RGB") for n in names]
    img_emb = encode_images(images)
    txt_emb = encode_text(first_caption)

    print("Embeddings images :", img_emb.shape)
    print("Embeddings textes :", txt_emb.shape)
    print("Norme d'un vecteur :", float(np.linalg.norm(img_emb[0])))

    # Chaque légende doit retrouver SON image
    sim = txt_emb @ img_emb.T                       # (100, 100)
    ranks = (-sim).argsort(axis=1)
    r1 = np.mean([i == ranks[i][0] for i in range(100)])
    r5 = np.mean([i in ranks[i][:5] for i in range(100)])
    print(f"Recall@1 (100 images) : {r1:.2f}")
    print(f"Recall@5 (100 images) : {r5:.2f}")