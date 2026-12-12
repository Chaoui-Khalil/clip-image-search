"""Configuration centrale du projet."""
from pathlib import Path

import torch

# ---------- Chemins ----------
ROOT_DIR = Path(__file__).resolve().parent

RAW_DIR = ROOT_DIR / "data" / "raw"
IMAGES_DIR = RAW_DIR / "Images"
RAW_CAPTIONS = RAW_DIR / "captions.txt"

PROCESSED_DIR = ROOT_DIR / "data" / "processed"
CAPTIONS_CSV = PROCESSED_DIR / "captions.csv"

EMBEDDINGS_DIR = ROOT_DIR / "embeddings"
IMAGE_EMBEDDINGS_PATH = EMBEDDINGS_DIR / "image_embeddings.npy"
IMAGE_PATHS_JSON = EMBEDDINGS_DIR / "image_paths.json"

# ---------- Mode démo (déploiement) ----------
DEMO_DIR = ROOT_DIR / "demo"
if not IMAGES_DIR.exists() and DEMO_DIR.exists():
    IMAGES_DIR = DEMO_DIR / "Images"
    IMAGE_EMBEDDINGS_PATH = DEMO_DIR / "image_embeddings.npy"
    IMAGE_PATHS_JSON = DEMO_DIR / "image_paths.json"

RESULTS_DIR = ROOT_DIR / "results"
METRICS_DIR = RESULTS_DIR / "metrics"
FIGURES_DIR = RESULTS_DIR / "figures"

# ---------- Modèle ----------
MODEL_NAME = "openai/clip-vit-base-patch32"   # plus tard : ...-patch16, clip-vit-large-patch14
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# ---------- Indexation ----------
BATCH_SIZE = 64      # baisse à 32 si erreur de mémoire GPU
NUM_WORKERS = 0      # 0 = le plus sûr sous Windows

# ---------- Recherche et évaluation ----------
TOP_K = 5
RECALL_KS = (1, 5, 10)