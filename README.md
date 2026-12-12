# 🔎 CLIP Image Search

<p align="center">
  <a href="https://clip-image-search-khalil.streamlit.app/">
    <img src="https://static.streamlit.io/badges/streamlit_badge_black_white.svg" alt="Ouvrir l'app Streamlit" height="40">
  </a>
</p>

<p align="center">
  <b>👉 <a href="https://clip-image-search-khalil.streamlit.app/">Essayer la démo en ligne</a> 👈</b>
</p>

> ℹ️ La démo en ligne utilise un échantillon de 1000 images. Le projet complet fonctionne sur 8000 images en local.

Moteur de recherche d'images sémantique basé sur **CLIP** (OpenAI).
Décris ce que tu cherches en une phrase, ou donne une image, et le moteur retrouve les images les plus proches, sans mots-clés ni étiquettes.


## Fonctionnalités

- Recherche **texte → image** (« a dog on the beach »)
- Recherche **image → image**
- Interface **Streamlit** avec mode sombre / clair
- Évaluation avec **Recall@K** (1, 5, 10)

## Comment ça marche

1. Chaque image du dataset est transformée en vecteur (embedding) par CLIP, une seule fois.
2. La requête (texte ou image) est transformée en vecteur dans le même espace.
3. On compare les vecteurs par similarité cosinus et on retourne les meilleurs résultats.

## Structure du projet

```
├── app/          # interface Streamlit
├── src/          # modèle, dataset, indexation, recherche, évaluation
├── scripts/      # scripts en ligne de commande
├── results/      # métriques
├── demo/         # petit échantillon pour la démo en ligne
└── config.py     # paramètres du projet
```

## Installation

```bash
git clone https://github.com/TON_PSEUDO/clip-image-search.git
cd clip-image-search
python -m venv venv
venv\Scripts\activate        # Windows
# source venv/bin/activate   # Mac / Linux
pip install -r requirements.txt
```

## Utilisation

```bash
# Interface web
streamlit run app/app.py

# Recherche en terminal
python scripts/run_search.py "a dog on the beach" --k 5
python scripts/run_search.py --image chemin/vers/image.jpg
```

### Utiliser le dataset complet

Le dépôt contient seulement un échantillon (`demo/`). Pour utiliser le dataset complet :

1. Télécharge Flickr8k (par exemple sur Kaggle) : images dans `data/raw/Images/` et `captions.txt` dans `data/raw/`
2. Construis l'index : `python scripts/build_index.py`
3. Évalue : `python scripts/run_evaluation.py`

Quand `data/raw/Images` existe, le projet l'utilise automatiquement à la place de `demo/`.

## Technologies

Python · PyTorch · Hugging Face Transformers · NumPy · Pillow · Streamlit

## Dataset

Images et légendes de type Flickr8k.

## Résultats

Voir `results/metrics/metrics.json`.

## Auteur

CHAOUI Khalil