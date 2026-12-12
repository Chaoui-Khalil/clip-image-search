import base64
import io
import sys
import tempfile
from pathlib import Path

import streamlit as st
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import config
from src.search import search_image, search_text

st.set_page_config(page_title="CLIP Image Search", page_icon="🔎", layout="wide")

# ---------------------------------------------------------------- état
st.session_state.setdefault("dark", True)
st.session_state.setdefault("q", "a dog on the beach")
st.session_state.setdefault("go", False)
st.session_state.setdefault("results", None)
st.session_state.setdefault("label", "")

# ---------------------------------------------------------------- thème
if st.session_state.dark:
    P = dict(bg="#0b0f1a", card="#141a2b", border="#252d45", text="#e8ebf5",
             muted="#98a2bf", input="#1a2136", shadow="rgba(0,0,0,.45)")
else:
    P = dict(bg="#f4f6fb", card="#ffffff", border="#e2e6f0", text="#1a2036",
             muted="#5f6984", input="#ffffff", shadow="rgba(40,50,90,.10)")

css_vars = f"""
:root {{
  --bg:{P['bg']}; --card:{P['card']}; --border:{P['border']};
  --text:{P['text']}; --muted:{P['muted']}; --input:{P['input']};
  --shadow:{P['shadow']};
  --accent:#7c5cff; --accent2:#00c2ff;
}}
"""

css = """
.stApp { background: var(--bg); color: var(--text); }
#MainMenu, footer, header[data-testid="stHeader"] { visibility: hidden; height: 0; }
.block-container { max-width: 1150px; padding-top: 1.5rem; }
html, body, [class*="css"], .stMarkdown, p, label, span { color: var(--text); }

.hero { padding: 1.2rem 0 .4rem 0; }
.hero h1 {
  font-size: 2.8rem; font-weight: 800; margin: 0; letter-spacing: -1px;
  background: linear-gradient(90deg, var(--accent), var(--accent2));
  -webkit-background-clip: text; -webkit-text-fill-color: transparent;
}
.hero p { color: var(--muted) !important; font-size: 1.05rem; margin-top: .3rem; }

.badges { display:flex; gap:.5rem; flex-wrap:wrap; margin:.6rem 0 1rem 0; }
.badge {
  padding: .25rem .75rem; border-radius: 999px; font-size: .78rem;
  background: var(--card); border: 1px solid var(--border); color: var(--muted);
}

/* onglets */
.stTabs [data-baseweb="tab-list"] { gap: .5rem; border-bottom: 1px solid var(--border); }
.stTabs [data-baseweb="tab"] { color: var(--muted); font-weight: 600; padding: .6rem 1rem; }
.stTabs [aria-selected="true"] { color: var(--text) !important; }
.stTabs [data-baseweb="tab-highlight"] { background: linear-gradient(90deg,var(--accent),var(--accent2)); }

/* champs */
div[data-baseweb="input"], div[data-baseweb="input"] > div, .stTextInput input {
  background: var(--input) !important; color: var(--text) !important;
  border-radius: 12px !important;
}
div[data-baseweb="input"] { border: 1px solid var(--border) !important; }
[data-testid="stFileUploaderDropzone"] {
  background: var(--input); border: 1px dashed var(--border); border-radius: 14px;
}
[data-testid="stFileUploaderDropzone"] * { color: var(--muted) !important; }
[data-testid="stFileUploaderDropzone"] button { color: var(--text) !important; }

/* boutons */
.stButton > button {
  border-radius: 12px; border: 1px solid var(--border);
  background: var(--card); color: var(--text); font-weight: 600;
  transition: all .15s ease;
}
.stButton > button:hover { border-color: var(--accent); transform: translateY(-1px); }
.stButton > button[kind="primary"] {
  background: linear-gradient(90deg, var(--accent), var(--accent2));
  color: #fff; border: none;
}

/* résultats */
.res-title { font-weight: 700; font-size: 1.15rem; margin: 1.4rem 0 .8rem 0; }
.res-title span { color: var(--accent2); }
.grid { display: grid; grid-template-columns: repeat(auto-fill, minmax(200px, 1fr)); gap: 1rem; }
.rcard {
  background: var(--card); border: 1px solid var(--border); border-radius: 16px;
  overflow: hidden; box-shadow: 0 6px 20px var(--shadow);
  transition: transform .2s ease, border-color .2s ease;
}
.rcard:hover { transform: translateY(-4px); border-color: var(--accent); }
.rcard .imgwrap { position: relative; height: 170px; overflow: hidden; }
.rcard img { width: 100%; height: 100%; object-fit: cover; display: block; }
.rank {
  position: absolute; top: 8px; left: 8px; padding: .15rem .6rem; border-radius: 999px;
  font-size: .75rem; font-weight: 700; color: #fff;
  background: linear-gradient(90deg, var(--accent), var(--accent2));
}
.rinfo { padding: .7rem .85rem .85rem .85rem; }
.rinfo .score { font-size: .8rem; color: var(--muted); display:flex; justify-content:space-between; }
.rinfo .score b { color: var(--text); }
.bar { height: 6px; border-radius: 99px; background: var(--border); margin-top: .4rem; overflow: hidden; }
.bar > div { height: 100%; background: linear-gradient(90deg, var(--accent), var(--accent2)); }

/* à propos */
.about-card {
  background: var(--card); border: 1px solid var(--border); border-radius: 16px;
  padding: 1.2rem 1.4rem; box-shadow: 0 6px 20px var(--shadow); height: 100%;
}
.about-card h4 { margin: 0 0 .5rem 0; }
.about-card p, .about-card li { color: var(--muted) !important; font-size: .95rem; line-height: 1.55; }
.step { display:flex; gap:.8rem; align-items:flex-start; margin:.6rem 0; }
.step .n {
  min-width: 30px; height: 30px; border-radius: 50%; display:flex; align-items:center;
  justify-content:center; font-weight:700; color:#fff;
  background: linear-gradient(135deg, var(--accent), var(--accent2));
}
.footer { text-align:center; color: var(--muted); font-size:.8rem; margin: 2.5rem 0 1rem 0; }
"""

st.markdown(f"<style>{css_vars}{css}</style>", unsafe_allow_html=True)


# ---------------------------------------------------------------- utilitaires
@st.cache_resource(show_spinner="Chargement du modèle CLIP...")
def warmup():
    search_text("warmup", k=1)
    return True


@st.cache_data(show_spinner=False)
def thumb_b64(path: str) -> str:
    img = Image.open(path).convert("RGB")
    img.thumbnail((500, 500))
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=85)
    return base64.b64encode(buf.getvalue()).decode()


def set_example(text):
    st.session_state.q = text
    st.session_state.go = True


def render_results(results, label):
    cards = ""
    for i, (name, score) in enumerate(results, 1):
        p = config.IMAGES_DIR / name
        if not p.exists():
            continue
        pct = max(0, min(score / 0.40, 1)) * 100
        cards += (
            f'<div class="rcard"><div class="imgwrap">'
            f'<img src="data:image/jpeg;base64,{thumb_b64(str(p))}"/>'
            f'<div class="rank">#{i}</div></div>'
            f'<div class="rinfo"><div class="score"><span>Similarité</span>'
            f'<b>{score:.3f}</b></div>'
            f'<div class="bar"><div style="width:{pct:.0f}%"></div></div></div></div>'
        )
    st.markdown(
        f'<div class="res-title">Résultats pour <span>{label}</span></div>'
        f'<div class="grid">{cards}</div>',
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------- en-tête
left, right = st.columns([5, 1])
with left:
    st.markdown(
        '<div class="hero"><h1>CLIP Image Search</h1>'
        '<p>Trouve des images en décrivant ce que tu cherches, ou à partir d\'une autre image.</p></div>'
        '<div class="badges"><span class="badge">OpenAI CLIP</span>'
        '<span class="badge">Recherche sémantique</span>'
        '<span class="badge">Texte → Image</span>'
        '<span class="badge">Image → Image</span></div>',
        unsafe_allow_html=True,
    )
with right:
    st.write("")
    st.toggle("🌙 Mode sombre", key="dark")

warmup()

tab_search, tab_about = st.tabs(["🔎  Recherche", "ℹ️  À propos"])

# ---------------------------------------------------------------- recherche
with tab_search:
    mode = st.radio("Mode", ["Texte", "Image"], horizontal=True, label_visibility="collapsed")
    k = st.slider("Nombre de résultats", 1, 20, config.TOP_K)

    if mode == "Texte":
        c1, c2 = st.columns([5, 1])
        c1.text_input("Requête", key="q", placeholder="Décris l'image (en anglais)...",
                      label_visibility="collapsed")
        clicked = c2.button("Rechercher", type="primary", use_container_width=True)

        st.caption("Essaie :")
        ex = ["a dog on the beach", "two children playing", "a man riding a bike",
              "people climbing a mountain"]
        cols = st.columns(len(ex))
        for col, text in zip(cols, ex):
            col.button(text, key=f"ex_{text}", on_click=set_example, args=(text,),
                       use_container_width=True)

        if (clicked or st.session_state.go) and st.session_state.q.strip():
            st.session_state.go = False
            with st.spinner("Recherche..."):
                st.session_state.results = search_text(st.session_state.q, k=k)
                st.session_state.label = f"« {st.session_state.q} »"
    else:
        uploaded = st.file_uploader("Image", type=["jpg", "jpeg", "png"],
                                    label_visibility="collapsed")
        if uploaded:
            st.image(uploaded, width=220)
        if uploaded and st.button("Rechercher", type="primary"):
            suffix = Path(uploaded.name).suffix
            with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
                tmp.write(uploaded.getbuffer())
                tmp_path = tmp.name
            with st.spinner("Recherche..."):
                st.session_state.results = search_image(tmp_path, k=k)
                st.session_state.label = uploaded.name

    if st.session_state.results:
        render_results(st.session_state.results, st.session_state.label)

# ---------------------------------------------------------------- à propos
with tab_about:
    st.write("")
    a, b = st.columns(2)
    with a:
        st.markdown(
            '<div class="about-card"><h4>Le projet</h4>'
            "<p>Un moteur de recherche d'images basé sur <b>CLIP</b>, un modèle d'OpenAI "
            "qui comprend à la fois les images et le texte. Tu écris une phrase, "
            "et il retrouve les images qui correspondent le mieux, sans mots-clés ni étiquettes.</p>"
            "<p>Le projet inclut aussi une phase d'évaluation (Recall@K) pour mesurer "
            "la qualité des résultats.</p></div>",
            unsafe_allow_html=True,
        )
    with b:
        st.markdown(
            '<div class="about-card"><h4>Comment ça marche</h4>'
            '<div class="step"><div class="n">1</div><p>Chaque image du dataset est transformée '
            "en vecteur (embedding) par CLIP, une seule fois.</p></div>"
            '<div class="step"><div class="n">2</div><p>Ta requête (texte ou image) est transformée '
            "en vecteur dans le même espace.</p></div>"
            '<div class="step"><div class="n">3</div><p>On compare les vecteurs par similarité cosinus '
            "et on affiche les meilleurs résultats.</p></div></div>",
            unsafe_allow_html=True,
        )
    st.write("")
    c, d = st.columns(2)
    with c:
        st.markdown(
            '<div class="about-card"><h4>Technologies</h4>'
            "<p>Python · PyTorch · Hugging Face Transformers · NumPy · Pillow · Streamlit</p></div>",
            unsafe_allow_html=True,
        )
    with d:
        st.markdown(
            '<div class="about-card"><h4>Astuce</h4>'
            "<p>CLIP comprend mieux l'anglais. Plus ta description est précise "
            "(« a black dog running in the water »), meilleurs sont les résultats.</p></div>",
            unsafe_allow_html=True,
        )

st.markdown('<div class="footer">Fait avec CLIP & Streamlit · Projet de CHAOUI Khalil</div>',
            unsafe_allow_html=True)