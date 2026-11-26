"""Segmentation de graines et de clients grossistes avec Streamlit.

Les notebooks entraînent K-means et CAH puis écrivent un seul fichier dans models/
par jeu de données. L'application charge ce fichier, reconstruit le prétraitement,
les centroïdes et l'ACP à partir du CSV d'entraînement, puis sert aux prédictions.

Lancement :  streamlit run streamlit_app.py
"""

from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from scipy.spatial.distance import cdist
from sklearn.decomposition import PCA
from sklearn.metrics import (
    adjusted_mutual_info_score,
    adjusted_rand_score,
    completeness_score,
    homogeneity_score,
    silhouette_score,
    v_measure_score,
)
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent
MODELS_DIR = ROOT / "models"

# Configuration propre à ce projet (trois jeux, deux modèles par fichier).
DATASETS = {
    "Graines de blé": {
        "file": "wheat_seeds_dataset.csv",
        "model": "graines_ble_segments.joblib",
        "drop": [],
        "transform": "none",
        "unit": "graine",
        "sentence": "Cette graine appartient au cluster : **{}**",
        "names": {
            "kmeans": {0: "graines larges", 1: "graines fines"},
            "cah": {0: "graines fines", 1: "graines larges"},
        },
        "ref": None,
        "info": "210 graines, 7 mesures morphologiques. K-means et CAH (Ward), 2 classes.",
    },
    "Clients grossistes": {
        "file": "Wholesale customers data.csv",
        "model": "clients_grossistes_segments.joblib",
        "drop": ["Channel", "Region"],
        "transform": "log1p",
        "unit": "client",
        "sentence": "Ce client appartient au cluster : **{}**",
        "names": {
            "kmeans": {0: "profil frais / Horeca", 1: "profil épicerie / Retail"},
            "cah": {0: "profil épicerie / Retail", 1: "profil frais / Horeca"},
        },
        "ref": "Channel",
        "info": "440 clients, 6 dépenses annuelles. log1p + standardisation, 2 classes.",
    },
    "Publications Facebook": {
        "file": "Live_20210128.csv",
        "model": "publications_facebook_segments.joblib",
        "drop": [
            "status_id", "status_type", "status_published", "num_reactions",
        ],
        "transform": "log1p",
        "unit": "publication",
        "sentence": "Cette publication appartient au cluster : **{}**",
        "names": {
            "kmeans": {
                0: "vidéos très commentées",
                1: "publications virales",
                2: "photos avec likes",
                3: "engagement faible",
            },
            "cah": {
                0: "engagement faible",
                1: "réactions positives",
                2: "vidéos très partagées",
                3: "publications virales",
            },
        },
        "ref": "status_type",
        "info": "7 050 publications, 8 compteurs d'engagement. log1p + standardisation, 4 classes.",
    },
}


# --------------------------------------------------------------------------- #
# Chargement du modèle unique et reconstruction des objets utiles
# --------------------------------------------------------------------------- #
@st.cache_resource(show_spinner="Chargement du modèle...")
def build_state(dataset: str) -> dict:
    """Charge le fichier modèle et recalcule prétraitement, centroïdes et ACP."""
    cfg = DATASETS[dataset]
    path = MODELS_DIR / cfg["model"]
    if not path.exists():
        raise FileNotFoundError(
            f"{path.name} est absent. Exécute d'abord le notebook correspondant."
        )
    bundle = joblib.load(path)

    raw = pd.read_csv(ROOT / cfg["file"])
    df_full = (
        raw.dropna(axis=1, how="all")
        .dropna()
        .drop_duplicates()
        .reset_index(drop=True)
    )
    df = df_full.drop(columns=cfg["drop"], errors="ignore")
    features = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c])]
    values = df[features].astype(float)
    if cfg["transform"] == "log1p":
        values = np.log1p(values)
    matrix = values.to_numpy(dtype=float)

    # Le TP initial travaillait sur les valeurs brutes ; les deux autres jeux sont standardisés.
    scaler = StandardScaler().fit(matrix) if cfg.get("scale", True) else None
    x = scaler.transform(matrix) if scaler is not None else matrix

    kmeans = bundle["kmeans"]
    cah = bundle["cah"]
    labels_cah = np.asarray(cah.labels_)
    if len(labels_cah) != len(x):
        raise ValueError("Le modèle CAH ne correspond pas au jeu de données fourni.")

    classes_cah = np.unique(labels_cah)
    centroids_cah = np.array([x[labels_cah == c].mean(axis=0) for c in classes_cah])
    pca = PCA(n_components=2).fit(x)

    profiles = {}
    for name, model in (("kmeans", kmeans), ("cah", cah)):
        profiles[name] = (
            pd.DataFrame(x, columns=features)
            .groupby(model.labels_)
            .mean()
            .round(2)
        )

    bounds = df[features].agg(["min", "max", "median"])
    return dict(
        bundle=bundle,
        df=df,
        df_full=df_full,
        features=features,
        scaler=scaler,
        x=x,
        kmeans=kmeans,
        cah=cah,
        classes_cah=classes_cah,
        centroids_cah=centroids_cah,
        pca=pca,
        projection=pd.DataFrame(pca.transform(x), columns=["PC1", "PC2"]),
        profiles=profiles,
        bounds=bounds,
        variance=float(pca.explained_variance_ratio_.sum() * 100),
        source=path.name,
    )


def prepare(values: pd.DataFrame | np.ndarray, state: dict, cfg: dict) -> np.ndarray:
    """Applique le même prétraitement que dans le notebook."""
    arr = np.asarray(values, dtype=float)
    if cfg["transform"] == "log1p" and bool((arr < 0).any()):
        raise ValueError("Le log1p impose des valeurs ≥ 0 (dépenses annuelles).")
    if cfg["transform"] == "log1p":
        arr = np.log1p(arr)
    arr = arr.reshape(-1, len(state["features"]))
    scaler = state["scaler"]
    return scaler.transform(arr) if scaler is not None else arr


def predict(x: np.ndarray, state: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """K-means direct ; CAH par centroïde le plus proche (pas de predict natif)."""
    km_labels = state["kmeans"].predict(x)
    d_km = cdist(x, state["kmeans"].cluster_centers_)
    d_cah = cdist(x, state["centroids_cah"])
    cah_labels = state["classes_cah"][d_cah.argmin(axis=1)]
    return km_labels, cah_labels, d_km, d_cah


def cluster_name(cfg: dict, method: str, label: int) -> str:
    return cfg["names"][method].get(int(label), f"Cluster {int(label)}")


def safe_silhouette(x: np.ndarray, labels: np.ndarray) -> float:
    """Silhouette définie uniquement avec au moins 2 classes et 2 observations."""
    n_classes = len(np.unique(labels))
    return silhouette_score(x, labels) if 1 < n_classes < len(x) else float("nan")


def external_scores(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    return {
        "ARI": adjusted_rand_score(y_true, y_pred),
        "AMI": adjusted_mutual_info_score(y_true, y_pred),
        "Homogénéité": homogeneity_score(y_true, y_pred),
        "Complétude": completeness_score(y_true, y_pred),
        "V-measure": v_measure_score(y_true, y_pred),
    }


# --------------------------------------------------------------------------- #
# Interface
# --------------------------------------------------------------------------- #
st.set_page_config(page_title="Segmentation : graines & grossistes", page_icon="🧠", layout="wide")
st.sidebar.title("🧠 Segmentation")
choix = st.sidebar.radio("Jeu de données", list(DATASETS), key="choix")
cfg = DATASETS[choix]
st.sidebar.info(cfg["info"])
st.sidebar.caption(f"Modèle chargé depuis `models/{cfg['model']}`")

try:
    state = build_state(choix)
except (FileNotFoundError, ValueError) as exc:
    st.error(str(exc))
    st.stop()

st.title(choix)
st.caption(
    f"{len(state['features'])} variables · {len(np.unique(state['kmeans'].labels_))} classes · "
    f"ACP : {state['variance']:.1f} % de variance expliquée"
)

tab_pred, tab_eval, tab_model = st.tabs(["🔮 Prédiction", "📊 Évaluation", "⚙️ Modèle"])

# --------------------------------------------------------------------------- #
# Prédiction
# --------------------------------------------------------------------------- #
with tab_pred:
    mode = st.radio(
        "Mode de prédiction",
        ["Une observation", "Fichier CSV"],
        horizontal=True,
        key="mode_pred",
    )

    if mode == "Une observation":
        st.write(
            f"Saisissez les caractéristiques d'une {cfg['unit']} pour connaître son cluster."
        )
        exemple = st.selectbox(
            "Pré-remplir avec",
            ["Valeurs médianes"] + [f"{cfg['unit'].capitalize()} {i+1}" for i in range(3)],
            key=f"exemple_{choix}",
        )
        if exemple == "Valeurs médianes":
            defaut = state["df"].median(numeric_only=True)
        else:
            defaut = state["df"].iloc[int(exemple.split()[-1]) - 1]

        valeurs = []
        colonnes = st.columns(3)
        for i, col in enumerate(state["features"]):
            with colonnes[i % 3]:
                bornes = state["bounds"][col]
                valeurs.append(
                    st.number_input(
                        col,
                        value=float(defaut[col]),
                        min_value=float(bornes["min"]),
                        max_value=float(bornes["max"]),
                        key=f"{choix}|{col}|{exemple}",
                    )
                )

        if st.button("Prédire le cluster", type="primary", key="btn_pred"):
            try:
                x = prepare(np.array([valeurs]), state, cfg)
                km, cah, d_km, d_cah = predict(x, state)
            except ValueError as exc:
                st.error(str(exc))
            else:
                st.success(
                    cfg["sentence"].format(cluster_name(cfg, "kmeans", km[0]))
                    + f" — CAH : **{cluster_name(cfg, 'cah', cah[0])}**"
                )
                c1, c2 = st.columns(2)
                c1.metric("K-means", int(km[0]), f"distance {d_km[0, km[0]]:.2f}")
                c2.metric("CAH (centroïde)", int(cah[0]), f"distance {d_cah.min():.2f}")
                st.caption("Distance au centroïde de chaque classe")
                st.dataframe(
                    pd.DataFrame(
                        {
                            "Classe": [cluster_name(cfg, "kmeans", c) for c in range(len(d_km[0]))],
                            "K-means": np.round(d_km[0], 3),
                            "CAH": np.round(d_cah[0], 3),
                        }
                    ),
                    hide_index=True,
                    width="stretch",
                )
                pc = state["pca"].transform(x)[0]
                st.info(f"Projection ACP : PC1 = {pc[0]:.2f} · PC2 = {pc[1]:.2f}")
    else:
        uploaded = st.file_uploader(
            "CSV contenant : " + ", ".join(state["features"]), type="csv", key="up_pred"
        )
        if uploaded is None:
            st.info("Téléversez un CSV pour prédire les clusters de chaque ligne.")
        else:
            batch = pd.read_csv(uploaded)
            st.caption(f"{len(batch)} lignes chargées")
            st.dataframe(batch.head(), width="stretch")
            try:
                missing = [c for c in state["features"] if c not in batch.columns]
                if missing:
                    raise ValueError(f"Colonnes manquantes : {', '.join(missing)}")
                x = prepare(batch[state["features"]], state, cfg)
                km, cah, _, _ = predict(x, state)
                sortie = batch.copy()
                sortie["Cluster_Kmeans"] = km
                sortie["Cluster_CAH"] = cah
                sortie["Nom_Kmeans"] = [cluster_name(cfg, "kmeans", c) for c in km]
                sortie["Nom_CAH"] = [cluster_name(cfg, "cah", c) for c in cah]

                st.dataframe(sortie, width="stretch")
                st.download_button(
                    "⬇️ Télécharger les prédictions",
                    data=sortie.to_csv(index=False).encode("utf-8"),
                    file_name=f"predictions_{choix.split()[0].lower()}.csv",
                    mime="text/csv",
                )
                c1, c2 = st.columns(2)
                with c1:
                    st.plotly_chart(
                        px.histogram(sortie, x="Nom_Kmeans", title="Effectifs (K-means)"),
                        width="stretch",
                    )
                with c2:
                    pcs = pd.DataFrame(state["pca"].transform(x), columns=["PC1", "PC2"])
                    st.plotly_chart(
                        px.scatter(
                            pcs,
                            x="PC1",
                            y="PC2",
                            color=sortie["Nom_Kmeans"],
                            title="Projection ACP des prédictions",
                        ),
                        width="stretch",
                    )
            except ValueError as exc:
                st.error(str(exc))

# --------------------------------------------------------------------------- #
# Évaluation
# --------------------------------------------------------------------------- #
with tab_eval:
    source = st.radio(
        "Données à évaluer",
        ["Jeu d'entraînement", "CSV téléversé"],
        horizontal=True,
        key="source_eval",
    )
    if source == "Jeu d'entraînement":
        df_eval = state["df_full"]
        x_eval = state["x"]
        st.caption(f"`{cfg['file']}` — {len(df_eval)} lignes")
    else:
        up_eval = st.file_uploader("CSV à évaluer", type="csv", key="up_eval")
        if up_eval is None:
            st.info("Téléversez un CSV ou choisissez le jeu d'entraînement.")
            st.stop()
        df_eval = pd.read_csv(up_eval)
        try:
            manquants = [c for c in state["features"] if c not in df_eval.columns]
            if manquants:
                raise ValueError(f"Colonnes manquantes : {', '.join(manquants)}")
            x_eval = prepare(df_eval[state["features"]], state, cfg)
        except ValueError as exc:
            st.error(str(exc))
            st.stop()

    km_eval, cah_eval, _, _ = predict(x_eval, state)
    extras = [c for c in df_eval.columns if c not in state["features"]]
    options = ["Aucune"] + extras
    defaut_ref = cfg.get("ref")
    index_ref = options.index(defaut_ref) if defaut_ref in options else 0
    ref = st.selectbox(
        "Variable de référence (optionnelle)",
        options,
        index=index_ref,
        key=f"ref_eval_{choix}",
    )

    m1, m2, m3, m4 = st.columns(4)
    sil_km, sil_cah = safe_silhouette(x_eval, km_eval), safe_silhouette(x_eval, cah_eval)
    m1.metric("Silhouette K-means", f"{sil_km:.3f}" if np.isfinite(sil_km) else "—")
    m2.metric("Silhouette CAH", f"{sil_cah:.3f}" if np.isfinite(sil_cah) else "—")
    m3.metric("ARI K-means ↔ CAH", f"{adjusted_rand_score(km_eval, cah_eval):.3f}")
    m4.metric("AMI K-means ↔ CAH", f"{adjusted_mutual_info_score(km_eval, cah_eval):.3f}")
    st.caption(
        "La classe CAH d'une observation vient du centroïde le plus proche : elle peut "
        "différer légèrement de la partition Ward vue dans le notebook."
    )

    ong1, ong2 = st.tabs(["Accord des partitions", "Avec une variable de référence"])
    with ong1:
        c1, c2 = st.columns(2)
        with c1:
            st.markdown("**K-means × CAH**")
            st.dataframe(
                pd.crosstab(
                    pd.Series(km_eval, name="K-means"), pd.Series(cah_eval, name="CAH")
                ),
                width="stretch",
            )
        with c2:
            st.markdown("**Effectifs**")
            st.dataframe(
                pd.DataFrame(
                    {
                        "K-means": pd.Series(km_eval).value_counts().sort_index(),
                        "CAH": pd.Series(cah_eval).value_counts().sort_index(),
                    }
                ).fillna(0).astype(int),
                width="stretch",
            )
        pcs = pd.DataFrame(state["pca"].transform(x_eval), columns=["PC1", "PC2"])
        pcs["K-means"] = [cluster_name(cfg, "kmeans", c) for c in km_eval]
        pcs["CAH"] = [cluster_name(cfg, "cah", c) for c in cah_eval]
        c1, c2 = st.columns(2)
        with c1:
            st.plotly_chart(
                px.scatter(pcs, x="PC1", y="PC2", color="K-means", title="ACP — K-means"),
                width="stretch",
            )
        with c2:
            st.plotly_chart(
                px.scatter(pcs, x="PC1", y="PC2", color="CAH", title="ACP — CAH"),
                width="stretch",
            )
    with ong2:
        if ref == "Aucune":
            st.info(
                "Choisissez `Channel` (grossistes), `status_type` (Facebook) ou une autre "
                "colonne pour comparer les clusters à des catégories connues."
            )
        else:
            y = pd.factorize(df_eval[ref])[0]
            st.dataframe(
                pd.DataFrame(
                    {
                        "K-means": external_scores(y, km_eval),
                        "CAH": external_scores(y, cah_eval),
                    }
                ).round(3),
                width="stretch",
            )
            st.markdown(f"**Répartition de `{ref}` dans les classes K-means**")
            st.dataframe(
                pd.crosstab(
                    pd.Series(km_eval, name="Cluster"),
                    pd.Series(df_eval[ref].astype(str), name=ref),
                    normalize="index",
                ).round(2),
                width="stretch",
            )

# --------------------------------------------------------------------------- #
# Modèle
# --------------------------------------------------------------------------- #
with tab_model:
    st.write(f"**Fichier chargé :** `models/{state['source']}`")
    st.write("**Contenu :** modèle K-means + modèle CAH (Ward) entraînés par le notebook")
    st.write(f"**Classes :** K-means = {cfg['names']['kmeans']} · CAH = {cfg['names']['cah']}")
    st.write(
        f"**Silhouettes à l'entraînement :** "
        f"K-means {state['bundle']['silhouette_kmeans']:.3f} · "
        f"CAH {state['bundle']['silhouette_cah']:.3f}"
    )
    st.write(f"**Jeu d'entraînement :** {state['df'].shape[0]} lignes, {len(state['features'])} variables")
    base = "standardisation" if state["scaler"] is not None else "valeurs brutes (TP initial)"
    prefix = "log1p puis " if cfg["transform"] == "log1p" else ""
    st.write(f"**Prétraitement :** {prefix}{base}")
    st.write("**Variables :** " + ", ".join(f"`{c}`" for c in state["features"]))
    st.write("**Projection :** ACP 2 composantes recalculée au chargement")
    st.write("**Prédiction :** K-means direct, CAH par centroïde le plus proche (`cdist`).")
    st.caption("Un seul fichier par jeu dans `models/` : les objets de prétraitement ne sont pas dupliqués.")
