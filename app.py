from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from segconduite import application
from segconduite.donnees import CLASSES, NOMS
from segconduite.inference import Segmenteur

RACINE = Path(__file__).parent
DEMO = RACINE / "demo"
RAPPORTS = RACINE / "reports"
IMAGES = RACINE / "docs" / "img"
TEXTE_2 = "#666666"
MOMENTS = {"jour": "jour", "crepuscule": "crépuscule", "nuit": "nuit"}

st.set_page_config(page_title="Segmentation de scènes de conduite", layout="wide")


@st.cache_resource
def segmenteur():
    return Segmenteur(DEMO / "modele.onnx", fils=4)


@st.cache_data
def exemples():
    return application.charger_exemples(DEMO)


def graphique(parts):
    noms = list(parts)
    valeurs = [100 * parts[n] for n in noms]
    fig = go.Figure(
        go.Bar(
            x=valeurs,
            y=noms,
            orientation="h",
            marker={
                "color": [application.couleur_hex(i) for i in range(len(noms))],
                "cornerradius": 4,
            },
            text=[f"{application.nombre(v)} %" for v in valeurs],
            textposition="outside",
            textfont={"color": TEXTE_2},
            hovertemplate="%{y} : %{text}<extra></extra>",
        )
    )
    fig.update_layout(
        height=260,
        margin={"l": 10, "r": 30, "t": 10, "b": 30},
        xaxis={"title": "Part de l'image (%)", "range": [0, 100], "gridcolor": "#e6e6e6"},
        yaxis={"tickfont": {"color": TEXTE_2}, "autorange": "reversed"},
        plot_bgcolor="white",
        bargap=0.35,
    )
    return fig


st.title("Segmentation de scènes de conduite")
info = exemples()
st.caption(
    "Images de caméra embarquée du jeu comma10k. Les exemples viennent de véhicules jamais vus "
    f"à l'entraînement. {application.description_modele(info)}"
)
onglet_demo, onglet_resultats = st.tabs(["Segmentation", "Résultats"])

with onglet_demo:
    source = st.radio("Image", ["Exemple de test", "Mon image"], horizontal=True)
    image = None
    if source == "Exemple de test":
        liste = info["exemples"]
        choix = st.selectbox(
            "Exemple",
            range(len(liste)),
            format_func=lambda i: f"Exemple {i + 1}  ({MOMENTS[liste[i]['luminosite']]})",
        )
        image = application.lire_image(liste[choix]["chemin"])
    else:
        fichier = st.file_uploader(
            "Image de caméra avant (PNG ou JPEG)", type=["png", "jpg", "jpeg"]
        )
        if fichier is not None:
            image = application.lire_image(fichier)
    if image is not None:
        c1, c2 = st.columns([3, 1])
        with c2:
            opacite = st.slider("Opacité des classes", 0.0, 1.0, 0.45, 0.05)
            montrer_voie = st.checkbox("Afficher la voie", value=True)
        sortie = application.mesurer(segmenteur(), image)
        rendu = application.superposer(image, sortie["classes"], opacite)
        if montrer_voie:
            rendu = application.dessiner_voie(rendu, sortie["voie"], sortie["classes"].shape)
        with c1:
            st.image(rendu, width="stretch")
        with c2:
            d = sortie["durees_ms"]
            st.metric("Temps total, médiane de 5 passages", f"{application.nombre(d['total'])} ms")
            st.metric("Images par seconde", f"{1000 / d['total']:.0f}")
            decalage = sortie["voie"].decalage()
            st.metric(
                "Décalage dans la voie",
                "non détectée" if decalage is None else f"{100 * decalage:+.0f} %",
            )
        st.plotly_chart(graphique(application.parts_classes(sortie["classes"])), width="stretch")
        st.caption(
            f"Réseau {application.nombre(d['reseau'])} ms, "
            f"redimensionnement {application.nombre(d['redimensionnement'])} ms, "
            f"voie {application.nombre(d['voies'])} ms. Le décalage est la position du centre "
            "de l'image par rapport au centre de la voie, en part de la largeur de la voie "
            "(positif à droite)."
        )

with onglet_resultats:
    chemin = RAPPORTS / "resultats.json"
    if chemin.exists():
        with open(chemin) as f:
            res = json.load(f)
        lignes = []
        for nom in ("prior", "lraspp", "unet", "deeplabv3plus"):
            r = res["modeles"].get(nom)
            if r is None:
                continue
            lignes.append(
                {
                    "Modèle": application.NOMS_MODELES.get(nom, nom),
                    "mIoU véhicules inconnus (%)": round(100 * r["test_inconnus"]["miou"], 2),
                    "mIoU véhicules connus (%)": round(100 * r["test_connus"]["miou"], 2),
                    **{
                        f"IoU {NOMS[i]} (%)": round(100 * r["test_inconnus"]["iou"][i], 1)
                        for i in range(len(CLASSES))
                    },
                }
            )
        st.dataframe(pd.DataFrame(lignes), hide_index=True, width="stretch")
    for fichier in ("exemples.png", "pareto.png", "robustesse.png", "voies.png"):
        if (IMAGES / fichier).exists():
            st.image(str(IMAGES / fichier), width="stretch")
    if not np.any([(IMAGES / f).exists() for f in ("exemples.png",)]):
        st.info("Lancer `python -m segconduite figures` pour générer les figures.")
