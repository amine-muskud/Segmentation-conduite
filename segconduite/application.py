from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from .donnees import AFFICHAGE, CLASSES, NOMS

NOMS_MODELES = {
    "prior": "Carte de fréquences",
    "lraspp_basse": "LR-ASPP MobileNetV3 en 144 x 192",
    "lraspp": "LR-ASPP MobileNetV3",
    "lraspp_haute": "LR-ASPP MobileNetV3 en 288 x 384",
    "unet": "U-Net ResNet18",
    "deeplabv3plus": "DeepLabv3+ ResNet18",
}
FORMATS = {"onnx_int8": "quantifié en int8", "onnx_float32": "en float32"}
COULEUR_VOIE_HEX = "#ffd600"
COULEUR_VOIE = (255, 214, 0)
REMPLISSAGE_VOIE = (255, 255, 255, 80)


def charger_exemples(dossier):
    dossier = Path(dossier)
    with open(dossier / "exemples.json") as f:
        info = json.load(f)
    for e in info["exemples"]:
        e["chemin"] = dossier / "images" / e["fichier"]
    return info


def lire_image(source):
    with Image.open(source) as im:
        return np.asarray(im.convert("RGB"))


def agrandir_classes(classes, taille):
    h, w = taille
    return np.asarray(
        Image.fromarray(np.asarray(classes, dtype=np.uint8)).resize((w, h), Image.NEAREST)
    )


def _rgb(code):
    return [int(code[i : i + 2], 16) for i in (1, 3, 5)]


PALETTE = np.array([_rgb(c) if c else [0, 0, 0] for c in AFFICHAGE], dtype=np.float32)
TEINTE = np.array([c is not None for c in AFFICHAGE])


def superposer(image, classes, opacite=0.5):
    image = np.asarray(image).astype(np.float32)
    grandes = np.clip(agrandir_classes(classes, image.shape[:2]), 0, len(AFFICHAGE) - 1)
    alpha = (opacite * TEINTE[grandes])[..., None]
    melange = (1 - alpha) * image + alpha * PALETTE[grandes]
    return melange.clip(0, 255).astype(np.uint8)


def points_voie(voie, cote, taille_modele, taille_image, n=40):
    if getattr(voie, cote) is None:
        return []
    hm, wm = taille_modele
    hi, wi = taille_image
    ys = np.linspace(voie.y_haut, voie.y_bas - 1, n)
    xs = voie.x(cote, ys)
    return list(zip((xs * wi / wm).tolist(), (ys * hi / hm).tolist(), strict=True))


def dessiner_voie(image, voie, taille_modele, epaisseur=6):
    base = Image.fromarray(np.asarray(image)).convert("RGBA")
    calque = Image.new("RGBA", base.size, (0, 0, 0, 0))
    dessin = ImageDraw.Draw(calque)
    taille_image = (base.size[1], base.size[0])
    gauche = points_voie(voie, "gauche", taille_modele, taille_image)
    droite = points_voie(voie, "droite", taille_modele, taille_image)
    if gauche and droite:
        dessin.polygon(gauche + droite[::-1], fill=REMPLISSAGE_VOIE)
    for points in (gauche, droite):
        if points:
            dessin.line(points, fill=COULEUR_VOIE + (255,), width=epaisseur)
    return np.asarray(Image.alpha_composite(base, calque).convert("RGB"))


def parts_classes(classes):
    compte = np.bincount(np.asarray(classes).ravel(), minlength=len(CLASSES))[: len(CLASSES)]
    total = max(int(compte.sum()), 1)
    return {NOMS[i]: float(compte[i] / total) for i in range(len(CLASSES))}


def couleur_hex(indice):
    return AFFICHAGE[indice] or "#c2c2c2"


def description_modele(info):
    nom = NOMS_MODELES.get(info["modele"], info["modele"])
    return f"Modèle {nom} {FORMATS.get(info['format'], '')}, exécuté avec ONNX Runtime."


def nombre(valeur, decimales=1):
    return f"{valeur:.{decimales}f}".replace(".", ",")


def mesurer(segmenteur, image, passages=5):
    sorties = [segmenteur(image) for _ in range(passages)]
    sortie = dict(sorties[-1])
    sortie["durees_ms"] = {
        cle: float(np.median([s["durees_ms"][cle] for s in sorties]))
        for cle in sorties[0]["durees_ms"]
    }
    return sortie
