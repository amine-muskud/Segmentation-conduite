from __future__ import annotations

import io

import numpy as np
from PIL import Image, ImageFilter

from . import voies
from .donnees import CLASSES
from .entrainement import normaliser
from .evaluation import logits_natifs
from .metriques import difference_appariee, intervalle, scores

BANDES = (("nuit", 0, 25), ("crepuscule", 25, 45), ("jour", 45, 1e9))


def bande(ligne):
    for nom, bas, haut in BANDES:
        if bas <= ligne["luminance_haut"] < haut:
            return nom
    return BANDES[-1][0]


def par_groupe(confusions, etiquettes):
    etiquettes = np.asarray(etiquettes)
    sortie = {}
    for e in sorted(set(etiquettes.tolist())):
        masque = etiquettes == e
        sortie[e] = {"images": int(masque.sum()), **scores(confusions[masque].sum(0))}
    return sortie


def comparaisons(confusions, groupes, reference, autres, n=1000):
    sortie = {}
    for nom in autres:
        sortie[nom] = difference_appariee(confusions[nom], confusions[reference], groupes, n=n)
        for c, classe in enumerate(CLASSES):
            sortie[nom][f"iou_{classe}"] = difference_appariee(
                confusions[nom],
                confusions[reference],
                groupes,
                n=n,
                fonction=lambda m, c=c: scores(m)["iou"][c],
            )
    return sortie


def graines(resultats, test="test_inconnus"):
    valeurs = np.array([r[test]["miou"] for r in resultats])
    iou = np.array([r[test]["iou"] for r in resultats])
    return {
        "miou": valeurs.tolist(),
        "moyenne": float(valeurs.mean()),
        "ecart_type": float(valeurs.std(ddof=1)),
        "iou_moyenne": iou.mean(0).tolist(),
        "iou_ecart_type": iou.std(0, ddof=1).tolist(),
    }


def _par_image(images, fonction):
    return np.stack([np.asarray(fonction(Image.fromarray(np.asarray(im)))) for im in images])


def _jpeg(qualite):
    def appliquer(image):
        tampon = io.BytesIO()
        image.save(tampon, format="JPEG", quality=qualite)
        tampon.seek(0)
        return Image.open(tampon).convert("RGB")

    return appliquer


def _bruit(sigma):
    def appliquer(images):
        rng = np.random.default_rng(0)
        x = np.asarray(images).astype(np.float32)
        return np.clip(x + rng.normal(0, sigma, x.shape), 0, 255).astype(np.uint8)

    return appliquer


def _gain(facteur):
    def appliquer(images):
        return np.clip(np.asarray(images).astype(np.float32) * facteur, 0, 255).astype(np.uint8)

    return appliquer


PERTURBATIONS = {
    "aucune": None,
    "sombre_x0.5": _gain(0.5),
    "sombre_x0.25": _gain(0.25),
    "surexpose_x1.8": _gain(1.8),
    "bruit_10": _bruit(10),
    "bruit_25": _bruit(25),
    "flou_1": lambda im: _par_image(im, lambda i: i.filter(ImageFilter.GaussianBlur(1))),
    "flou_2": lambda im: _par_image(im, lambda i: i.filter(ImageFilter.GaussianBlur(2))),
    "jpeg_30": lambda im: _par_image(im, _jpeg(30)),
    "jpeg_10": lambda im: _par_image(im, _jpeg(10)),
}


def predictions_natives(modele, images, indices, lot=8):
    modele.eval()
    indices = list(indices)
    for debut in range(0, len(indices), lot):
        idx = indices[debut : debut + lot]
        pred = logits_natifs(modele, normaliser(images[idx])).argmax(1).numpy().astype(np.uint8)
        yield from zip(idx, pred, strict=True)


def voies_verite(natifs, position, indices):
    return {i: voies.ajuster(np.asarray(natifs[position[i]])) for i in indices}


def evaluer_voies(modele, images, indices, verites):
    lignes = []
    for i, pred in predictions_natives(modele, images, indices):
        v = verites[i]
        if not v.complete:
            continue
        p = voies.ajuster(pred)
        e = voies.erreur(p, v)
        lignes.append({"index": i, "detectee": p.complete, **e})
    return resumer_voies(lignes), lignes


def resumer_voies(lignes):
    n = len(lignes)
    sortie = {
        "images_avec_voie": n,
        "taux_detection": float(np.mean([r["detectee"] for r in lignes])),
    }
    for cle in ("gauche", "droite", "decalage"):
        valeurs = np.array([r[cle] for r in lignes if r[cle] is not None], dtype=float)
        sortie[f"{cle}_mediane"] = float(np.median(valeurs)) if valeurs.size else None
        sortie[f"{cle}_moyenne"] = float(valeurs.mean()) if valeurs.size else None
        sortie[f"{cle}_n"] = int(valeurs.size)
    erreurs = np.array(
        [
            max(r["gauche"], r["droite"])
            for r in lignes
            if r["gauche"] is not None and r["droite"] is not None
        ]
    )
    sortie["part_erreur_max_sous_20px"] = float((erreurs < 20).mean()) if erreurs.size else None
    sortie["ic95_mediane_bord"] = _ic_mediane(
        [r[c] for r in lignes for c in ("gauche", "droite") if r[c] is not None]
    )
    return sortie


def _ic_mediane(valeurs, n=1000, graine=0):
    valeurs = np.asarray(valeurs, dtype=float)
    if valeurs.size == 0:
        return None
    rng = np.random.default_rng(graine)
    tirages = [np.median(rng.choice(valeurs, valeurs.size)) for _ in range(n)]
    return intervalle(tirages)
