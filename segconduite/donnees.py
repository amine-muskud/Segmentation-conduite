from __future__ import annotations

import csv
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from PIL import Image

CLASSES = ["route", "marquage", "non_roulable", "mobile", "ma_voiture"]
NOMS = ["Route", "Marquage au sol", "Non roulable", "Objet mobile", "Mon véhicule"]
COULEURS = np.array(
    [
        [0x40, 0x20, 0x20],
        [0xFF, 0x00, 0x00],
        [0x80, 0x80, 0x60],
        [0x00, 0xFF, 0x66],
        [0xCC, 0x00, 0xFF],
    ],
    dtype=np.uint8,
)
AFFICHAGE = ["#257de0", "#f2a600", None, "#ec4647", "#00b894"]
IGNORE = 255
TAILLE_NATIVE = (874, 1164)
RESOLUTIONS = {"basse": (144, 192), "moyenne": (192, 256), "haute": (288, 384)}

_CLES = (
    (COULEURS[:, 0].astype(np.int32) << 16)
    | (COULEURS[:, 1].astype(np.int32) << 8)
    | COULEURS[:, 2]
)


def couleurs_vers_indices(rgb):
    rgb = np.asarray(rgb)
    cle = (rgb[..., 0].astype(np.int32) << 16) | (rgb[..., 1].astype(np.int32) << 8) | rgb[..., 2]
    sortie = np.full(cle.shape, IGNORE, dtype=np.uint8)
    for i, c in enumerate(_CLES):
        sortie[cle == c] = i
    return sortie


def indices_vers_couleurs(indices):
    palette = np.zeros((256, 3), dtype=np.uint8)
    palette[: len(COULEURS)] = COULEURS
    return palette[np.asarray(indices)]


def lire_image(chemin):
    with Image.open(chemin) as im:
        return np.asarray(im.convert("RGB"))


def lire_masque(chemin):
    with Image.open(chemin) as im:
        return couleurs_vers_indices(np.asarray(im.convert("RGB")))


def reduire_masque(masque, taille):
    h, w = taille
    votes = np.stack(
        [
            np.asarray(
                Image.fromarray((masque == c).astype(np.uint8) * 255).resize((w, h), Image.BOX)
            )
            for c in range(len(CLASSES) + 1)
        ]
    )
    votes[-1] = np.asarray(
        Image.fromarray((masque == IGNORE).astype(np.uint8) * 255).resize((w, h), Image.BOX)
    )
    choix = votes.argmax(axis=0).astype(np.uint8)
    choix[choix == len(CLASSES)] = IGNORE
    return choix


def reduire_image(image, taille):
    h, w = taille
    return np.asarray(Image.fromarray(image).resize((w, h), Image.BILINEAR))


def decrire(nom):
    base = nom[: -len(".png")]
    morceaux = base.split("_")
    if len(morceaux) < 5:
        return {"nom": nom, "dongle": "", "date": "", "trajet": "", "segment": -1, "officiel": ""}
    dongle, date, segment = morceaux[1], morceaux[2], morceaux[3]
    return {
        "nom": nom,
        "dongle": dongle,
        "date": date,
        "trajet": f"{dongle}_{date}",
        "segment": int(segment) if segment.isdigit() else -1,
        "officiel": "validation" if base.endswith("9") else "entrainement",
    }


def _traiter(args):
    chemin_image, chemin_masque, resolutions = args
    image = lire_image(chemin_image)
    masque = lire_masque(chemin_masque)
    if image.shape[:2] != masque.shape:
        raise ValueError(f"tailles différentes pour {chemin_image.name}")
    gris = image.astype(np.float32) @ np.array([0.299, 0.587, 0.114], dtype=np.float32)
    h = gris.shape[0]
    sorties = {
        nom: (reduire_image(image, t), reduire_masque(masque, t)) for nom, t in resolutions.items()
    }
    stats = {
        "luminance": float(gris.mean()),
        "luminance_haut": float(gris[: h // 3].mean()),
        "inconnu": float((masque == IGNORE).mean()),
        "hauteur": image.shape[0],
        "largeur": image.shape[1],
    }
    return sorties, stats


def chemins(source):
    source = Path(source)
    noms = sorted(p.name for p in (source / "imgs").glob("*.png"))
    manquants = [n for n in noms if not (source / "masks" / n).exists()]
    if manquants:
        raise FileNotFoundError(f"{len(manquants)} masques manquants")
    return noms


def preparer(source, sortie, resolutions=None, processus=4):
    source, sortie = Path(source), Path(sortie)
    resolutions = resolutions or RESOLUTIONS
    sortie.mkdir(parents=True, exist_ok=True)
    noms = chemins(source)
    n = len(noms)
    tableaux = {}
    for nom, (h, w) in resolutions.items():
        tableaux[nom] = (
            np.lib.format.open_memmap(sortie / f"images_{nom}.npy", "w+", np.uint8, (n, h, w, 3)),
            np.lib.format.open_memmap(sortie / f"masques_{nom}.npy", "w+", np.uint8, (n, h, w)),
        )
    taches = [(source / "imgs" / nm, source / "masks" / nm, resolutions) for nm in noms]
    lignes = []
    with Pool(processus) as pool:
        for i, (sorties, stats) in enumerate(pool.imap(_traiter, taches, chunksize=8)):
            for nom, (image, masque) in sorties.items():
                tableaux[nom][0][i] = image
                tableaux[nom][1][i] = masque
            lignes.append({"index": i, **decrire(noms[i]), **stats})
    for images, masques in tableaux.values():
        images.flush()
        masques.flush()
    with open(sortie / "meta.csv", "w", newline="") as f:
        ecrivain = csv.DictWriter(f, fieldnames=list(lignes[0]))
        ecrivain.writeheader()
        ecrivain.writerows(lignes)
    return sortie


def lire_meta(dossier):
    with open(Path(dossier) / "meta.csv", newline="") as f:
        lignes = list(csv.DictReader(f))
    for ligne in lignes:
        ligne["index"] = int(ligne["index"])
        ligne["segment"] = int(ligne["segment"])
        for cle in ("luminance", "luminance_haut", "inconnu"):
            ligne[cle] = float(ligne[cle])
    return lignes


def charger(dossier, resolution="moyenne"):
    dossier = Path(dossier)
    images = np.load(dossier / f"images_{resolution}.npy", mmap_mode="r")
    masques = np.load(dossier / f"masques_{resolution}.npy", mmap_mode="r")
    return images, masques
