from __future__ import annotations

import json
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from .donnees import TAILLE_NATIVE, lire_masque, reduire_masque
from .entrainement import normaliser
from .metriques import confusion


def _masque_natif(chemin):
    masque = lire_masque(chemin)
    if masque.shape != TAILLE_NATIVE:
        masque = reduire_masque(masque, TAILLE_NATIVE)
    return masque


def masques_natifs(source, dossier, meta, indices, processus=4):
    dossier = Path(dossier)
    chemin, chemin_index = dossier / "masques_natifs.npy", dossier / "masques_natifs.json"
    indices = sorted(set(int(i) for i in indices))
    if chemin.exists() and chemin_index.exists():
        with open(chemin_index) as f:
            position = {int(k): v for k, v in json.load(f).items()}
        if all(i in position for i in indices):
            return np.load(chemin, mmap_mode="r"), position
    noms = [Path(source) / "masks" / meta[i]["nom"] for i in indices]
    tableau = np.lib.format.open_memmap(chemin, "w+", np.uint8, (len(indices), *TAILLE_NATIVE))
    with Pool(processus) as pool:
        for k, masque in enumerate(pool.imap(_masque_natif, noms, chunksize=8)):
            tableau[k] = masque
    tableau.flush()
    position = {i: k for k, i in enumerate(indices)}
    with open(chemin_index, "w") as f:
        json.dump(position, f)
    return np.load(chemin, mmap_mode="r"), position


@torch.inference_mode()
def logits_natifs(modele, x):
    sortie = modele(x).contiguous(memory_format=torch.channels_last)
    sortie = F.interpolate(sortie, size=TAILLE_NATIVE, mode="bilinear", align_corners=False)
    return sortie.contiguous(memory_format=torch.channels_last)


@torch.inference_mode()
def evaluer_natif(modele, images, indices, natifs, position, lot=8, transformation=None):
    modele.eval()
    confusions = []
    indices = list(indices)
    for debut in range(0, len(indices), lot):
        idx = indices[debut : debut + lot]
        lot_images = np.asarray(images[np.sort(idx)])
        ordre = np.argsort(np.argsort(idx))
        lot_images = lot_images[ordre]
        if transformation is not None:
            lot_images = transformation(lot_images)
        pred = logits_natifs(modele, normaliser(lot_images)).argmax(1).numpy()
        for i, p in zip(idx, pred, strict=True):
            confusions.append(confusion(natifs[position[i]], p))
    return np.stack(confusions)
