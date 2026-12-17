from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import torch

from . import decoupage, donnees, evaluation, modeles
from .entrainement import entrainer
from .metriques import bootstrap_groupes, intervalle, scores

BASE = {
    "architecture": "lraspp",
    "resolution": "moyenne",
    "perte": "ce_dice",
    "pretrain": True,
    "graine": 0,
    "epoques": 10,
}

EXPERIENCES = {
    "prior": {"architecture": "prior"},
    "lraspp": {},
    "unet": {"architecture": "unet"},
    "deeplabv3plus": {"architecture": "deeplabv3plus"},
    "lraspp_basse": {"resolution": "basse"},
    "lraspp_haute": {"resolution": "haute"},
    "lraspp_ce": {"perte": "ce"},
    "lraspp_sans_pretrain": {"pretrain": False},
    "lraspp_graine1": {"graine": 1},
    "lraspp_graine2": {"graine": 2},
}

TESTS = ("test_inconnus", "test_connus")


def config(nom):
    return {**BASE, **EXPERIENCES[nom]}


def charger_modele(nom, dossier_travail):
    c = config(nom)
    chemin = Path(dossier_travail) / "experiences" / nom / "modele.pt"
    if c["architecture"] == "prior":
        h, w = donnees.RESOLUTIONS[c["resolution"]]
        modele = modeles.CartePrior(h, w)
    else:
        modele = modeles.creer(c["architecture"], pretrain=False)
    modele.load_state_dict(torch.load(chemin, weights_only=True))
    return modele.eval()


def lancer(nom, dossier_travail, journal=print):
    dossier_travail = Path(dossier_travail)
    prep = dossier_travail / "prepare"
    sortie = dossier_travail / "experiences" / nom
    if (sortie / "resultats.json").exists():
        journal(f"{nom} déjà fait")
        return
    c = config(nom)
    meta = donnees.lire_meta(prep)
    decoupe = decoupage.lire(prep)["vehicules"]
    images, masques = donnees.charger(prep, c["resolution"])
    debut = time.time()
    if c["architecture"] == "prior":
        sortie.mkdir(parents=True, exist_ok=True)
        idx = np.asarray(decoupe["entrainement"])
        modele = modeles.CartePrior(*masques.shape[1:]).ajuster(masques[idx])
        torch.save(modele.state_dict(), sortie / "modele.pt")
        historique = []
    else:
        modele, historique = entrainer(
            c["architecture"],
            images,
            masques,
            decoupe["entrainement"],
            decoupe["validation"],
            sortie,
            epoques=c["epoques"],
            nom_perte=c["perte"],
            pretrain=c["pretrain"],
            graine=c["graine"],
            journal=journal,
        )
    duree = time.time() - debut
    tous = [i for t in TESTS for i in decoupe[t]]
    natifs, position = evaluation.masques_natifs(
        dossier_travail / "donnees" / "comma10k", prep, meta, tous
    )
    torch.set_num_threads(4)
    resultats = {
        "config": c,
        "secondes_entrainement": duree,
        "parametres": modeles.nombre_parametres(modele),
        "historique": historique,
    }
    for t in TESTS:
        conf = evaluation.evaluer_natif(modele, images, decoupe[t], natifs, position)
        np.save(sortie / f"confusions_{t}.npy", conf)
        groupes = [meta[i]["dongle"] for i in decoupe[t]]
        tirages = bootstrap_groupes(conf, groupes, n=1000)
        resultats[t] = {**scores(conf.sum(0)), "miou_ic95": intervalle(tirages)}
        journal(f"{nom} {t} mIoU {100 * resultats[t]['miou']:.2f}")
    with open(sortie / "resultats.json", "w") as f:
        json.dump(resultats, f, indent=1)


def file(noms, dossier_travail, journal=print):
    for nom in noms:
        lancer(nom, dossier_travail, journal)
