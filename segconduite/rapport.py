from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from . import analyses, decoupage, donnees, evaluation, export
from .experiences import EXPERIENCES, TESTS, charger_modele, config
from .inference import Segmenteur
from .metriques import scores

PRINCIPAUX = ("prior", "lraspp", "unet", "deeplabv3plus")
EXPORTES = ("lraspp_basse", "lraspp", "lraspp_haute", "unet", "deeplabv3plus")
ROBUSTESSE = ("lraspp", "unet", "deeplabv3plus")
SEUIL_IPS = 30


def _contexte(travail):
    prep = Path(travail) / "prepare"
    meta = donnees.lire_meta(prep)
    decoupe = decoupage.lire(prep)["vehicules"]
    tous = [i for t in TESTS for i in decoupe[t]]
    natifs, position = evaluation.masques_natifs(
        Path(travail) / "donnees" / "comma10k", prep, meta, tous
    )
    return prep, meta, decoupe, natifs, position


def _ecrire(chemin, contenu):
    with open(chemin, "w") as f:
        json.dump(contenu, f, indent=1, ensure_ascii=False)


def _resultats(travail):
    sortie = {}
    for nom in EXPERIENCES:
        chemin = Path(travail) / "experiences" / nom / "resultats.json"
        if chemin.exists():
            with open(chemin) as f:
                sortie[nom] = json.load(f)
    return sortie


def _confusions(travail, nom, test):
    return np.load(Path(travail) / "experiences" / nom / f"confusions_{test}.npy")


def synthese(travail, rapports, journal=print):
    _, meta, decoupe, _, _ = _contexte(travail)
    resultats = _resultats(travail)
    groupes = [meta[i]["dongle"] for i in decoupe["test_inconnus"]]
    conf = {nom: _confusions(travail, nom, "test_inconnus") for nom in resultats}
    sortie = {"modeles": {}}
    for nom, r in resultats.items():
        sortie["modeles"][nom] = {
            "config": r["config"],
            "parametres": r["parametres"],
            "minutes_entrainement": r["secondes_entrainement"] / 60,
            **{t: r[t] for t in TESTS},
            "historique_val_miou": [h["val_miou"] for h in r["historique"]],
        }
    reseaux = [n for n in PRINCIPAUX if n != "prior" and n in resultats]
    meilleur = max(reseaux, key=lambda n: resultats[n]["test_inconnus"]["miou"])
    sortie["meilleur"] = meilleur
    sortie["comparaisons"] = analyses.comparaisons(
        conf, groupes, meilleur, [n for n in PRINCIPAUX if n != meilleur and n in resultats]
    )
    variantes = [n for n in resultats if n.startswith("lraspp_")]
    sortie["ablations_lraspp"] = analyses.comparaisons(conf, groupes, "lraspp", variantes)
    graines = [
        resultats[n] for n in ("lraspp", "lraspp_graine1", "lraspp_graine2") if n in resultats
    ]
    if len(graines) > 1:
        sortie["graines_lraspp"] = analyses.graines(graines)
    bandes = [analyses.bande(meta[i]) for i in decoupe["test_inconnus"]]
    sortie["luminosite"] = {nom: analyses.par_groupe(conf[nom], bandes) for nom in PRINCIPAUX}
    sortie["connus_inconnus"] = {
        nom: {t: scores(_confusions(travail, nom, t).sum(0)) for t in TESTS} for nom in PRINCIPAUX
    }
    _ecrire(Path(rapports) / "resultats.json", sortie)
    journal("synthèse écrite")
    return sortie


def robustesse(travail, rapports, journal=print):
    prep, meta, decoupe, natifs, position = _contexte(travail)
    torch.set_num_threads(4)
    rng = np.random.default_rng(0)
    idx = sorted(rng.choice(decoupe["test_inconnus"], 400, replace=False).tolist())
    sortie = {}
    for nom in ROBUSTESSE:
        modele = charger_modele(nom, travail)
        images, _ = donnees.charger(prep, config(nom)["resolution"])
        sortie[nom] = {}
        for pert, fonction in analyses.PERTURBATIONS.items():
            conf = evaluation.evaluer_natif(
                modele, images, idx, natifs, position, transformation=fonction
            )
            sortie[nom][pert] = scores(conf.sum(0))
            journal(f"robustesse {nom} {pert} mIoU {100 * sortie[nom][pert]['miou']:.2f}")
    _ecrire(Path(rapports) / "robustesse.json", {"images": len(idx), "resultats": sortie})
    return sortie


def evaluer_voies(travail, rapports, journal=print):
    prep, meta, decoupe, natifs, position = _contexte(travail)
    torch.set_num_threads(4)
    idx = decoupe["test_inconnus"]
    verites = analyses.voies_verite(natifs, position, idx)
    sortie = {
        "images_test": len(idx),
        "images_avec_voie": sum(v.complete for v in verites.values()),
    }
    details = {}
    for nom in PRINCIPAUX:
        modele = charger_modele(nom, travail)
        images, _ = donnees.charger(prep, config(nom)["resolution"])
        resume, lignes = analyses.evaluer_voies(modele, images, idx, verites)
        sortie[nom] = resume
        details[nom] = lignes
        journal(f"voies {nom} détection {100 * resume['taux_detection']:.1f} %")
    _ecrire(Path(rapports) / "voies.json", sortie)
    _ecrire(Path(travail) / "voies_details.json", details)
    return sortie


def exporter(travail, rapports, journal=print):
    prep, meta, decoupe, natifs, position = _contexte(travail)
    dossier = Path(travail) / "export"
    dossier.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    calib_idx = np.sort(rng.choice(decoupe["entrainement"], 64, replace=False))
    test = decoupe["test_inconnus"]
    lignes = []
    for nom in EXPORTES:
        torch.set_num_threads(4)
        modele = charger_modele(nom, travail)
        h, w = donnees.RESOLUTIONS[config(nom)["resolution"]]
        images, _ = donnees.charger(prep, config(nom)["resolution"])
        f32 = dossier / f"{nom}.onnx"
        i8 = dossier / f"{nom}_int8.onnx"
        export.exporter_onnx(modele, f32, h, w)
        export.onnx_int8(f32, i8, images[calib_idx])
        reference = None
        for format_, chemin in (("pytorch", None), ("onnx_float32", f32), ("onnx_int8", i8)):
            torch.set_num_threads(4)
            if chemin is None:
                evalue = modele
                lat = {f: export.latence_torch(modele, h, w, f) for f in (1, 4)}
                taille = sum(p.numel() * 4 for p in modele.parameters()) / 1e6
            else:
                evalue = export.ModeleOnnx(chemin, 4)
                lat = {f: export.latence_onnx(chemin, h, w, f) for f in (1, 4)}
                taille = export.taille_mo(chemin)
            torch.set_num_threads(4)
            conf = evaluation.evaluer_natif(evalue, images, test, natifs, position)
            s = scores(conf.sum(0))
            if reference is None:
                reference = s["miou"]
            lignes.append(
                {
                    "modele": nom,
                    "resolution": [h, w],
                    "format": format_,
                    "taille_mo": taille,
                    "latence_ms_1_fil": lat[1],
                    "latence_ms_4_fils": lat[4],
                    "ips_4_fils": 1000 / lat[4],
                    "miou": s["miou"],
                    "iou": s["iou"],
                    "ecart_miou": s["miou"] - reference,
                }
            )
            journal(
                f"export {nom} {format_} {taille:.1f} Mo, {lat[1]:.1f} / {lat[4]:.1f} ms, "
                f"mIoU {100 * s['miou']:.2f}"
            )
    images_chaine = _images_chaine(travail)
    choix = choisir_demo(dossier, lignes, images_chaine, journal)
    sortie = {
        "lignes": lignes,
        "demo": choix,
        "calibrations": calibrations(travail, dossier, choix["modele"], journal),
        "chaine": chaine_complete(dossier, choix["modele"], images_chaine),
    }
    _ecrire(Path(rapports) / "export.json", sortie)
    return sortie


def _fichier(nom, format_):
    return f"{nom}_int8.onnx" if format_ == "onnx_int8" else f"{nom}.onnx"


def _images_chaine(travail, n=100):
    prep, meta, decoupe, _, _ = _contexte(travail)
    source = Path(travail) / "donnees" / "comma10k" / "imgs"
    return [donnees.lire_image(source / meta[i]["nom"]) for i in decoupe["test_inconnus"][:n]]


def _mesurer_chaine(chemin, images, fils):
    segmenteur = Segmenteur(chemin, fils)
    for image in images[:5]:
        segmenteur(image)
    durees = [segmenteur(image)["durees_ms"] for image in images]
    med = {k: float(np.median([d[k] for d in durees])) for k in durees[0]}
    med["ips"] = 1000 / med["total"]
    return med


def choisir_demo(dossier, lignes, images, journal=print):
    candidats = sorted(
        (ligne for ligne in lignes if ligne["format"] != "pytorch"),
        key=lambda ligne: -ligne["miou"],
    )
    essais = []
    for ligne in candidats:
        fichier = _fichier(ligne["modele"], ligne["format"])
        med = _mesurer_chaine(Path(dossier) / fichier, images[:40], 4)
        essais.append({"modele": ligne["modele"], "format": ligne["format"], "ips": med["ips"]})
        journal(f"chaîne {fichier} {med['ips']:.1f} images/s")
        if med["ips"] >= SEUIL_IPS:
            return {
                "modele": ligne["modele"],
                "format": ligne["format"],
                "fichier": fichier,
                "seuil_ips": SEUIL_IPS,
                "essais": essais,
            }
    raise RuntimeError("aucun modèle exporté ne tient le seuil de vitesse")


VARIANTES_INT8 = {
    "minmax": ("minmax", True),
    "entropie": ("entropie", True),
    "percentile_99.99_par_tenseur": ("percentile", False),
    "percentile_99.999": ("percentile_99.999", True),
    "percentile_99.99": ("percentile", True),
}


def calibrations(travail, dossier, nom_modele, journal=print):
    prep, meta, decoupe, natifs, position = _contexte(travail)
    rng = np.random.default_rng(0)
    calib_idx = np.sort(rng.choice(decoupe["entrainement"], 64, replace=False))
    images, _ = donnees.charger(prep, config(nom_modele)["resolution"])
    sortie = {}
    for nom, (methode, par_canal) in VARIANTES_INT8.items():
        chemin = dossier / f"{nom_modele}_int8_{nom}.onnx"
        export.onnx_int8(
            dossier / f"{nom_modele}.onnx",
            chemin,
            images[calib_idx],
            methode=methode,
            par_canal=par_canal,
        )
        torch.set_num_threads(4)
        conf = evaluation.evaluer_natif(
            export.ModeleOnnx(chemin, 4), images, decoupe["test_inconnus"], natifs, position
        )
        sortie[nom] = scores(conf.sum(0))
        journal(f"calibration {nom} mIoU {100 * sortie[nom]['miou']:.2f}")
    return sortie


def chaine_complete(dossier, nom_modele, images):
    sortie = {}
    for format_ in ("onnx_float32", "onnx_int8"):
        for fils in (1, 4):
            chemin = Path(dossier) / _fichier(nom_modele, format_)
            sortie[f"{format_}_{fils}_fils"] = _mesurer_chaine(chemin, images, fils)
    return sortie


def preparer_demo(travail, rapports, demo, n_exemples=12):
    prep, meta, decoupe, _, _ = _contexte(travail)
    choix = json.loads((Path(rapports) / "export.json").read_text())["demo"]
    demo = Path(demo)
    (demo / "images").mkdir(parents=True, exist_ok=True)
    nom_fichier = choix["fichier"]
    shutil.copy(Path(travail) / "export" / nom_fichier, demo / "modele.onnx")
    rng = np.random.default_rng(3)
    par_bande = {}
    for i in decoupe["test_inconnus"]:
        par_bande.setdefault(analyses.bande(meta[i]), []).append(i)
    choisis = []
    quotas = {"jour": n_exemples - 4, "crepuscule": 2, "nuit": 2}
    for b, k in quotas.items():
        choisis += rng.choice(par_bande[b], k, replace=False).tolist()
    source = Path(travail) / "donnees" / "comma10k" / "imgs"
    liste = []
    rang = {"jour": 0, "crepuscule": 1, "nuit": 2}
    choisis.sort(key=lambda i: (rang[analyses.bande(meta[i])], i))
    for k, i in enumerate(choisis):
        image = Image.fromarray(donnees.lire_image(source / meta[i]["nom"]))
        nom = f"exemple_{k:02d}.jpg"
        image.save(demo / "images" / nom, quality=90)
        liste.append(
            {"fichier": nom, "source": meta[i]["nom"], "luminosite": analyses.bande(meta[i])}
        )
    _ecrire(
        demo / "exemples.json",
        {"modele": choix["modele"], "format": choix["format"], "exemples": liste},
    )
