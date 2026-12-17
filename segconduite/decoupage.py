from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import numpy as np

GRAINE = 0


def par_vehicule(meta, part_test=0.1, part_validation=0.1, graine=GRAINE):
    rng = np.random.default_rng(graine)
    taille = Counter(m["dongle"] for m in meta)
    dongles = sorted(taille)
    rng.shuffle(dongles)
    n = len(meta)
    groupes = {"test_inconnus": set(), "validation": set()}
    cible = {"test_inconnus": part_test * n, "validation": part_validation * n}
    restants = []
    compte = dict.fromkeys(groupes, 0)
    for d in dongles:
        for g in groupes:
            if compte[g] < cible[g]:
                groupes[g].add(d)
                compte[g] += taille[d]
                break
        else:
            restants.append(d)
    connus = set(restants)
    decoupe = {"entrainement": [], "validation": [], "test_inconnus": [], "test_connus": []}
    for m in meta:
        if m["dongle"] in groupes["test_inconnus"]:
            decoupe["test_inconnus"].append(m["index"])
        elif m["dongle"] in groupes["validation"]:
            decoupe["validation"].append(m["index"])
        elif m["officiel"] == "validation":
            decoupe["test_connus"].append(m["index"])
        else:
            decoupe["entrainement"].append(m["index"])
    par_index = {m["index"]: m for m in meta}
    vus = {par_index[i]["dongle"] for i in decoupe["entrainement"]}
    orphelins = [i for i in decoupe["test_connus"] if par_index[i]["dongle"] not in vus]
    decoupe["entrainement"] += orphelins
    decoupe["test_connus"] = [i for i in decoupe["test_connus"] if i not in set(orphelins)]
    assert connus.isdisjoint(groupes["test_inconnus"]) and connus.isdisjoint(groupes["validation"])
    return {k: sorted(v) for k, v in decoupe.items()}


def officiel(meta, part_validation=0.1, graine=GRAINE):
    rng = np.random.default_rng(graine)
    test = [m["index"] for m in meta if m["officiel"] == "validation"]
    reste = np.array([m["index"] for m in meta if m["officiel"] != "validation"])
    rng.shuffle(reste)
    k = int(round(part_validation * len(reste)))
    return {
        "entrainement": sorted(reste[k:].tolist()),
        "validation": sorted(reste[:k].tolist()),
        "test": sorted(test),
    }


def fuite(meta, decoupe, apprentissage="entrainement", evaluation="test"):
    par_index = {m["index"]: m for m in meta}
    vus = {cle: {par_index[i][cle] for i in decoupe[apprentissage]} for cle in ("dongle", "trajet")}
    test = [par_index[i] for i in decoupe[evaluation]]
    return {
        "images_test": len(test),
        "part_vehicule_vu": float(np.mean([t["dongle"] in vus["dongle"] for t in test])),
        "part_trajet_vu": float(np.mean([t["trajet"] in vus["trajet"] for t in test])),
    }


def resume(meta, decoupe):
    par_index = {m["index"]: m for m in meta}
    return {
        k: {"images": len(v), "vehicules": len({par_index[i]["dongle"] for i in v})}
        for k, v in decoupe.items()
    }


def ecrire(meta, dossier):
    dossier = Path(dossier)
    decoupes = {"vehicules": par_vehicule(meta), "officiel": officiel(meta)}
    rapport = {
        "vehicules": resume(meta, decoupes["vehicules"]),
        "officiel": resume(meta, decoupes["officiel"]),
        "fuite_officiel": fuite(meta, decoupes["officiel"]),
        "fuite_vehicules_connus": fuite(meta, decoupes["vehicules"], evaluation="test_connus"),
        "fuite_vehicules_inconnus": fuite(meta, decoupes["vehicules"], evaluation="test_inconnus"),
    }
    with open(dossier / "decoupes.json", "w") as f:
        json.dump(decoupes, f)
    return decoupes, rapport


def lire(dossier):
    with open(Path(dossier) / "decoupes.json") as f:
        return json.load(f)
