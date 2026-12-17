from __future__ import annotations

import numpy as np

from .donnees import IGNORE
from .modeles import N_CLASSES


def confusion(verite, prediction, n=N_CLASSES):
    verite = np.asarray(verite).ravel()
    prediction = np.asarray(prediction).ravel()
    valide = verite != IGNORE
    codes = verite[valide].astype(np.int64) * n + prediction[valide]
    return np.bincount(codes, minlength=n * n).reshape(n, n)


def confusion_par_image(verite, prediction, n=N_CLASSES):
    return np.stack([confusion(v, p, n) for v, p in zip(verite, prediction, strict=True)])


def scores(m):
    m = np.asarray(m, dtype=np.float64)
    tp = np.diag(m)
    union = m.sum(0) + m.sum(1) - tp
    iou = np.where(union > 0, tp / np.maximum(union, 1), np.nan)
    return {
        "iou": iou.tolist(),
        "miou": float(np.nanmean(iou)),
        "precision_pixel": float(tp.sum() / max(m.sum(), 1)),
    }


def miou(m):
    return scores(m)["miou"]


def bootstrap_groupes(confusions, groupes, n=1000, graine=0, fonction=miou):
    confusions = np.asarray(confusions)
    groupes = np.asarray(groupes)
    uniques, inverse = np.unique(groupes, return_inverse=True)
    par_groupe = np.zeros((len(uniques), *confusions.shape[1:]))
    np.add.at(par_groupe, inverse, confusions)
    rng = np.random.default_rng(graine)
    tirages = rng.integers(0, len(uniques), size=(n, len(uniques)))
    valeurs = np.array([fonction(par_groupe[t].sum(0)) for t in tirages])
    return valeurs


def intervalle(valeurs, niveau=0.95):
    a = (1 - niveau) / 2
    return float(np.quantile(valeurs, a)), float(np.quantile(valeurs, 1 - a))


def difference_appariee(conf_a, conf_b, groupes, n=1000, graine=0, fonction=miou):
    conf_a, conf_b = np.asarray(conf_a), np.asarray(conf_b)
    groupes = np.asarray(groupes)
    uniques, inverse = np.unique(groupes, return_inverse=True)
    ga = np.zeros((len(uniques), *conf_a.shape[1:]))
    gb = np.zeros_like(ga)
    np.add.at(ga, inverse, conf_a)
    np.add.at(gb, inverse, conf_b)
    rng = np.random.default_rng(graine)
    tirages = rng.integers(0, len(uniques), size=(n, len(uniques)))
    diff = np.array([fonction(ga[t].sum(0)) - fonction(gb[t].sum(0)) for t in tirages])
    return {
        "difference": float(fonction(ga.sum(0)) - fonction(gb.sum(0))),
        "ic95": intervalle(diff),
        "p_inferieur_zero": float((diff <= 0).mean()),
    }
