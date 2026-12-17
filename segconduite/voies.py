from __future__ import annotations

from dataclasses import dataclass

import numpy as np

ROUTE, MARQUAGE, MA_VOITURE = 0, 1, 4


@dataclass
class Voie:
    gauche: np.ndarray | None
    droite: np.ndarray | None
    y_haut: int
    y_bas: int
    largeur_image: int

    def x(self, cote, y):
        poly = getattr(self, cote)
        return None if poly is None else np.polyval(poly, y)

    @property
    def complete(self):
        return self.gauche is not None and self.droite is not None

    def decalage(self):
        if not self.complete:
            return None
        xg, xd = self.x("gauche", self.y_bas), self.x("droite", self.y_bas)
        if xd <= xg:
            return None
        return float((self.largeur_image / 2 - (xg + xd) / 2) / (xd - xg))


def bas_utile(classes, part_centre=0.2):
    h, w = classes.shape
    centre = classes[:, int(w * (0.5 - part_centre / 2)) : int(w * (0.5 + part_centre / 2))]
    capot = (centre == MA_VOITURE).mean(axis=1) > 0.5
    y = h
    while y > 0 and capot[y - 1]:
        y -= 1
    return y


def horizon(classes, part_min=0.05, marge=0.04, bornes=(0.3, 0.6)):
    h = classes.shape[0]
    route = (classes == ROUTE).mean(axis=1) >= part_min
    lignes = np.nonzero(route)[0]
    y = lignes[0] if lignes.size else int(h * 0.5)
    return int(np.clip(y + marge * h, bornes[0] * h, bornes[1] * h))


def _depart(histogramme, x0, cote, seuil=0.3):
    if cote == "gauche":
        zone = histogramme[:x0]
        decalage = 0
    else:
        zone = histogramme[x0:]
        decalage = x0
    if zone.size == 0 or zone.max() <= 0:
        return None
    pics = [
        i
        for i in range(1, len(zone) - 1)
        if zone[i] >= zone[i - 1] and zone[i] >= zone[i + 1] and zone[i] >= seuil * zone.max()
    ]
    if not pics:
        return None
    return decalage + (max(pics) if cote == "gauche" else min(pics))


def ajuster(
    classes,
    n_fenetres=24,
    marge_relative=0.06,
    min_pixels=10,
    min_total=150,
    min_etendue=0.3,
):
    h, w = classes.shape
    echelle = h * w / (874 * 1164)
    min_pixels = max(3, int(min_pixels * echelle))
    min_total = max(15, int(min_total * echelle))
    y_bas = bas_utile(classes)
    y_haut = horizon(classes)
    if y_bas - y_haut < 0.05 * h:
        return Voie(None, None, y_haut, y_bas, w)
    marque = classes[y_haut:y_bas] == MARQUAGE
    ys, xs = np.nonzero(marque)
    ys = ys + y_haut
    hauteur = y_bas - y_haut
    bande = ys >= y_bas - hauteur // 3
    histogramme = np.bincount(xs[bande], minlength=w).astype(float)
    noyau = np.ones(max(3, w // 80)) / max(3, w // 80)
    histogramme = np.convolve(histogramme, noyau, mode="same")
    marge = int(w * marge_relative)
    x0 = w // 2
    polys = {}
    for cote in ("gauche", "droite"):
        xc = _depart(histogramme, x0, cote)
        polys[cote] = None
        if xc is None:
            continue
        garde = np.zeros(len(xs), dtype=bool)
        pas = 0.0
        bornes = np.linspace(y_bas, y_haut, n_fenetres + 1).astype(int)
        for b, t in zip(bornes[:-1], bornes[1:], strict=True):
            dedans = (ys < b) & (ys >= t) & (np.abs(xs - xc) <= marge)
            if dedans.sum() >= min_pixels:
                nouveau = xs[dedans].mean()
                pas = nouveau - xc
                xc = nouveau
                garde |= dedans
            else:
                xc += pas
        if garde.sum() < min_total:
            continue
        etendue = ys[garde].max() - ys[garde].min()
        if etendue < min_etendue * hauteur:
            continue
        polys[cote] = np.polyfit(ys[garde], xs[garde], 2)
    return Voie(polys["gauche"], polys["droite"], y_haut, y_bas, w)


def erreur(pred, verite, n_lignes=20):
    sortie = {}
    ys = np.linspace(verite.y_haut, verite.y_bas - 1, n_lignes)
    for cote in ("gauche", "droite"):
        xv = verite.x(cote, ys)
        if xv is None:
            sortie[cote] = None
            continue
        xp = pred.x(cote, ys)
        sortie[cote] = None if xp is None else float(np.abs(xp - xv).mean())
    dv, dp = verite.decalage(), pred.decalage()
    sortie["decalage"] = None if dv is None or dp is None else abs(dp - dv)
    return sortie
