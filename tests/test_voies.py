import numpy as np

from segconduite import voies


def _scene(h=200, w=300):
    c = np.full((h, w), 2, dtype=np.uint8)
    c[90:170] = 0
    c[170:] = 4
    for y in range(90, 170):
        t = (y - 90) / 80
        xg = int(140 - 100 * t)
        xd = int(160 + 100 * t)
        c[y, xg : xg + 4] = 1
        c[y, xd : xd + 4] = 1
    return c


def test_ajustement_voie_synthetique():
    v = voies.ajuster(_scene())
    assert v.complete
    assert v.y_bas == 170
    assert abs(v.x("gauche", 169) - 41) < 4
    assert abs(v.x("droite", 169) - 260) < 4
    assert abs(v.decalage()) < 0.05


def test_erreur_nulle_sur_soi_meme():
    v = voies.ajuster(_scene())
    e = voies.erreur(v, v)
    assert e["gauche"] < 1e-6 and e["droite"] < 1e-6 and e["decalage"] < 1e-9


def test_pas_de_voie_sans_marquage():
    c = _scene()
    c[c == 1] = 0
    assert not voies.ajuster(c).complete
