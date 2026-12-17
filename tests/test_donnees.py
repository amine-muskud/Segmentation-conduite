import numpy as np

from segconduite import donnees


def test_conversion_couleurs_aller_retour():
    indices = np.array([[0, 1, 2], [3, 4, 0]], dtype=np.uint8)
    rgb = donnees.indices_vers_couleurs(indices)
    assert np.array_equal(donnees.couleurs_vers_indices(rgb), indices)


def test_couleur_inconnue_ignoree():
    rgb = np.zeros((2, 2, 3), dtype=np.uint8)
    rgb[0, 0] = donnees.COULEURS[1]
    sortie = donnees.couleurs_vers_indices(rgb)
    assert sortie[0, 0] == 1
    assert (sortie.ravel()[1:] == donnees.IGNORE).all()


def test_reduction_masque_vote_majoritaire():
    masque = np.zeros((8, 8), dtype=np.uint8)
    masque[:, 4:] = 2
    masque[0:3, 0:4] = 1
    reduit = donnees.reduire_masque(masque, (2, 2))
    assert reduit.tolist() == [[1, 2], [0, 2]]


def test_description_nom():
    d = donnees.decrire("0001_a23b0de0bc12dcba_2018-06-24--00-29-19_17_79.png")
    assert d["dongle"] == "a23b0de0bc12dcba"
    assert d["trajet"] == "a23b0de0bc12dcba_2018-06-24--00-29-19"
    assert d["segment"] == 17
    assert d["officiel"] == "validation"
