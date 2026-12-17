import json

import numpy as np
from PIL import Image

from segconduite import application, voies


def test_superposition_et_voie():
    image = np.full((80, 120, 3), 100, dtype=np.uint8)
    classes = np.zeros((40, 60), dtype=np.uint8)
    classes[20:] = 4
    rendu = application.superposer(image, classes, 1.0)
    assert rendu.shape == image.shape
    assert tuple(rendu[-1, 0]) == tuple(application.PALETTE[4].astype(np.uint8))
    assert tuple(application.superposer(image, np.full((40, 60), 2, np.uint8), 1.0)[0, 0]) == (
        100,
        100,
        100,
    )
    voie = voies.Voie(np.array([0.0, 0.0, 20.0]), np.array([0.0, 0.0, 40.0]), 5, 30, 60)
    dessin = application.dessiner_voie(rendu, voie, classes.shape)
    assert dessin.shape == image.shape
    assert not np.array_equal(dessin, rendu)


def test_parts_classes():
    classes = np.array([[0, 0, 1, 4]], dtype=np.uint8)
    parts = application.parts_classes(classes)
    assert abs(sum(parts.values()) - 1) < 1e-9
    assert parts["Route"] == 0.5


def test_charger_exemples(tmp_path):
    (tmp_path / "images").mkdir()
    Image.fromarray(np.zeros((10, 10, 3), dtype=np.uint8)).save(tmp_path / "images" / "a.jpg")
    with open(tmp_path / "exemples.json", "w") as f:
        json.dump({"exemples": [{"fichier": "a.jpg", "luminosite": "jour"}]}, f)
    info = application.charger_exemples(tmp_path)
    assert application.lire_image(info["exemples"][0]["chemin"]).shape == (10, 10, 3)


def test_description_modele():
    texte = application.description_modele({"modele": "unet", "format": "onnx_int8"})
    assert "U-Net" in texte and "int8" in texte


def test_nombre_et_mesure():
    assert application.nombre(12.34) == "12,3"
    durees = iter([5.0, 1.0, 3.0])

    def segmenteur(image):
        return {"classes": image, "durees_ms": {"total": next(durees)}}

    sortie = application.mesurer(segmenteur, np.zeros((2, 2)), passages=3)
    assert sortie["durees_ms"]["total"] == 3.0
