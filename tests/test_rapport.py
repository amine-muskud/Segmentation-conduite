import pytest

from segconduite import rapport


def _ligne(modele, format_, miou):
    return {"modele": modele, "format": format_, "miou": miou}


def test_choix_du_modele_de_demo(monkeypatch, tmp_path):
    vitesses = {"deeplabv3plus.onnx": 22.0, "unet_int8.onnx": 41.0, "lraspp_int8.onnx": 70.0}
    monkeypatch.setattr(
        rapport, "_mesurer_chaine", lambda chemin, images, fils: {"ips": vitesses[chemin.name]}
    )
    lignes = [
        _ligne("deeplabv3plus", "pytorch", 0.83),
        _ligne("deeplabv3plus", "onnx_float32", 0.82),
        _ligne("unet", "onnx_int8", 0.80),
        _ligne("lraspp", "onnx_int8", 0.75),
    ]
    choix = rapport.choisir_demo(tmp_path, lignes, [None] * 5)
    assert (choix["modele"], choix["format"], choix["fichier"]) == (
        "unet",
        "onnx_int8",
        "unet_int8.onnx",
    )
    assert [e["modele"] for e in choix["essais"]] == ["deeplabv3plus", "unet"]


def test_choix_impossible(monkeypatch, tmp_path):
    monkeypatch.setattr(rapport, "_mesurer_chaine", lambda chemin, images, fils: {"ips": 5.0})
    with pytest.raises(RuntimeError):
        rapport.choisir_demo(tmp_path, [_ligne("unet", "onnx_int8", 0.8)], [None])
