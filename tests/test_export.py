import numpy as np
import torch

from segconduite import export, modeles
from segconduite.entrainement import normaliser
from segconduite.inference import Segmenteur


def test_onnx_float_int8_et_segmenteur(tmp_path):
    torch.manual_seed(0)
    m = modeles.creer("lraspp", pretrain=False).eval()
    chemin = tmp_path / "m.onnx"
    export.exporter_onnx(m, chemin, 64, 96)
    rng = np.random.default_rng(0)
    images = rng.integers(0, 255, (4, 64, 96, 3), dtype=np.uint8)
    onnx_modele = export.ModeleOnnx(chemin, fils=1)
    x = normaliser(images)
    with torch.inference_mode():
        attendu = m(x).numpy()
    assert np.allclose(onnx_modele(x).numpy(), attendu, atol=1e-3)
    chemin_int8 = tmp_path / "m_int8.onnx"
    export.onnx_int8(chemin, chemin_int8, images, lot=2, methode="minmax")
    assert export.taille_mo(chemin_int8) < export.taille_mo(chemin)
    s = Segmenteur(chemin_int8, fils=1)
    assert s.taille == (64, 96)
    sortie = s(rng.integers(0, 255, (120, 160, 3), dtype=np.uint8))
    assert sortie["classes"].shape == (64, 96)
    assert sortie["durees_ms"]["total"] > 0
