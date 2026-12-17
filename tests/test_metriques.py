import numpy as np
import pytest

from segconduite import metriques
from segconduite.donnees import IGNORE


def test_confusion_ignore():
    verite = np.array([0, 1, 1, IGNORE])
    pred = np.array([0, 1, 0, 3])
    m = metriques.confusion(verite, pred)
    assert m.sum() == 3
    assert m[1, 0] == 1 and m[1, 1] == 1 and m[0, 0] == 1


def test_scores_iou():
    m = np.zeros((5, 5))
    m[0, 0], m[0, 1], m[1, 1] = 3, 1, 2
    s = metriques.scores(m)
    assert s["iou"][0] == pytest.approx(3 / 4)
    assert s["iou"][1] == pytest.approx(2 / 3)
    assert np.isnan(s["iou"][2])
    assert s["miou"] == pytest.approx((3 / 4 + 2 / 3) / 2)


def test_bootstrap_et_difference():
    rng = np.random.default_rng(0)
    conf = rng.integers(1, 50, size=(30, 5, 5))
    groupes = np.repeat(np.arange(10), 3)
    valeurs = metriques.bootstrap_groupes(conf, groupes, n=50)
    assert valeurs.shape == (50,)
    d = metriques.difference_appariee(conf, conf, groupes, n=50)
    assert d["difference"] == 0 and d["ic95"] == (0.0, 0.0)
