import numpy as np
import pytest
import torch

from segconduite import modeles


@pytest.mark.parametrize("nom", sorted(modeles.ARCHITECTURES))
def test_forme_sortie(nom):
    m = modeles.creer(nom, pretrain=False).eval()
    with torch.inference_mode():
        y = m(torch.zeros(2, 3, 64, 96))
    assert y.shape == (2, modeles.N_CLASSES, 64, 96)


def test_carte_prior():
    masques = np.zeros((4, 6, 8), dtype=np.uint8)
    masques[:, 3:] = 4
    p = modeles.CartePrior(6, 8).ajuster(masques)
    y = p(torch.zeros(1, 3, 6, 8)).argmax(1)[0]
    assert (y[:3] == 0).all() and (y[3:] == 4).all()
