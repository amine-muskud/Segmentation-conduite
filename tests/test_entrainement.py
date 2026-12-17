import numpy as np
import torch

from segconduite import entrainement


def test_augmentation_formes_et_classes():
    rng = np.random.default_rng(0)
    images = rng.integers(0, 255, (4, 48, 64, 3), dtype=np.uint8)
    masques = rng.integers(0, 5, (4, 48, 64), dtype=np.uint8)
    x, y = entrainement.augmenter(images, masques, rng)
    assert x.shape == (4, 3, 48, 64) and y.shape == (4, 48, 64)
    assert set(torch.unique(y).tolist()) <= set(range(5))


def test_perte_decroit_sur_un_lot():
    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    images = rng.integers(0, 255, (4, 32, 48, 3), dtype=np.uint8)
    masques = np.zeros((4, 32, 48), dtype=np.uint8)
    masques[:, 16:] = 4
    m = entrainement.modeles.creer("unet", pretrain=False)
    optim = torch.optim.Adam(m.parameters(), 1e-2)
    x = entrainement.normaliser(images)
    y = torch.from_numpy(masques).long()
    pertes = []
    for _ in range(15):
        v = entrainement.perte(m(x), y)
        optim.zero_grad()
        v.backward()
        optim.step()
        pertes.append(v.item())
    assert pertes[-1] < pertes[0]
