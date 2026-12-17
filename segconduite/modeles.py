from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torchvision.models import ResNet18_Weights, resnet18
from torchvision.models.segmentation import (
    LRASPP_MobileNet_V3_Large_Weights,
    lraspp_mobilenet_v3_large,
)

N_CLASSES = 5


def _bloc(entree, sortie):
    return nn.Sequential(
        nn.Conv2d(entree, sortie, 3, padding=1, bias=False),
        nn.BatchNorm2d(sortie),
        nn.ReLU(inplace=True),
    )


class LRASPP(nn.Module):
    def __init__(self, pretrain=True):
        super().__init__()
        if pretrain:
            self.reseau = lraspp_mobilenet_v3_large(
                weights=LRASPP_MobileNet_V3_Large_Weights.COCO_WITH_VOC_LABELS_V1
            )
        else:
            self.reseau = lraspp_mobilenet_v3_large(weights=None, weights_backbone=None)
        tete = self.reseau.classifier
        tete.low_classifier = nn.Conv2d(tete.low_classifier.in_channels, N_CLASSES, 1)
        tete.high_classifier = nn.Conv2d(tete.high_classifier.in_channels, N_CLASSES, 1)

    def forward(self, x):
        return self.reseau(x)["out"]


class _EncodeurResNet18(nn.Module):
    def __init__(self, pretrain=True, dilater=False):
        super().__init__()
        r = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1 if pretrain else None)
        self.entree = nn.Sequential(r.conv1, r.bn1, r.relu)
        self.pool = r.maxpool
        self.couches = nn.ModuleList([r.layer1, r.layer2, r.layer3, r.layer4])
        if dilater:
            for m in r.layer4.modules():
                if isinstance(m, nn.Conv2d):
                    m.stride = (1, 1)
                    if m.kernel_size == (3, 3):
                        m.dilation = (2, 2)
                        m.padding = (2, 2)

    def forward(self, x):
        sorties = [self.entree(x)]
        x = self.pool(sorties[0])
        for couche in self.couches:
            x = couche(x)
            sorties.append(x)
        return sorties


class UNetResNet18(nn.Module):
    def __init__(self, pretrain=True, canaux=(256, 128, 64, 32, 16)):
        super().__init__()
        self.encodeur = _EncodeurResNet18(pretrain)
        sauts = (256, 128, 64, 64, 0)
        entree = 512
        self.decodeur = nn.ModuleList()
        for saut, sortie in zip(sauts, canaux, strict=True):
            self.decodeur.append(nn.Sequential(_bloc(entree + saut, sortie), _bloc(sortie, sortie)))
            entree = sortie
        self.tete = nn.Conv2d(canaux[-1], N_CLASSES, 3, padding=1)

    def forward(self, x):
        c0, c1, c2, c3, c4 = self.encodeur(x)
        y = c4
        for bloc, saut in zip(self.decodeur, (c3, c2, c1, c0, None), strict=True):
            taille = x.shape[-2:] if saut is None else saut.shape[-2:]
            y = F.interpolate(y, size=taille, mode="nearest")
            if saut is not None:
                y = torch.cat([y, saut], dim=1)
            y = bloc(y)
        return self.tete(y)


class _ASPP(nn.Module):
    def __init__(self, entree, sortie=256, taux=(3, 6, 9)):
        super().__init__()
        branches = [
            nn.Sequential(
                nn.Conv2d(entree, sortie, 1, bias=False), nn.BatchNorm2d(sortie), nn.ReLU(True)
            )
        ]
        for t in taux:
            branches.append(
                nn.Sequential(
                    nn.Conv2d(entree, sortie, 3, padding=t, dilation=t, bias=False),
                    nn.BatchNorm2d(sortie),
                    nn.ReLU(True),
                )
            )
        self.branches = nn.ModuleList(branches)
        self.globale = nn.Sequential(
            nn.AdaptiveAvgPool2d(1), nn.Conv2d(entree, sortie, 1, bias=False), nn.ReLU(True)
        )
        self.projection = nn.Sequential(
            nn.Conv2d(sortie * (len(taux) + 2), sortie, 1, bias=False),
            nn.BatchNorm2d(sortie),
            nn.ReLU(True),
            nn.Dropout(0.1),
        )

    def forward(self, x):
        g = self.globale(x).expand(-1, -1, *x.shape[-2:])
        return self.projection(torch.cat([b(x) for b in self.branches] + [g], dim=1))


class DeepLabV3PlusResNet18(nn.Module):
    def __init__(self, pretrain=True):
        super().__init__()
        self.encodeur = _EncodeurResNet18(pretrain, dilater=True)
        self.aspp = _ASPP(512)
        self.reduction = nn.Sequential(
            nn.Conv2d(64, 48, 1, bias=False), nn.BatchNorm2d(48), nn.ReLU(True)
        )
        self.fusion = nn.Sequential(_bloc(256 + 48, 256), _bloc(256, 256))
        self.tete = nn.Conv2d(256, N_CLASSES, 1)

    def forward(self, x):
        taille = x.shape[-2:]
        _, c1, _, _, c4 = self.encodeur(x)
        y = F.interpolate(self.aspp(c4), size=c1.shape[-2:], mode="bilinear", align_corners=False)
        y = self.fusion(torch.cat([y, self.reduction(c1)], dim=1))
        return F.interpolate(self.tete(y), size=taille, mode="bilinear", align_corners=False)


class CartePrior(nn.Module):
    def __init__(self, hauteur, largeur):
        super().__init__()
        self.register_buffer("log_freq", torch.zeros(N_CLASSES, hauteur, largeur))

    def ajuster(self, masques):
        compte = np.zeros((N_CLASSES, *masques.shape[1:]), dtype=np.float64)
        for debut in range(0, len(masques), 256):
            lot = np.asarray(masques[debut : debut + 256])
            for c in range(N_CLASSES):
                compte[c] += (lot == c).sum(axis=0)
        freq = (compte + 1) / (compte.sum(axis=0, keepdims=True) + N_CLASSES)
        self.log_freq.copy_(torch.from_numpy(np.log(freq)).float())
        return self

    def forward(self, x):
        carte = self.log_freq
        if carte.shape[-2:] != x.shape[-2:]:
            carte = F.interpolate(carte[None], size=x.shape[-2:], mode="bilinear")[0]
        return carte.expand(x.shape[0], -1, -1, -1)


ARCHITECTURES = {
    "lraspp": LRASPP,
    "unet": UNetResNet18,
    "deeplabv3plus": DeepLabV3PlusResNet18,
}


def creer(nom, pretrain=True):
    return ARCHITECTURES[nom](pretrain=pretrain)


def nombre_parametres(modele):
    return sum(p.numel() for p in modele.parameters())
