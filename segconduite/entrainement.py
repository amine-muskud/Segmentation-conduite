from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from . import modeles
from .donnees import IGNORE
from .metriques import confusion, scores

MOYENNE = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
ECART = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


def normaliser(images):
    x = torch.from_numpy(np.array(images)).permute(0, 3, 1, 2).float().div_(255)
    return ((x - MOYENNE) / ECART).contiguous(memory_format=torch.channels_last)


def augmenter(images, masques, rng, echelle_max=1.3):
    x = torch.from_numpy(np.array(images)).permute(0, 3, 1, 2).float().div_(255)
    y = torch.from_numpy(np.array(masques)).long()
    n, _, h, w = x.shape
    retourne = torch.as_tensor(rng.random(n) < 0.5)
    x[retourne] = x[retourne].flip(-1)
    y[retourne] = y[retourne].flip(-1)
    for i in range(n):
        s = rng.uniform(1.0, echelle_max)
        if s < 1.02:
            continue
        hh, ww = int(round(h * s)), int(round(w * s))
        top, gauche = rng.integers(0, hh - h + 1), rng.integers(0, ww - w + 1)
        xi = F.interpolate(x[i : i + 1], size=(hh, ww), mode="bilinear", align_corners=False)
        yi = F.interpolate(y[i : i + 1, None].float(), size=(hh, ww), mode="nearest").long()
        x[i] = xi[0, :, top : top + h, gauche : gauche + w]
        y[i] = yi[0, 0, top : top + h, gauche : gauche + w]
    lum = torch.as_tensor(rng.uniform(0.6, 1.4, n), dtype=torch.float32).view(n, 1, 1, 1)
    con = torch.as_tensor(rng.uniform(0.7, 1.3, n), dtype=torch.float32).view(n, 1, 1, 1)
    sat = torch.as_tensor(rng.uniform(0.7, 1.3, n), dtype=torch.float32).view(n, 1, 1, 1)
    gris = (x * torch.tensor([0.299, 0.587, 0.114]).view(1, 3, 1, 1)).sum(1, keepdim=True)
    x = gris + (x - gris) * sat
    x = (x - x.mean((1, 2, 3), keepdim=True)) * con + x.mean((1, 2, 3), keepdim=True)
    x = (x * lum).clamp_(0, 1)
    x = ((x - MOYENNE) / ECART).contiguous(memory_format=torch.channels_last)
    return x, y


def perte_dice(logits, cible, n_classes=modeles.N_CLASSES, eps=1.0):
    valide = (cible != IGNORE).unsqueeze(1)
    proba = logits.softmax(1) * valide
    un_chaud = F.one_hot(cible.clamp(max=n_classes - 1), n_classes).permute(0, 3, 1, 2) * valide
    inter = (proba * un_chaud).sum((0, 2, 3))
    total = proba.sum((0, 2, 3)) + un_chaud.sum((0, 2, 3))
    return 1 - ((2 * inter + eps) / (total + eps)).mean()


def perte(logits, cible, nom="ce_dice"):
    ce = F.cross_entropy(logits, cible, ignore_index=IGNORE)
    if nom == "ce":
        return ce
    return ce + perte_dice(logits, cible)


@torch.inference_mode()
def predire(modele, images, lot=32):
    modele.eval()
    sorties = []
    for debut in range(0, len(images), lot):
        logits = modele(normaliser(images[debut : debut + lot]))
        logits = logits.contiguous(memory_format=torch.channels_last)
        sorties.append(logits.argmax(1).to(torch.uint8))
    return torch.cat(sorties).numpy()


def valider(modele, images, masques, lot=32):
    pred = predire(modele, images, lot)
    return scores(confusion(np.asarray(masques), pred))


def entrainer(
    architecture,
    images,
    masques,
    idx_entrainement,
    idx_validation,
    dossier,
    epoques=10,
    lot=16,
    lr=1e-3,
    nom_perte="ce_dice",
    pretrain=True,
    graine=0,
    fils=4,
    journal=print,
):
    torch.set_num_threads(fils)
    torch.manual_seed(graine)
    rng = np.random.default_rng(graine)
    dossier = Path(dossier)
    dossier.mkdir(parents=True, exist_ok=True)
    modele = modeles.creer(architecture, pretrain=pretrain).to(memory_format=torch.channels_last)
    optim = torch.optim.AdamW(modele.parameters(), lr=lr, weight_decay=1e-4)
    pas_par_epoque = len(idx_entrainement) // lot
    planif = torch.optim.lr_scheduler.OneCycleLR(
        optim, max_lr=lr, total_steps=epoques * pas_par_epoque, pct_start=0.1
    )
    idx_val = np.asarray(idx_validation)
    images_val, masques_val = images[idx_val], masques[idx_val]
    historique = []
    meilleur = -1.0
    debut = time.time()
    for epoque in range(epoques):
        modele.train()
        ordre = rng.permutation(np.asarray(idx_entrainement))
        pertes = []
        t0 = time.time()
        for k in range(pas_par_epoque):
            lot_idx = np.sort(ordre[k * lot : (k + 1) * lot])
            x, y = augmenter(images[lot_idx], masques[lot_idx], rng)
            valeur = perte(modele(x), y, nom_perte)
            optim.zero_grad(set_to_none=True)
            valeur.backward()
            optim.step()
            planif.step()
            pertes.append(valeur.item())
        val = valider(modele, images_val, masques_val)
        ligne = {
            "epoque": epoque + 1,
            "perte": float(np.mean(pertes)),
            "val_miou": val["miou"],
            "val_iou": val["iou"],
            "secondes": time.time() - t0,
        }
        historique.append(ligne)
        journal(
            f"{architecture} époque {epoque + 1}/{epoques} perte {ligne['perte']:.4f} "
            f"mIoU val {100 * val['miou']:.2f} ({ligne['secondes']:.0f} s)"
        )
        if val["miou"] > meilleur:
            meilleur = val["miou"]
            torch.save(modele.state_dict(), dossier / "modele.pt")
    with open(dossier / "historique.json", "w") as f:
        json.dump({"historique": historique, "secondes": time.time() - debut}, f, indent=1)
    modele.load_state_dict(torch.load(dossier / "modele.pt", weights_only=True))
    return modele, historique
