from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

DEPOT = "https://github.com/commaai/comma10k"
COMMIT = "6c205fe4c43cc53b2b1befafb1060d0606555027"
DOSSIERS = ("imgs", "masks")
N_IMAGES = 9888


def _git(*args, dossier) -> None:
    subprocess.run(["git", *args], cwd=dossier, check=True)


def complet(cible) -> bool:
    cible = Path(cible)
    marque = cible / "COMMIT"
    if not marque.exists() or marque.read_text().strip() != COMMIT:
        return False
    return all(len(list((cible / d).glob("*.png"))) == N_IMAGES for d in DOSSIERS)


def telecharger(dossier) -> Path:
    cible = Path(dossier) / "comma10k"
    if complet(cible):
        return cible
    if cible.exists():
        shutil.rmtree(cible)
    cible.mkdir(parents=True)
    _git("init", "-q", dossier=cible)
    _git("remote", "add", "origin", DEPOT, dossier=cible)
    _git("sparse-checkout", "set", "--no-cone", *[f"/{d}/" for d in DOSSIERS], dossier=cible)
    _git("fetch", "-q", "--depth", "1", "--filter=blob:none", "origin", COMMIT, dossier=cible)
    _git("checkout", "-q", "FETCH_HEAD", dossier=cible)
    shutil.rmtree(cible / ".git")
    (cible / "COMMIT").write_text(COMMIT + "\n")
    if not complet(cible):
        raise RuntimeError("téléchargement incomplet de comma10k")
    return cible
