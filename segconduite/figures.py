from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Patch
from matplotlib.ticker import FuncFormatter, NullLocator

from . import analyses, application, decoupage, donnees, voies
from .entrainement import predire
from .experiences import charger_modele, config

BLEU, ORANGE, AQUA, GRIS = "#257de0", "#f47230", "#00b894", "#9c9c9c"
TEXTE, TEXTE_2, GRILLE, FOND = "#191919", "#666666", "#e7e7e7", "#ffffff"
RAMPE = ["#ffffff", "#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]
SEQUENTIEL = LinearSegmentedColormap.from_list("bleu", RAMPE)
DPI = 200
DPI_PHOTOS = 140
LIBELLES = {
    "prior": "Carte de fréquences",
    "lraspp": "LR-ASPP MobileNetV3",
    "unet": "U-Net ResNet18",
    "deeplabv3plus": "DeepLabv3+ ResNet18",
}
COULEURS = {"prior": GRIS, "lraspp": BLEU, "unet": ORANGE, "deeplabv3plus": AQUA}
COURTS = ["Route", "Marquage", "Non roulable", "Mobile", "Mon véhicule"]

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 9,
        "axes.edgecolor": GRILLE,
        "axes.labelcolor": TEXTE_2,
        "axes.titlesize": 10,
        "axes.titleweight": "bold",
        "axes.titlecolor": TEXTE,
        "axes.titlelocation": "left",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.color": GRILLE,
        "grid.linewidth": 0.6,
        "xtick.color": TEXTE_2,
        "ytick.color": TEXTE_2,
        "text.color": TEXTE,
        "legend.frameon": False,
        "figure.facecolor": FOND,
        "axes.facecolor": FOND,
        "savefig.facecolor": FOND,
        "lines.linewidth": 2,
    }
)


def _sauver(fig, chemin, dpi=DPI):
    fig.savefig(chemin, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    print(f"figure : {chemin}")


def _lire(chemin):
    with open(chemin) as f:
        return json.load(f)


def _sans_cadre(ax):
    ax.set_xticks([])
    ax.set_yticks([])
    ax.grid(False)
    for cote in ax.spines.values():
        cote.set_visible(False)


def _legende_classes(fig, y=0.0):
    poignees = [
        Patch(facecolor=donnees.AFFICHAGE[i] or FOND, edgecolor=GRILLE, label=COURTS[i])
        for i in range(len(donnees.CLASSES))
    ]
    fig.legend(handles=poignees, loc="lower center", ncol=5, bbox_to_anchor=(0.5, y), fontsize=8.5)


def exemples(travail, dossier, n=4, graine=5):
    prep = Path(travail) / "prepare"
    meta = donnees.lire_meta(prep)
    decoupe = decoupage.lire(prep)["vehicules"]
    rng = np.random.default_rng(graine)
    par_bande = {}
    for i in decoupe["test_inconnus"]:
        par_bande.setdefault(analyses.bande(meta[i]), []).append(i)
    choix = rng.choice(par_bande["jour"], n - 2, replace=False).tolist()
    choix += [rng.choice(par_bande["crepuscule"]), rng.choice(par_bande["nuit"])]
    noms = ["lraspp", "unet", "deeplabv3plus"]
    modeles = {nom: charger_modele(nom, travail) for nom in noms}
    images, _ = donnees.charger(prep, "moyenne")
    source = Path(travail) / "donnees" / "comma10k"
    colonnes = ["Image", "Vérité terrain"] + [LIBELLES[n] for n in noms]
    fig, axes = plt.subplots(n, len(colonnes), figsize=(2.6 * len(colonnes), 2.0 * n))
    for r, i in enumerate(choix):
        image = donnees.lire_image(source / "imgs" / meta[i]["nom"])
        petite = np.asarray(application.Image.fromarray(image).resize((388, 291)))
        verite = donnees.lire_masque(source / "masks" / meta[i]["nom"])
        cases = [petite, application.superposer(petite, verite, 0.55)]
        for nom in noms:
            pred = predire(modeles[nom], images[[i]])[0]
            cases.append(application.superposer(petite, pred, 0.55))
        for c, case in enumerate(cases):
            ax = axes[r, c]
            ax.imshow(case)
            _sans_cadre(ax)
            if r == 0:
                ax.set_title(colonnes[c], fontsize=9)
    fig.subplots_adjust(left=0.01, right=0.99, top=0.95, bottom=0.06, wspace=0.03, hspace=0.05)
    _legende_classes(fig, y=0.0)
    _sauver(fig, Path(dossier) / "exemples.png", DPI_PHOTOS)


def iou_classes(resultats, dossier):
    noms = ["prior", "lraspp", "unet", "deeplabv3plus"]
    largeur = 0.2
    fig, ax = plt.subplots(figsize=(8, 3.4))
    x = np.arange(len(COURTS) + 1)
    for k, nom in enumerate(noms):
        r = resultats["modeles"][nom]["test_inconnus"]
        valeurs = [100 * v for v in r["iou"]] + [100 * r["miou"]]
        pos = x + (k - 1.5) * largeur
        ax.bar(pos, valeurs, largeur * 0.9, color=COULEURS[nom], label=LIBELLES[nom], zorder=2)
        if nom != "prior":
            for p, v in zip(pos, valeurs, strict=True):
                ax.text(p, v + 1, f"{v:.0f}", ha="center", fontsize=6.5, color=TEXTE_2)
    ax.set_xticks(x)
    ax.set_xticklabels(COURTS + ["mIoU"])
    ax.set_ylim(0, 105)
    ax.set_ylabel("IoU (%)")
    ax.grid(axis="x", visible=False)
    ax.set_title("IoU par classe, véhicules jamais vus à l'entraînement")
    ax.legend(ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.1), fontsize=8)
    _sauver(fig, Path(dossier) / "iou_classes.png")


def pareto(export, dossier):
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    architecture = {
        "lraspp_basse": "lraspp",
        "lraspp": "lraspp",
        "lraspp_haute": "lraspp",
        "unet": "unet",
        "deeplabv3plus": "deeplabv3plus",
    }
    formes = {"pytorch": "o", "onnx_float32": "s", "onnx_int8": "D"}
    libelle_format = {
        "pytorch": "PyTorch",
        "onnx_float32": "ONNX float32",
        "onnx_int8": "ONNX int8",
    }
    lignes = [ligne for ligne in export["lignes"] if ligne["format"] != "pytorch"]
    for format_ in ("onnx_float32", "onnx_int8"):
        serie = [ligne for ligne in lignes if ligne["format"] == format_]
        lr = sorted(
            [ligne for ligne in serie if ligne["modele"].startswith("lraspp")],
            key=lambda ligne: ligne["latence_ms_4_fils"],
        )
        ax.plot(
            [ligne["latence_ms_4_fils"] for ligne in lr],
            [100 * ligne["miou"] for ligne in lr],
            color=BLEU,
            linewidth=1,
            alpha=0.5,
            zorder=1,
            linestyle="-" if format_ == "onnx_float32" else ":",
        )
        for ligne in serie:
            arch = architecture[ligne["modele"]]
            ax.scatter(
                ligne["latence_ms_4_fils"],
                100 * ligne["miou"],
                s=46,
                marker=formes[format_],
                color=COULEURS[arch],
                edgecolor=FOND,
                linewidth=1.2,
                zorder=3,
            )
            if format_ == "onnx_float32":
                h, w = ligne["resolution"]
                texte = f"{h} x {w}" if arch == "lraspp" else LIBELLES[arch].split()[0]
                ax.annotate(
                    texte,
                    (ligne["latence_ms_4_fils"], 100 * ligne["miou"]),
                    xytext=(6, 4),
                    textcoords="offset points",
                    fontsize=7.5,
                    color=TEXTE_2,
                )
    ax.set_xscale("log")
    ax.set_xticks([2.5, 5, 10, 20])
    ax.xaxis.set_minor_locator(NullLocator())
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}".replace(".", ",")))
    ax.set_xlabel("Latence du réseau par image (ms, ONNX Runtime, 4 fils, échelle log)")
    ax.set_ylabel("mIoU véhicules inconnus (%)")
    ax.set_title("Compromis précision et vitesse")
    poignees = [
        plt.Line2D([], [], marker="o", linestyle="", color=COULEURS[a], label=LIBELLES[a])
        for a in ("lraspp", "unet", "deeplabv3plus")
    ] + [
        plt.Line2D([], [], marker=formes[f], linestyle="", color=TEXTE_2, label=libelle_format[f])
        for f in ("onnx_float32", "onnx_int8")
    ]
    ax.legend(handles=poignees, loc="lower right", fontsize=7.5)
    _sauver(fig, Path(dossier) / "pareto.png")


def courbes(resultats, dossier):
    fig, ax = plt.subplots(figsize=(7, 3.2))
    series = [
        ("lraspp", BLEU, "-", LIBELLES["lraspp"]),
        ("unet", ORANGE, "-", LIBELLES["unet"]),
        ("deeplabv3plus", AQUA, "-", LIBELLES["deeplabv3plus"]),
        ("lraspp_sans_pretrain", BLEU, ":", "LR-ASPP sans pré-entraînement"),
        ("lraspp_ce", BLEU, "--", "LR-ASPP, entropie croisée seule"),
    ]
    for nom, couleur, style, libelle in series:
        r = resultats["modeles"].get(nom)
        if r is None:
            continue
        h = r["historique_val_miou"]
        ax.plot(
            range(1, len(h) + 1),
            [100 * v for v in h],
            color=couleur,
            linestyle=style,
            label=libelle,
        )
    ax.set_xlabel("Époque")
    ax.set_ylabel("mIoU validation (%)")
    ax.set_title("Apprentissage, validation sur des véhicules non vus")
    ax.legend(fontsize=7.5, loc="lower right")
    _sauver(fig, Path(dossier) / "courbes.png")


def robustesse(robu, dossier):
    noms = ["lraspp", "unet", "deeplabv3plus"]
    perturbations = list(robu["resultats"][noms[0]])
    libelles = {
        "aucune": "Aucune",
        "sombre_x0.5": "Luminosité x 0,5",
        "sombre_x0.25": "Luminosité x 0,25",
        "surexpose_x1.8": "Luminosité x 1,8",
        "bruit_10": "Bruit, écart type 10",
        "bruit_25": "Bruit, écart type 25",
        "flou_1": "Flou, sigma 1 pixel",
        "flou_2": "Flou, sigma 2 pixels",
        "jpeg_30": "JPEG qualité 30",
        "jpeg_10": "JPEG qualité 10",
    }
    fig, ax = plt.subplots(figsize=(7.5, 0.36 * len(perturbations) + 1))
    y = np.arange(len(perturbations))[::-1]
    for k, nom in enumerate(noms):
        valeurs = [100 * robu["resultats"][nom][p]["miou"] for p in perturbations]
        ax.scatter(
            valeurs,
            y + (1 - k) * 0.2,
            color=COULEURS[nom],
            s=34,
            label=LIBELLES[nom],
            zorder=3,
            edgecolor=FOND,
            linewidth=1,
        )
    ax.set_yticks(y)
    ax.set_yticklabels([libelles.get(p, p) for p in perturbations])
    ax.grid(axis="y", visible=False)
    ax.set_xlabel(f"mIoU (%), {robu['images']} images de véhicules inconnus")
    ax.set_title("Robustesse aux perturbations de l'image")
    ax.legend(fontsize=7.5, loc="lower left")
    _sauver(fig, Path(dossier) / "robustesse.png")


def matrice_confusion(travail, nom, dossier):
    conf = np.load(Path(travail) / "experiences" / nom / "confusions_test_inconnus.npy").sum(0)
    m = 100 * conf / conf.sum(1, keepdims=True)
    fig, ax = plt.subplots(figsize=(4.6, 3.9))
    ax.imshow(m, cmap=SEQUENTIEL, vmin=0, vmax=100)
    for i in range(len(COURTS)):
        for j in range(len(COURTS)):
            if m[i, j] >= 0.05:
                ax.text(
                    j,
                    i,
                    f"{m[i, j]:.1f}",
                    ha="center",
                    va="center",
                    fontsize=7.5,
                    color=FOND if m[i, j] > 55 else TEXTE,
                )
    ax.set_xticks(range(len(COURTS)))
    ax.set_yticks(range(len(COURTS)))
    ax.set_xticklabels(COURTS, rotation=30, ha="right")
    ax.set_yticklabels(COURTS)
    ax.set_xlabel("Classe prédite")
    ax.set_ylabel("Classe réelle")
    ax.grid(False)
    ax.set_title(f"{LIBELLES[nom]}, % des pixels de chaque classe")
    _sauver(fig, Path(dossier) / "confusion.png")


def exemples_voies(travail, dossier, nom="lraspp", n_trouvees=4, n_manquees=2, graine=2):
    prep = Path(travail) / "prepare"
    meta = donnees.lire_meta(prep)
    decoupe = decoupage.lire(prep)["vehicules"]
    natifs = np.load(prep / "masques_natifs.npy", mmap_mode="r")
    position = {int(k): v for k, v in _lire(prep / "masques_natifs.json").items()}
    rng = np.random.default_rng(graine)
    candidats = rng.permutation(decoupe["test_inconnus"])
    modele = charger_modele(nom, travail)
    images, _ = donnees.charger(prep, config(nom)["resolution"])
    trouvees, manquees = [], []
    for i in candidats:
        verite = voies.ajuster(np.asarray(natifs[position[int(i)]]))
        if not verite.complete:
            continue
        pred = predire(modele, images[[int(i)]])[0]
        voie = voies.ajuster(pred)
        cible = trouvees if voie.complete else manquees
        limite = n_trouvees if voie.complete else n_manquees
        if len(cible) < limite:
            cible.append((int(i), verite, pred, voie))
        if len(trouvees) == n_trouvees and len(manquees) == n_manquees:
            break
    choisis = trouvees + manquees
    n = len(choisis)
    fig, axes = plt.subplots(2, n // 2, figsize=(3.2 * n / 2, 5.0))
    source = Path(travail) / "donnees" / "comma10k" / "imgs"
    for ax, (i, verite, pred, voie) in zip(axes.ravel(), choisis, strict=True):
        image = donnees.lire_image(source / meta[i]["nom"])
        rendu = application.dessiner_voie(image, voie, pred.shape, epaisseur=8)
        ax.imshow(rendu)
        ys = np.linspace(verite.y_haut, verite.y_bas - 1, 40)
        for cote in ("gauche", "droite"):
            ax.plot(verite.x(cote, ys), ys, color=FOND, linestyle="--", linewidth=1.3)
        decalage = voie.decalage()
        if decalage is not None:
            titre = f"décalage {100 * decalage:+.0f} %"
        elif voie.gauche is not None or voie.droite is not None:
            titre = "une seule ligne trouvée"
        else:
            titre = "aucune ligne trouvée"
        ax.set_title(
            titre,
            fontsize=8,
            fontweight="normal",
            color=TEXTE_2,
        )
        _sans_cadre(ax)
    fig.legend(
        handles=[
            plt.Line2D(
                [],
                [],
                color=application.COULEUR_VOIE_HEX,
                linewidth=3,
                label="Voie ajustée sur la prédiction",
            ),
            plt.Line2D(
                [],
                [],
                color=TEXTE_2,
                linestyle="--",
                linewidth=1.3,
                label="Voie ajustée sur la vérité terrain",
            ),
        ],
        loc="lower center",
        ncol=2,
        bbox_to_anchor=(0.5, 0.0),
        fontsize=8,
    )
    fig.subplots_adjust(left=0.01, right=0.99, top=0.94, bottom=0.08, wspace=0.04, hspace=0.18)
    _sauver(fig, Path(dossier) / "voies.png", DPI_PHOTOS)


def tout(travail, rapports, dossier):
    dossier = Path(dossier)
    dossier.mkdir(parents=True, exist_ok=True)
    rapports = Path(rapports)
    resultats = _lire(rapports / "resultats.json")
    exemples(travail, dossier)
    iou_classes(resultats, dossier)
    courbes(resultats, dossier)
    matrice_confusion(travail, resultats["meilleur"], dossier)
    modele_voies = "lraspp"
    if (rapports / "export.json").exists():
        export = _lire(rapports / "export.json")
        pareto(export, dossier)
        modele_voies = export["demo"]["modele"]
    if (rapports / "robustesse.json").exists():
        robustesse(_lire(rapports / "robustesse.json"), dossier)
    exemples_voies(travail, dossier, modele_voies)
