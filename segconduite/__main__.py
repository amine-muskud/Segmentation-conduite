from __future__ import annotations

import argparse
import json
from pathlib import Path

TRAVAIL = Path("travail")
RAPPORTS = Path("reports")
DEMO = Path("demo")
FIGURES = Path("docs/img")


def _journal(chemin):
    def ecrire(message):
        print(message, flush=True)
        with open(chemin, "a") as f:
            f.write(message + "\n")

    return ecrire


def main(argv=None):
    parseur = argparse.ArgumentParser(prog="segconduite")
    parseur.add_argument("--travail", type=Path, default=TRAVAIL)
    parseur.add_argument("--rapports", type=Path, default=RAPPORTS)
    sous = parseur.add_subparsers(dest="commande", required=True)
    sous.add_parser("telecharger")
    sous.add_parser("preparer")
    sous.add_parser("decouper")
    exp = sous.add_parser("experiences")
    exp.add_argument("noms", nargs="*")
    for nom in ("synthese", "robustesse", "voies", "exporter", "demo", "figures"):
        sous.add_parser(nom)
    args = parseur.parse_args(argv)
    args.rapports.mkdir(parents=True, exist_ok=True)

    if args.commande == "telecharger":
        from .telechargement import telecharger

        print(telecharger(args.travail / "donnees"))
    elif args.commande == "preparer":
        from .donnees import preparer

        preparer(args.travail / "donnees" / "comma10k", args.travail / "prepare")
    elif args.commande == "decouper":
        from .decoupage import ecrire
        from .donnees import lire_meta

        _, rapport = ecrire(lire_meta(args.travail / "prepare"), args.travail / "prepare")
        with open(args.rapports / "decoupes.json", "w") as f:
            json.dump(rapport, f, indent=1)
        print(json.dumps(rapport, indent=1))
    elif args.commande == "experiences":
        from .experiences import EXPERIENCES, file

        file(
            args.noms or list(EXPERIENCES), args.travail, _journal(args.travail / "experiences.log")
        )
    elif args.commande in ("synthese", "robustesse", "voies"):
        from . import rapport

        fonction = {
            "synthese": rapport.synthese,
            "robustesse": rapport.robustesse,
            "voies": rapport.evaluer_voies,
        }[args.commande]
        fonction(args.travail, args.rapports, _journal(args.travail / "rapport.log"))
    elif args.commande == "exporter":
        from .rapport import exporter

        exporter(args.travail, args.rapports, _journal(args.travail / "rapport.log"))
    elif args.commande == "demo":
        from .rapport import preparer_demo

        preparer_demo(args.travail, args.rapports, DEMO)
    elif args.commande == "figures":
        from .figures import tout

        tout(args.travail, args.rapports, FIGURES)


if __name__ == "__main__":
    main()
