#!/usr/bin/env python3
"""Point d'entree unique du projet.

    python main.py              lance la demo tout de suite
    python main.py --aide       montre tout ce qu'on peut faire

Chaque commande delegue au module correspondant dans gestes/. Les options
avancees restent accessibles en appelant ces modules directement, par
exemple `python -m gestes.live --mains 2`.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

RACINE = Path(__file__).resolve().parent
sys.path.insert(0, str(RACINE))

from gestes.config import (  # noqa: E402  (apres l'ajout au sys.path)
    DOSSIER_DONNEES,
    GESTURE_RECOGNIZER,
    HAND_LANDMARKER,
    MODELE_GESTES,
)

AIDE = """
Reconnaissance de gestes et de mouvements de la main

  python main.py                 la demo: webcam, 7 gestes + balayages
  python main.py demo            idem
  python main.py forme           filtre "cadre": l'interieur de tes mains
                                 (en L) passe en negatif, a 1 ou 2 mains
  python main.py setup           telecharge les modeles MediaPipe (~16 Mo)

Pour reconnaitre d'autres gestes que les 7 par defaut:

  python main.py dataset         recupere un echantillon de HaGRID (~1,5 Go)
  python main.py extract         images -> landmarks (mis en cache)
  python main.py train           entraine le classifieur (quelques secondes)
  python main.py custom          la demo, avec le modele entraine

Divers:

  python main.py etat            ce qui est installe et ce qui manque
  python main.py tests           lance les tests
  python main.py nettoie         supprime les images brutes une fois extraites

Options avancees: python -m gestes.live --help
"""


def modeles_presents() -> bool:
    return HAND_LANDMARKER.exists() and GESTURE_RECOGNIZER.exists()


def setup() -> int:
    """Telecharge les modeles MediaPipe s'ils manquent."""
    if modeles_presents():
        print("Modeles deja presents.")
        return 0
    script = RACINE / "scripts" / "download_models.sh"
    return subprocess.call(["bash", str(script)])


def assurer_modeles() -> None:
    """Rend la premiere execution indolore: on telecharge sans rien demander."""
    if not modeles_presents():
        print("Modeles MediaPipe manquants, telechargement (~16 Mo)...\n")
        if setup() != 0:
            raise SystemExit("echec du telechargement des modeles")
        print()


def etat() -> int:
    """Montre ce qui est en place, et la prochaine chose a faire."""
    images = len(list((DOSSIER_DONNEES / "hagrid").rglob("*.jpg"))) \
        if (DOSSIER_DONNEES / "hagrid").exists() else 0

    elements = [
        ("modeles MediaPipe", modeles_presents(), "python main.py setup"),
        ("dataset telecharge", images > 0, "python main.py dataset"),
        ("landmarks extraits", (DOSSIER_DONNEES / "features.npz").exists(),
         "python main.py extract"),
        ("modele entraine", MODELE_GESTES.exists(), "python main.py train"),
    ]

    print("Etat du projet\n")
    suivant = None
    for nom, present, commande in elements:
        print(f"  [{'x' if present else ' '}] {nom}")
        if not present and suivant is None:
            suivant = commande
    if images:
        print(f"\n  {images} images dans {DOSSIER_DONNEES / 'hagrid'}")

    print()
    if suivant and suivant != "python main.py dataset":
        print(f"Prochaine etape: {suivant}")
    else:
        print("La demo est prete: python main.py")
        if suivant:
            print(f"Pour entrainer tes propres gestes: {suivant}")
    return 0


def nettoie() -> int:
    """Supprime les images brutes, inutiles une fois les landmarks extraits."""
    import shutil

    dossier = DOSSIER_DONNEES / "hagrid"
    if not dossier.exists():
        print("Rien a nettoyer.")
        return 0

    if not (DOSSIER_DONNEES / "features.npz").exists():
        print("Les landmarks ne sont pas encore extraits: les images sont "
              "encore necessaires.\nLance d'abord: python main.py extract")
        return 1

    taille = sum(f.stat().st_size for f in dossier.rglob("*") if f.is_file())
    shutil.rmtree(dossier)
    print(f"{taille / 1e9:.2f} Go liberes. Les landmarks, eux, sont conserves.")
    return 0


COMMANDES = (
    "demo", "live", "custom", "forme", "setup", "etat", "nettoie",
    "tests", "dataset", "extract", "train",
)


def main(argv: list[str]) -> int:
    if argv and argv[0] in ("--aide", "-h", "--help", "aide"):
        print(AIDE)
        return 0

    # `python main.py --mains 2` doit marcher: si le premier argument est une
    # option et non une commande, c'est la demo qu'on veut, avec ses options.
    if argv and argv[0] not in COMMANDES:
        if not argv[0].startswith("-"):
            print(f"commande inconnue: {argv[0]}")
            print(AIDE)
            return 1
        argv = ["demo", *argv]

    commande = argv[0] if argv else "demo"
    reste = argv[1:]

    if commande == "setup":
        return setup()
    if commande == "etat":
        return etat()
    if commande == "nettoie":
        return nettoie()

    if commande == "tests":
        return subprocess.call([sys.executable, "-m", "pytest", "tests/", "-q"],
                               cwd=RACINE)

    if commande == "dataset":
        from gestes.fetch_hagrid import main as fetch
        return fetch(reste)

    if commande == "extract":
        assurer_modeles()
        from gestes.extract import main as extract
        # Par defaut on extrait le dataset telecharge, sans avoir a le dire.
        if not any(a.startswith("--source") for a in reste):
            reste = ["--source", str(DOSSIER_DONNEES / "hagrid"), *reste]
        return extract(reste)

    if commande == "train":
        from gestes.train import main as train
        return train(reste)

    if commande in ("demo", "live"):
        assurer_modeles()
        from gestes.live import main as live
        return live(["--pre-entraine", "--mouvements", *reste])

    if commande == "forme":
        assurer_modeles()
        from gestes.forme import main as forme
        return forme(reste)

    if commande == "custom":
        assurer_modeles()
        if not MODELE_GESTES.exists():
            print(f"Aucun modele entraine dans {MODELE_GESTES}.\n"
                  "Suis les etapes: python main.py --aide")
            return 1
        from gestes.live import main as live
        return live(["--modele", str(MODELE_GESTES), "--mouvements", *reste])

    print(f"commande inconnue: {commande}")
    print(AIDE)
    return 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
