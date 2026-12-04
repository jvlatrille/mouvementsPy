"""Recuperation d'un sous-ensemble de HaGRID depuis Hugging Face.

HaGRID (HAnd Gesture Recognition Image Dataset) est le dataset public de
reference pour les gestes statiques de la main: des dizaines de milliers de
photos, des centaines de personnes, des eclairages et des arriere-plans
varies. Le depot complet pese des centaines de Go, donc on ne telecharge
qu'un echantillon par classe -- largement suffisant puisqu'on n'entraine
pas sur les pixels mais sur les landmarks.

Usage:
    python -m gestes.fetch_hagrid --classes palm like peace fist no_gesture
    python -m gestes.fetch_hagrid --toutes-classes --par-classe 400
"""

from __future__ import annotations

import argparse
import http.client
import sys
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from huggingface_hub import HfApi
from tqdm import tqdm

from gestes.config import DOSSIER_DONNEES

DEPOT = "ntsrigaud/hagrid-subset"  # sous-ensemble de HaGRID, licence MIT
BASE_URL = f"https://huggingface.co/datasets/{DEPOT}/resolve/main/"

CLASSES_DISPONIBLES = (
    "call", "dislike", "fist", "four", "grabbing", "grip", "like",
    "middle_finger", "mute", "no_gesture", "ok", "one", "palm", "peace",
    "peace_inverted", "point", "rock", "stop", "stop_inverted", "three",
    "three2", "three3", "two_up", "two_up_inverted",
)

# Jeu de depart: des gestes visuellement bien distincts, plus la classe
# neutre sans laquelle le modele declencherait une action en permanence.
CLASSES_DEFAUT = ("palm", "fist", "like", "dislike", "peace", "ok", "no_gesture")

# Les images sont en FullHD, soit ~1,5 Mo chacune: le telechargement est
# limite par la bande passante, pas par le CPU. Compter une vingtaine de
# minutes pour 200 images x 7 classes sur une connexion domestique.

# Sur un transfert long, le serveur coupe parfois la connexion en cours de
# route. urllib remonte alors un IncompleteRead, qui n'est ni une URLError
# ni une OSError: il faut le rattraper explicitement sous peine de perdre
# tout le telechargement sur une seule image.
ERREURS_RESEAU = (urllib.error.URLError, http.client.HTTPException, OSError)
ESSAIS = 3


def lister_fichiers(api: HfApi, split: str, classe: str, limite: int) -> list[str]:
    """Liste au plus `limite` fichiers d'une classe, sans tout telecharger."""
    chemins = []
    arbre = api.list_repo_tree(
        DEPOT,
        path_in_repo=f"data/{split}/{classe}",
        repo_type="dataset",
        recursive=False,
    )
    for entree in arbre:
        if entree.path.endswith((".jpg", ".jpeg", ".png")):
            chemins.append(entree.path)
            if len(chemins) >= limite:
                break
    return chemins


def telecharger(chemins: list[str], destination: Path, jobs: int) -> int:
    """Telecharge les fichiers dans l'arborescence locale.

    On tape directement l'URL de resolution plutot que de passer par
    hf_hub_download: pour des milliers de petits fichiers, sa requete de
    metadonnees par fichier et sa copie depuis le cache coutent plus cher
    que le transfert lui-meme.
    """
    destination.mkdir(parents=True, exist_ok=True)

    def un_fichier(chemin: str) -> bool:
        cible = destination / Path(chemin).name
        if cible.exists():
            return True
        contenu = None
        for essai in range(ESSAIS):
            try:
                with urllib.request.urlopen(BASE_URL + chemin, timeout=60) as reponse:
                    attendu = reponse.headers.get("Content-Length")
                    contenu = reponse.read()
                # Une reponse tronquee sans erreur est possible: on verifie.
                if attendu is not None and len(contenu) != int(attendu):
                    raise http.client.IncompleteRead(contenu, int(attendu) - len(contenu))
                break
            except ERREURS_RESEAU as erreur:
                contenu = None
                if essai == ESSAIS - 1:
                    print(f"  echec {chemin}: {erreur}", file=sys.stderr)
                else:
                    time.sleep(2 ** essai)

        if contenu is None:
            return False

        # Ecriture atomique: un Ctrl-C en plein transfert ne laisse pas une
        # image tronquee que la relance considererait comme deja presente.
        provisoire = cible.with_suffix(cible.suffix + ".part")
        provisoire.write_bytes(contenu)
        provisoire.replace(cible)
        return True

    with ThreadPoolExecutor(max_workers=jobs) as pool:
        resultats = list(
            tqdm(
                pool.map(un_fichier, chemins),
                total=len(chemins),
                desc=destination.name,
                unit="img",
                leave=False,
            )
        )
    return sum(resultats)


def main(argv: list[str] | None = None) -> int:
    parseur = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parseur.add_argument(
        "--classes", nargs="+", default=list(CLASSES_DEFAUT),
        choices=CLASSES_DISPONIBLES, metavar="CLASSE",
        help=f"classes a telecharger (defaut: {' '.join(CLASSES_DEFAUT)})",
    )
    parseur.add_argument(
        "--toutes-classes", action="store_true",
        help="telecharge les 24 classes du dataset",
    )
    parseur.add_argument(
        "--par-classe", type=int, default=200,
        help="nombre d'images par classe et par split (defaut: 200)",
    )
    parseur.add_argument(
        "--splits", nargs="+", default=["train"],
        choices=["train", "validation", "test"],
        help="splits a recuperer (defaut: train)",
    )
    parseur.add_argument(
        "--sortie", type=Path, default=DOSSIER_DONNEES / "hagrid",
        help="dossier de destination",
    )
    parseur.add_argument(
        "--jobs", type=int, default=12,
        help="telechargements en parallele (defaut: 12)",
    )
    args = parseur.parse_args(argv)

    classes = list(CLASSES_DISPONIBLES) if args.toutes_classes else args.classes
    api = HfApi()

    total = 0
    for split in args.splits:
        for classe in classes:
            chemins = lister_fichiers(api, split, classe, args.par_classe)
            if not chemins:
                print(f"! aucune image pour {split}/{classe}", file=sys.stderr)
                continue
            # Un dossier par classe: c'est le format attendu par extract.py.
            total += telecharger(chemins, args.sortie / split / classe, args.jobs)

    print(f"\n{total} images dans {args.sortie}")
    print(f"Etape suivante: python -m gestes.extract --source {args.sortie}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
