"""Extraction des landmarks: dossiers d'images -> matrice de features.

On ne classifie pas les pixels mais la geometrie de la main. Cette etape
passe donc chaque image dans le detecteur de landmarks MediaPipe une seule
fois et met le resultat en cache, pour que l'entrainement (qui lui est
instantane) puisse etre relance autant de fois qu'on veut.

Arborescence attendue en entree (celle de fetch_hagrid et celle du dossier
`dataset/` historique):

    source/
      [split/]
        nom_du_geste/
          image1.jpg
          ...

Usage:
    python -m gestes.extract --source data/hagrid
    python -m gestes.extract --source dataset --sortie data/features_perso.npz
"""

from __future__ import annotations

import argparse
import os
from multiprocessing import Pool
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
from tqdm import tqdm

from gestes.config import FEATURES_NPZ, HAND_LANDMARKER
from gestes.features import VERSION_FEATURES, construire_vecteur, lateralite_reelle

EXTENSIONS = (".jpg", ".jpeg", ".png", ".bmp", ".webp")

# Un detecteur par processus worker: l'objet MediaPipe n'est ni serialisable
# ni thread-safe, on le cree donc une fois par processus.
_detecteur = None
_symetriser = True


def _init_worker(symetriser: bool) -> None:
    global _detecteur, _symetriser
    _symetriser = symetriser
    options = mp.tasks.vision.HandLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(HAND_LANDMARKER)),
        running_mode=mp.tasks.vision.RunningMode.IMAGE,
        num_hands=1,
        min_hand_detection_confidence=0.3,  # permissif: on ratisse large hors ligne
    )
    _detecteur = mp.tasks.vision.HandLandmarker.create_from_options(options)


def _traiter(chemin: Path) -> np.ndarray | None:
    """Retourne le vecteur de features d'une image, ou None si pas de main."""
    image = cv2.imread(str(chemin))
    if image is None:
        return None

    # MediaPipe attend du RGB. Passer directement le BGR d'OpenCV inverse
    # les canaux rouge et bleu et degrade nettement la detection.
    hauteur, largeur = image.shape[:2]
    mp_image = mp.Image(
        image_format=mp.ImageFormat.SRGB,
        data=cv2.cvtColor(image, cv2.COLOR_BGR2RGB),
    )

    resultat = _detecteur.detect(mp_image)
    if not resultat.hand_landmarks:
        return None

    return construire_vecteur(
        resultat.hand_landmarks[0],
        # Les images du dataset ne sont pas miroitees.
        main=lateralite_reelle(resultat.handedness[0][0].category_name, False),
        ratio_image=largeur / hauteur,
        symetriser=_symetriser,
    )


def lister_images(source: Path) -> list[tuple[Path, str]]:
    """Associe chaque image au nom de son dossier parent, qui est sa classe."""
    paires = [
        (chemin, chemin.parent.name)
        for chemin in sorted(source.rglob("*"))
        if chemin.suffix.lower() in EXTENSIONS
    ]
    if not paires:
        raise SystemExit(f"aucune image trouvee sous {source}")
    return paires


def extraire(
    source: Path, jobs: int, symetriser: bool
) -> tuple[np.ndarray, np.ndarray, list[Path]]:
    paires = lister_images(source)
    chemins = [chemin for chemin, _ in paires]

    with Pool(jobs, initializer=_init_worker, initargs=(symetriser,)) as pool:
        vecteurs = list(
            tqdm(
                pool.imap(_traiter, chemins, chunksize=8),
                total=len(chemins),
                desc="landmarks",
                unit="img",
            )
        )

    gardes = [i for i, v in enumerate(vecteurs) if v is not None]
    rates = len(vecteurs) - len(gardes)
    if rates:
        # Une main non detectee n'est pas une erreur en soi: un dataset
        # contient des mains tronquees, floues ou de dos. On le signale.
        print(f"{rates} image(s) sans main detectee, ignoree(s)")

    if not gardes:
        raise SystemExit(
            "aucune main detectee dans tout le dataset. Verifie que les "
            "images montrent bien une main nette et entiere."
        )

    X = np.stack([vecteurs[i] for i in gardes]).astype(np.float32)
    y = np.array([paires[i][1] for i in gardes])

    # Une classe entiere peut disparaitre: typiquement une classe "neutre"
    # faite d'images sans main. Le silence serait trompeur, puisque le
    # modele serait alors entraine sur moins de classes que prevu.
    attendues = {classe for _, classe in paires}
    perdues = sorted(attendues - set(y.tolist()))
    if perdues:
        print(
            f"! classe(s) sans aucune main detectee, absente(s) du jeu de "
            f"donnees: {', '.join(perdues)}"
        )

    return X, y, [chemins[i] for i in gardes]


def main(argv: list[str] | None = None) -> int:
    parseur = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parseur.add_argument("--source", type=Path, required=True,
                         help="dossier racine contenant un sous-dossier par geste")
    parseur.add_argument("--sortie", type=Path, default=FEATURES_NPZ,
                         help=f"fichier .npz de sortie (defaut: {FEATURES_NPZ})")
    parseur.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 2) - 1),
                         help="processus d'extraction en parallele")
    parseur.add_argument("--sans-symetrie", action="store_true",
                         help="ne pas exprimer les mains gauches comme des mains droites")
    args = parseur.parse_args(argv)

    if not HAND_LANDMARKER.exists():
        raise SystemExit(
            f"modele manquant: {HAND_LANDMARKER}\n"
            "Lance d'abord: bash scripts/download_models.sh"
        )

    X, y, chemins = extraire(args.source, args.jobs, not args.sans_symetrie)

    args.sortie.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.sortie,
        X=X,
        y=y,
        chemins=np.array([str(c) for c in chemins]),
        version_features=VERSION_FEATURES,
        symetrise=not args.sans_symetrie,
    )

    print(f"\n{X.shape[0]} echantillons x {X.shape[1]} features -> {args.sortie}")
    classes, effectifs = np.unique(y, return_counts=True)
    for classe, effectif in zip(classes, effectifs):
        print(f"  {classe:20s} {effectif}")
    print(f"\nEtape suivante: python -m gestes.train --features {args.sortie}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
