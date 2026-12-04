"""Entrainement du classifieur de gestes sur les features extraites.

L'entrainement porte sur des vecteurs de 64 valeurs, pas sur des images:
quelques secondes de CPU suffisent, sans GPU ni TensorFlow. Le detecteur
de main de MediaPipe fait le travail lourd en amont et il est deja
excellent -- inutile de reapprendre a voir une main.

Usage:
    python -m gestes.train
    python -m gestes.train --modele svm --features data/features.npz
"""

from __future__ import annotations

import argparse
from pathlib import Path

import joblib
import numpy as np
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from gestes.config import DOSSIER_RAPPORTS, FEATURES_NPZ, MODELE_GESTES
from gestes.features import VERSION_FEATURES


def construire_modele(nom: str, graine: int):
    """Les deux modeles tiennent dans quelques centaines de ko."""
    if nom == "mlp":
        return make_pipeline(
            StandardScaler(),
            MLPClassifier(
                hidden_layer_sizes=(128, 64),
                max_iter=800,
                early_stopping=True,
                n_iter_no_change=25,
                random_state=graine,
            ),
        )
    if nom == "svm":
        # probability=True est necessaire: le temps reel filtre les
        # predictions peu sures via un seuil de confiance.
        return make_pipeline(
            StandardScaler(),
            SVC(C=10, gamma="scale", probability=True, random_state=graine),
        )
    raise ValueError(f"modele inconnu: {nom}")


def augmenter(X: np.ndarray, y: np.ndarray, copies: int, angle_max: float,
              graine: int) -> tuple[np.ndarray, np.ndarray]:
    """Ajoute des copies legerement tournees des echantillons d'entrainement.

    Les photos d'un dataset montrent surtout des mains bien droites, alors
    qu'en vrai on tient la main de travers. Sans augmentation, une paume
    inclinee de 30 degres est lue comme un autre geste: c'est ce qu'on a
    mesure sur des photos webcam reelles. On fait tourner les points autour
    du poignet (l'origine apres normalisation) d'un angle limite: assez pour
    couvrir l'inclinaison naturelle, trop peu pour confondre un pouce leve
    avec un pouce baisse.

    A n'appliquer qu'au jeu d'entrainement: augmenter le test fausserait la
    mesure.
    """
    rng = np.random.default_rng(graine)
    points = X[:, :-1].reshape(len(X), -1, 3)
    lateralite = X[:, -1:]

    lots_X, lots_y = [X], [y]
    for _ in range(copies):
        angle = np.deg2rad(rng.uniform(-angle_max, angle_max, len(X)))[:, None]
        cos, sin = np.cos(angle), np.sin(angle)
        x, y_ = points[:, :, 0], points[:, :, 1]
        tourne = np.stack(
            [x * cos - y_ * sin, x * sin + y_ * cos, points[:, :, 2]], axis=2
        )
        tourne += rng.normal(0.0, 0.01, tourne.shape)  # bruit de detection
        lots_X.append(
            np.concatenate([tourne.reshape(len(X), -1), lateralite], axis=1)
        )
        lots_y.append(y)
    return np.concatenate(lots_X).astype(np.float32), np.concatenate(lots_y)


def ecrire_rapport(y_vrai, y_predit, classes, destination: Path) -> str:
    """Rapport texte: precision par classe + matrice de confusion."""
    lignes = [classification_report(y_vrai, y_predit, digits=3, zero_division=0)]

    matrice = confusion_matrix(y_vrai, y_predit, labels=classes)
    largeur = max(len(c) for c in classes) + 1
    lignes.append("Matrice de confusion (lignes = verite, colonnes = prediction)")
    lignes.append(" " * largeur + "".join(f"{c[:6]:>7s}" for c in classes))
    for nom, rangee in zip(classes, matrice):
        lignes.append(f"{nom:<{largeur}s}" + "".join(f"{v:>7d}" for v in rangee))

    rapport = "\n".join(lignes)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(rapport, encoding="utf-8")
    return rapport


def main(argv: list[str] | None = None) -> int:
    parseur = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parseur.add_argument("--features", type=Path, default=FEATURES_NPZ)
    parseur.add_argument("--sortie", type=Path, default=MODELE_GESTES)
    parseur.add_argument("--modele", choices=["mlp", "svm"], default="mlp")
    parseur.add_argument("--test-size", type=float, default=0.2)
    parseur.add_argument("--graine", type=int, default=42)
    parseur.add_argument("--angle", type=float, default=35.0,
                         help="inclinaison max des copies augmentees, en degres "
                              "(defaut: 35, 0 pour desactiver)")
    parseur.add_argument("--copies", type=int, default=4,
                         help="copies augmentees par echantillon (defaut: 4)")
    parseur.add_argument("--cv", type=int, default=0,
                         help="si > 1, validation croisee a N plis en plus du split")
    args = parseur.parse_args(argv)

    if not args.features.exists():
        raise SystemExit(
            f"features manquantes: {args.features}\n"
            "Lance d'abord: python -m gestes.extract --source data/hagrid"
        )

    donnees = np.load(args.features, allow_pickle=False)
    X, y = donnees["X"], donnees["y"]
    version = int(donnees["version_features"])
    if version != VERSION_FEATURES:
        raise SystemExit(
            f"features en version {version}, code en version {VERSION_FEATURES}. "
            "Relance l'extraction."
        )

    classes, effectifs = np.unique(y, return_counts=True)
    print(f"{X.shape[0]} echantillons, {len(classes)} classes")
    for classe, effectif in zip(classes, effectifs):
        print(f"  {classe:20s} {effectif}")
    if effectifs.min() < 20:
        print(
            f"\n! la classe la plus rare n'a que {effectifs.min()} echantillons: "
            "les scores ci-dessous ne veulent pas dire grand-chose.\n"
        )

    # Split stratifie: chaque classe garde sa proportion dans le test,
    # sinon une classe rare peut disparaitre entierement du test.
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=args.test_size, random_state=args.graine, stratify=y
    )

    if args.angle > 0 and args.copies > 0:
        X_train, y_train = augmenter(
            X_train, y_train, args.copies, args.angle, args.graine
        )
        print(f"augmentation: {len(X_train)} echantillons d'entrainement "
              f"(rotations jusqu'a {args.angle:.0f} degres)")

    modele = construire_modele(args.modele, args.graine)
    modele.fit(X_train, y_train)

    y_predit = modele.predict(X_test)
    rapport = ecrire_rapport(
        y_test, y_predit, list(classes), DOSSIER_RAPPORTS / "evaluation.txt"
    )
    print(f"\n{rapport}")

    if args.cv > 1:
        scores = cross_val_score(
            construire_modele(args.modele, args.graine), X, y, cv=args.cv
        )
        print(f"\nValidation croisee {args.cv} plis: "
              f"{scores.mean():.3f} +/- {scores.std():.3f}")

    args.sortie.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            "modele": modele,
            "classes": list(classes),
            "version_features": VERSION_FEATURES,
            "symetrise": bool(donnees["symetrise"]),
        },
        args.sortie,
    )
    print(f"\nModele -> {args.sortie}")
    print(f"Rapport -> {DOSSIER_RAPPORTS / 'evaluation.txt'}")
    print(f"\nEtape suivante: python -m gestes.live --modele {args.sortie}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
