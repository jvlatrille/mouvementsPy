"""Transformation des 21 landmarks MediaPipe en vecteur de features.

C'est le coeur du projet: un geste doit etre reconnu quelle que soit la
position de la main dans l'image, sa distance a la camera, et quelle que
soit la main utilisee. On normalise donc avant de classifier, sinon le
modele apprend "une main en haut a gauche" au lieu d'apprendre un geste.
"""

from __future__ import annotations

import numpy as np

# Version du format de features. Stockee avec le modele entraine: si on
# change la normalisation, un ancien modele devient incompatible et on veut
# le savoir au chargement plutot que de predire n'importe quoi.
VERSION_FEATURES = 2

NB_LANDMARKS = 21
TAILLE_VECTEUR = NB_LANDMARKS * 3 + 1  # 63 coordonnees + 1 pour la lateralite

POIGNET = 0
MAJEUR_MCP = 9

# Squelette de la main, pour l'affichage.
CONNEXIONS = (
    (0, 1), (1, 2), (2, 3), (3, 4),            # pouce
    (0, 5), (5, 6), (6, 7), (7, 8),            # index
    (5, 9), (9, 10), (10, 11), (11, 12),       # majeur
    (9, 13), (13, 14), (14, 15), (15, 16),     # annulaire
    (13, 17), (17, 18), (18, 19), (19, 20),    # auriculaire
    (0, 17),                                   # base de la paume
)


def landmarks_vers_array(landmarks) -> np.ndarray:
    """Convertit les landmarks MediaPipe en array (21, 3)."""
    return np.array([[lm.x, lm.y, lm.z] for lm in landmarks], dtype=np.float32)


def normaliser(points: np.ndarray, ratio_image: float = 1.0) -> np.ndarray:
    """Rend les coordonnees invariantes a la position et a l'echelle.

    `points` est un array (21, 3) de coordonnees MediaPipe, ou x et y sont
    normalisees independamment par la largeur et la hauteur de l'image. Sur
    une image 16:9 cela ecrase la geometrie de la main, donc on remet x a
    l'echelle via `ratio_image` (largeur / hauteur) avant tout calcul.

    On ne normalise volontairement PAS la rotation: l'orientation distingue
    des gestes bien reels (un pouce en haut d'un pouce en bas, un "peace"
    d'un "peace" renverse).
    """
    points = points.astype(np.float32, copy=True)
    points[:, 0] *= ratio_image

    # Origine au poignet: supprime la position dans l'image.
    points -= points[POIGNET]

    # Echelle: supprime la distance a la camera. On divise par la plus
    # grande distance au poignet, qui est robuste (contrairement a une seule
    # arete, bruitee si un doigt est mal detecte).
    echelle = float(np.linalg.norm(points, axis=1).max())
    if echelle < 1e-6:
        return points  # main degeneree, on evite la division par zero
    return points / echelle


def construire_vecteur(
    landmarks,
    main: str,
    ratio_image: float = 1.0,
    symetriser: bool = True,
) -> np.ndarray:
    """Construit le vecteur de features d'une main detectee.

    `main` vaut "Left" ou "Right" (la vraie main de la personne, voir
    `lateralite_reelle`).

    Si `symetriser`, les mains gauches sont retournees pour etre exprimees
    comme des mains droites: un meme geste donne alors le meme vecteur quelle
    que soit la main, et le modele n'a plus besoin d'apprendre deux fois
    chaque geste. L'information de lateralite n'est pas perdue pour autant,
    elle est ajoutee comme derniere feature -- ce qui suffit a distinguer
    "main ouverte gauche" de "main ouverte droite" sans rien apprendre de
    geometrique.
    """
    points = normaliser(landmarks_vers_array(landmarks), ratio_image)

    est_gauche = main == "Left"
    if symetriser and est_gauche:
        points[:, 0] *= -1.0

    return np.concatenate([points.ravel(), [-1.0 if est_gauche else 1.0]])


def lateralite_reelle(etiquette: str, image_miroir: bool) -> str:
    """Corrige la lateralite annoncee par MediaPipe.

    MediaPipe suppose une image non miroitee. En mode selfie on retourne la
    frame pour que l'affichage soit naturel, ce qui inverse les etiquettes:
    la "Left" annoncee est en realite la main droite de la personne. Sans
    cette correction, "main ouverte gauche" et "main ouverte droite" sont
    systematiquement permutees entre l'entrainement et le temps reel.
    """
    if not image_miroir:
        return etiquette
    return "Right" if etiquette == "Left" else "Left"
