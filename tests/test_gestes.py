"""Tests des proprietes qui doivent tenir pour que le reste fonctionne.

    python -m pytest tests/
"""

from __future__ import annotations

import time
import types

import numpy as np
import pytest

from gestes.features import (
    TAILLE_VECTEUR,
    construire_vecteur,
    lateralite_reelle,
    normaliser,
)
from gestes.mouvements import BAS, DROITE, GAUCHE, DetecteurMouvement


def main_factice(x: float = 0.3, y: float = 0.4, taille: float = 0.2):
    """21 landmarks repartis dans un carre, suffisant pour la geometrie."""
    return [
        types.SimpleNamespace(
            x=x + (i % 5) / 4 * taille, y=y + (i // 5) / 4 * taille, z=0.0
        )
        for i in range(21)
    ]


# --- normalisation ----------------------------------------------------------

def test_normalisation_invariante_position_et_echelle():
    """Le meme geste plus loin et ailleurs doit donner le meme vecteur."""
    rng = np.random.default_rng(0)
    points = rng.random((21, 3)).astype(np.float32)
    deplace = points * 0.3 + np.array([0.5, 0.2, 0.0], dtype=np.float32)

    assert np.allclose(
        normaliser(points, 16 / 9), normaliser(deplace, 16 / 9), atol=1e-5
    )


def test_normalisation_borne_a_un():
    points = np.random.default_rng(1).random((21, 3)).astype(np.float32)
    normes = np.linalg.norm(normaliser(points), axis=1)
    assert normes.max() == pytest.approx(1.0)  # float32 oblige


def test_main_degeneree_ne_plante_pas():
    """Tous les points confondus: division par zero evitee."""
    assert normaliser(np.zeros((21, 3), dtype=np.float32)).shape == (21, 3)


def test_symetrie_aligne_les_deux_mains():
    """Un geste fait de la main gauche donne la meme forme qu'a droite."""
    droite = construire_vecteur(main_factice(), "Right", 16 / 9, symetriser=True)
    gauche = construire_vecteur(main_factice(), "Left", 16 / 9, symetriser=True)

    # la geometrie coincide une fois la main gauche retournee...
    assert np.allclose(np.abs(droite[:-1]), np.abs(gauche[:-1]), atol=1e-5)
    # ...mais la lateralite reste lisible dans la derniere valeur
    assert droite[-1] == 1.0 and gauche[-1] == -1.0
    assert droite.shape == (TAILLE_VECTEUR,)


def test_lateralite_corrigee_en_vue_selfie():
    """Image miroitee: MediaPipe annonce l'inverse de la vraie main."""
    assert lateralite_reelle("Left", image_miroir=True) == "Right"
    assert lateralite_reelle("Left", image_miroir=False) == "Left"


# --- mouvements -------------------------------------------------------------

def jouer(deplacement: float, axe: str = "x", taille: float = 0.2,
          pas: int = 12, dt: float = 0.03) -> list[str]:
    detecteur = DetecteurMouvement()
    detections = []
    for i in range(pas):
        avance = deplacement * i / (pas - 1)
        main = (
            main_factice(x=0.3 + avance, taille=taille) if axe == "x"
            else main_factice(y=0.2 + avance, taille=taille)
        )
        resultat = detecteur.mettre_a_jour(main, 16 / 9)
        if resultat:
            detections.append(resultat)
        time.sleep(dt)
    return detections


def test_balayages_detectes():
    assert jouer(+0.45) == [DROITE]
    assert jouer(-0.45) == [GAUCHE]
    assert jouer(+0.50, axe="y") == [BAS]


def test_main_immobile_ne_declenche_rien():
    assert jouer(0.0) == []
    assert jouer(+0.05) == []  # simple tremblement


def test_derive_lente_ignoree():
    """Meme amplitude mais etalee sur plus d'une seconde: pas un balayage."""
    assert jouer(+0.45, dt=0.12) == []


def test_detection_independante_de_la_distance():
    """Main deux fois plus loin, deplacement deux fois plus petit a l'ecran."""
    assert jouer(+0.22, taille=0.10) == [DROITE]


def test_main_perdue_ne_relie_pas_deux_apparitions():
    """Une main qui disparait puis reapparait ailleurs n'est pas un balayage."""
    detecteur = DetecteurMouvement()
    for i in range(6):
        detecteur.mettre_a_jour(main_factice(x=0.1 + i * 0.01), 16 / 9)
        time.sleep(0.02)
    detecteur.mettre_a_jour(None, 16 / 9)
    assert detecteur.mettre_a_jour(main_factice(x=0.9), 16 / 9) is None
