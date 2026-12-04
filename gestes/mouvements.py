"""Detection de mouvements: balayages de la main dans l'air.

Un geste statique est une pose sur une seule image. Un mouvement, lui,
n'existe que dans le temps: aucune photo isolee ne contient l'information
"la main va vers la droite". On suit donc le poignet sur une fenetre de
quelques dixiemes de seconde et on regarde son deplacement.

Deux details font toute la difference entre un detecteur utilisable et un
detecteur qui se declenche tout seul:

- le deplacement est mesure en largeurs de main, pas en pixels. Sans cela
  le meme balayage est detecte pres de la camera et rate a deux metres;
- on exige une vitesse minimale et une direction dominante, pour ne pas
  confondre un balayage avec une main qui derive lentement.

Aucun entrainement n'est necessaire ici: la geometrie suffit, et il n'y a
pas de dataset a trouver pour ca.
"""

from __future__ import annotations

import time
from collections import deque

import numpy as np

from gestes.features import POIGNET

GAUCHE = "swipe_gauche"
DROITE = "swipe_droite"
HAUT = "swipe_haut"
BAS = "swipe_bas"

MESSAGES = {
    GAUCHE: "<- Balayage gauche",
    DROITE: "Balayage droite ->",
    HAUT: "^ Balayage haut",
    BAS: "v Balayage bas",
}


class DetecteurMouvement:
    """Detecte un balayage a partir de la trajectoire du poignet.

    Parametres:
        fenetre: duree d'observation, en secondes.
        distance_min: deplacement minimal, en largeurs de main.
        dominance: a quel point la direction principale doit l'emporter
            sur l'autre axe (1.5 = au moins 50 % de plus).
        repos: silence impose apres une detection, en secondes.
    """

    def __init__(
        self,
        fenetre: float = 0.5,
        distance_min: float = 1.2,
        dominance: float = 1.5,
        repos: float = 0.6,
    ):
        self.fenetre = fenetre
        self.distance_min = distance_min
        self.dominance = dominance
        self.repos = repos
        # (instant, x, y, taille de la main) pour chaque frame observee
        self.trace: deque[tuple[float, float, float, float]] = deque()
        self.prochain_possible = 0.0

    @staticmethod
    def _taille_main(landmarks, ratio_image: float) -> float:
        """Diagonale de la boite englobante, qui sert d'unite de mesure."""
        xs = np.array([lm.x for lm in landmarks]) * ratio_image
        ys = np.array([lm.y for lm in landmarks])
        return float(np.hypot(np.ptp(xs), np.ptp(ys)))

    def mettre_a_jour(self, landmarks, ratio_image: float = 1.0) -> str | None:
        """Ajoute une frame et retourne la direction detectee, s'il y en a une."""
        maintenant = time.monotonic()

        if landmarks is None:
            # Main perdue: on vide, sinon on relierait deux apparitions
            # eloignees en un faux balayage.
            self.trace.clear()
            return None

        taille = self._taille_main(landmarks, ratio_image)
        if taille < 1e-6:
            return None
        self.trace.append(
            (maintenant,
             landmarks[POIGNET].x * ratio_image,
             landmarks[POIGNET].y,
             taille)
        )

        while self.trace and maintenant - self.trace[0][0] > self.fenetre:
            self.trace.popleft()

        if len(self.trace) < 4 or maintenant < self.prochain_possible:
            return None

        t0, x0, y0, taille0 = self.trace[0]
        duree = maintenant - t0
        if duree < self.fenetre * 0.5:
            return None  # pas encore assez de recul pour juger

        # On rapporte le deplacement a la taille de la main: le resultat ne
        # depend plus de la distance a la camera.
        reference = (taille0 + taille) / 2
        dx = (self.trace[-1][1] - x0) / reference
        dy = (self.trace[-1][2] - y0) / reference

        if abs(dx) >= abs(dy) * self.dominance:
            direction = DROITE if dx > 0 else GAUCHE
            amplitude = abs(dx)
        elif abs(dy) >= abs(dx) * self.dominance:
            direction = BAS if dy > 0 else HAUT
            amplitude = abs(dy)
        else:
            return None  # mouvement diagonal: trop ambigu pour trancher

        if amplitude < self.distance_min:
            return None

        self.prochain_possible = maintenant + self.repos
        self.trace.clear()
        return direction
