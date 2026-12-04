"""Reconnaissance de gestes en temps reel sur le flux de la webcam.

Deux modes:

  --pre-entraine  utilise le modele livre par MediaPipe. Il connait deja 7
                  gestes et ne demande aucun entrainement. C'est le mode a
                  essayer en premier.

  --modele FICHIER  utilise le classifieur entraine par gestes.train, pour
                  des gestes que le modele pre-entraine ne connait pas.

Dans les deux cas la lateralite de la main est donnee gratuitement par
MediaPipe: distinguer "main ouverte gauche" de "main ouverte droite" ne
demande aucun apprentissage.

Usage:
    python -m gestes.live --pre-entraine
    python -m gestes.live --modele models/gestes.joblib
"""

from __future__ import annotations

import argparse
import time
from collections import deque
from pathlib import Path

import cv2
import joblib
import mediapipe as mp
import numpy as np

from gestes.config import (
    ACTIONS,
    CLASSE_NEUTRE,
    GESTURE_RECOGNIZER,
    HAND_LANDMARKER,
    MODELE_GESTES,
)
from gestes.features import (
    CONNEXIONS,
    VERSION_FEATURES,
    construire_vecteur,
    lateralite_reelle,
)
from gestes.mouvements import MESSAGES as MESSAGES_MOUVEMENT
from gestes.mouvements import DetecteurMouvement
from gestes.camera import fenetre_fermee
from gestes.suivi import attribuer_cles

VERT = (0, 220, 0)
BLANC = (255, 255, 255)
ROUGE = (0, 0, 255)


class Detection:
    """Une main detectee sur une frame, avec le geste reconnu."""

    def __init__(self, landmarks, main: str, geste: str, score: float):
        self.landmarks = landmarks
        self.main = main
        self.geste = geste
        self.score = score

    @property
    def libelle(self) -> str:
        cote = "G" if self.main == "Left" else "D"
        return f"{self.geste} ({cote}) {self.score:.2f}"


class BackendPreEntraine:
    """Modele de gestes pret a l'emploi de MediaPipe."""

    nom = "pre-entraine"

    def __init__(self, mains: int, miroir: bool):
        self.miroir = miroir
        options = mp.tasks.vision.GestureRecognizerOptions(
            base_options=mp.tasks.BaseOptions(
                model_asset_path=str(GESTURE_RECOGNIZER)
            ),
            running_mode=mp.tasks.vision.RunningMode.VIDEO,
            num_hands=mains,
        )
        self.moteur = mp.tasks.vision.GestureRecognizer.create_from_options(options)

    def detecter(self, mp_image, horodatage_ms: int, ratio: float) -> list[Detection]:
        resultat = self.moteur.recognize_for_video(mp_image, horodatage_ms)
        detections = []
        for i, landmarks in enumerate(resultat.hand_landmarks):
            gestes = resultat.gestures[i]
            if not gestes:
                continue
            detections.append(
                Detection(
                    landmarks,
                    lateralite_reelle(
                        resultat.handedness[i][0].category_name, self.miroir
                    ),
                    gestes[0].category_name,
                    gestes[0].score,
                )
            )
        return detections

    def fermer(self) -> None:
        self.moteur.close()


class BackendCustom:
    """Landmarks MediaPipe + notre classifieur scikit-learn."""

    nom = "custom"

    def __init__(self, chemin_modele: Path, mains: int, miroir: bool):
        paquet = joblib.load(chemin_modele)
        if paquet["version_features"] != VERSION_FEATURES:
            raise SystemExit(
                f"{chemin_modele} a ete entraine avec des features en version "
                f"{paquet['version_features']}, le code est en version "
                f"{VERSION_FEATURES}. Reentraine le modele."
            )
        self.modele = paquet["modele"]
        self.classes = paquet["classes"]
        self.symetrise = paquet["symetrise"]
        self.miroir = miroir

        options = mp.tasks.vision.HandLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(
                model_asset_path=str(HAND_LANDMARKER)
            ),
            running_mode=mp.tasks.vision.RunningMode.VIDEO,
            num_hands=mains,
        )
        self.moteur = mp.tasks.vision.HandLandmarker.create_from_options(options)

    def detecter(self, mp_image, horodatage_ms: int, ratio: float) -> list[Detection]:
        resultat = self.moteur.detect_for_video(mp_image, horodatage_ms)
        if not resultat.hand_landmarks:
            return []

        mains = [
            lateralite_reelle(h[0].category_name, self.miroir)
            for h in resultat.handedness
        ]
        # Un seul appel au classifieur pour toutes les mains de la frame.
        X = np.stack([
            construire_vecteur(landmarks, main, ratio, self.symetrise)
            for landmarks, main in zip(resultat.hand_landmarks, mains)
        ])
        probas = self.modele.predict_proba(X)
        indices = probas.argmax(axis=1)

        return [
            Detection(
                landmarks,
                main,
                str(self.modele.classes_[indice]),
                float(proba[indice]),
            )
            for landmarks, main, proba, indice in zip(
                resultat.hand_landmarks, mains, probas, indices
            )
        ]

    def fermer(self) -> None:
        self.moteur.close()


class Declencheur:
    """Decide quand declencher une action.

    Deux garde-fous, parce qu'une prediction par frame donne un flot de
    declenchements parasites pendant que la main se met en place:

    - un vote majoritaire sur les dernieres frames: le geste doit etre
      stable, pas juste apparu une fois;
    - un temps de repos apres chaque declenchement, en secondes et non en
      nombre de frames (un compteur de frames se comporte differemment
      selon la machine et la webcam).

    Un meme geste peut etre redeclenche, mais seulement apres etre passe
    par autre chose: on ne spamme pas tant que la main ne bouge pas.
    """

    def __init__(self, seuil: float, fenetre: int = 5, repos: float = 1.0):
        self.seuil = seuil
        self.repos = repos
        self.historique: deque[str | None] = deque(maxlen=fenetre)
        self.dernier_declenche: str | None = None
        self.prochain_possible = 0.0

    def stable(self) -> str | None:
        """Geste majoritaire sur la fenetre, s'il domine vraiment."""
        if len(self.historique) < self.historique.maxlen:
            return None
        gestes = [g for g in self.historique if g is not None]
        if not gestes:
            return None
        candidat = max(set(gestes), key=gestes.count)
        majorite = (self.historique.maxlen // 2) + 1
        return candidat if gestes.count(candidat) >= majorite else None

    def mettre_a_jour(self, detection: Detection | None) -> str | None:
        """Ajoute une frame et retourne le message a jouer, s'il y en a un."""
        if detection is None or detection.score < self.seuil:
            self.historique.append(None)
        else:
            self.historique.append(detection.geste)

        geste = self.stable()
        if geste is None or geste == CLASSE_NEUTRE:
            # Main retiree ou geste neutre: on rearme pour le prochain coup.
            if geste is None and all(g is None for g in self.historique):
                self.dernier_declenche = None
            return None

        if geste == self.dernier_declenche or geste not in ACTIONS:
            return None
        if time.monotonic() < self.prochain_possible:
            return None

        self.dernier_declenche = geste
        self.prochain_possible = time.monotonic() + self.repos
        return ACTIONS[geste]


def dessiner_main(image: np.ndarray, landmarks) -> None:
    hauteur, largeur = image.shape[:2]
    points = [(int(lm.x * largeur), int(lm.y * hauteur)) for lm in landmarks]
    for depart, arrivee in CONNEXIONS:
        cv2.line(image, points[depart], points[arrivee], VERT, 2)
    for point in points:
        cv2.circle(image, point, 4, BLANC, -1)


def dessiner_hud(
    image: np.ndarray, lignes: list[tuple[str, tuple[int, int, int]]]
) -> None:
    for i, (texte, couleur) in enumerate(lignes):
        position = (12, 34 + i * 32)
        # Contour noir, pour rester lisible sur un fond clair.
        cv2.putText(image, texte, position, cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                    (0, 0, 0), 4, cv2.LINE_AA)
        cv2.putText(image, texte, position, cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                    couleur, 2, cv2.LINE_AA)


FENETRE = "Reconnaissance de gestes (Echap ou q pour quitter)"


class EtatMain:
    """Ce dont on se souvient d'une main d'une frame a l'autre."""

    def __init__(self, seuil: float, fenetre: int, repos: float, mouvements: bool):
        self.declencheur = Declencheur(seuil, fenetre, repos)
        self.mouvement = DetecteurMouvement() if mouvements else None


def boucle(backend, camera: cv2.VideoCapture, creer_etat, miroir: bool,
           plusieurs_mains: bool, seuil: float) -> None:
    debut = time.monotonic()
    instant_frame = debut
    fps = 0.0
    dernier_message = ""
    instant_message = 0.0
    etats: dict[str, EtatMain] = {}

    while True:
        ok, image = camera.read()
        if not ok:
            print("flux video interrompu")
            break

        if miroir:
            image = cv2.flip(image, 1)

        hauteur, largeur = image.shape[:2]
        ratio = largeur / hauteur
        mp_image = mp.Image(
            image_format=mp.ImageFormat.SRGB,
            # OpenCV fournit du BGR et MediaPipe attend du RGB. Sans cette
            # conversion, rouge et bleu sont inverses et la detection chute.
            data=cv2.cvtColor(image, cv2.COLOR_BGR2RGB),
        )

        # Horodatage reel et croissant. Un compteur de frames x 33 ms suppose
        # une webcam a exactement 30 fps et desynchronise le suivi des que
        # le debit varie.
        horodatage_ms = int((time.monotonic() - debut) * 1000)

        detections = backend.detecter(mp_image, horodatage_ms, ratio)

        # FPS de la boucle complete (capture + inference + affichage),
        # lisse pour ne pas clignoter a chaque frame.
        maintenant = time.monotonic()
        duree = maintenant - instant_frame
        instant_frame = maintenant
        if duree > 0:
            fps = 0.9 * fps + 0.1 / duree if fps else 1.0 / duree

        for detection in detections:
            dessiner_main(image, detection.landmarks)

        # Chaque main a sa propre memoire. Une main qui disparait recoit
        # None, ce qui vide son historique et la rearme.
        cles = attribuer_cles(
            [d.main for d in detections],
            [d.landmarks[0].x for d in detections],
            miroir,
        )
        par_cle = dict(zip(cles, detections))
        for cle in par_cle.keys() - etats.keys():
            etats[cle] = creer_etat()

        messages = []
        for cle, etat in etats.items():
            detection = par_cle.get(cle)
            cote = "gauche" if cle == "Left" else "droite"

            message = etat.declencheur.mettre_a_jour(detection)
            if etat.mouvement is not None:
                direction = etat.mouvement.mettre_a_jour(
                    detection.landmarks if detection else None, ratio
                )
                # Un balayage prime sur la pose: pendant le mouvement la main
                # garde la meme forme, c'est le deplacement qui porte le sens.
                if direction:
                    message = MESSAGES_MOUVEMENT[direction]
            if message:
                messages.append(f"{message} ({cote})" if plusieurs_mains else message)

        for message in messages:
            print(message, flush=True)
            dernier_message = message
            instant_message = time.monotonic()

        lignes = [(f"{backend.nom} | {fps:4.1f} fps", BLANC)]
        for cle, detection in sorted(par_cle.items()):
            couleur = VERT if detection.score >= seuil else ROUGE
            lignes.append((detection.libelle, couleur))
        if dernier_message and time.monotonic() - instant_message < 1.5:
            lignes.append((f"> {dernier_message}", VERT))
        dessiner_hud(image, lignes)

        cv2.imshow(FENETRE, image)
        if cv2.waitKey(1) & 0xFF in (27, ord("q")) or fenetre_fermee(FENETRE):
            break


def main(argv: list[str] | None = None) -> int:
    parseur = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    groupe = parseur.add_mutually_exclusive_group()
    groupe.add_argument("--pre-entraine", action="store_true",
                        help="utilise le modele de gestes livre par MediaPipe")
    groupe.add_argument("--modele", type=Path, default=None,
                        help=f"classifieur entraine (defaut: {MODELE_GESTES})")
    parseur.add_argument("--camera", type=int, default=0)
    parseur.add_argument("--mains", type=int, default=2,
                         help="nombre de mains suivies (defaut: 2)")
    parseur.add_argument("--seuil", type=float, default=0.6,
                         help="confiance minimale pour declencher (defaut: 0.6)")
    parseur.add_argument("--fenetre", type=int, default=5,
                         help="frames de vote pour valider un geste (defaut: 5)")
    parseur.add_argument("--repos", type=float, default=1.0,
                         help="secondes de repos entre deux actions (defaut: 1.0)")
    parseur.add_argument("--mouvements", action="store_true",
                         help="detecte aussi les balayages de la main "
                              "(gauche, droite, haut, bas)")
    parseur.add_argument("--sans-miroir", action="store_true",
                         help="ne pas retourner l'image (desactive la vue "
                              "selfie; la lateralite reste correcte)")
    args = parseur.parse_args(argv)

    miroir = not args.sans_miroir

    if args.pre_entraine:
        if not GESTURE_RECOGNIZER.exists():
            raise SystemExit(f"modele manquant: {GESTURE_RECOGNIZER}\n"
                             "Lance: bash scripts/download_models.sh")
        backend = BackendPreEntraine(args.mains, miroir)
    else:
        chemin = args.modele or MODELE_GESTES
        if not chemin.exists():
            raise SystemExit(
                f"modele manquant: {chemin}\n"
                "Entraine-le (voir le README) ou essaie d'abord:\n"
                "  python -m gestes.live --pre-entraine"
            )
        if not HAND_LANDMARKER.exists():
            raise SystemExit(f"modele manquant: {HAND_LANDMARKER}\n"
                             "Lance: bash scripts/download_models.sh")
        backend = BackendCustom(chemin, args.mains, miroir)

    camera = cv2.VideoCapture(args.camera)
    if not camera.isOpened():
        raise SystemExit(f"impossible d'ouvrir la camera {args.camera}")

    def creer_etat() -> EtatMain:
        return EtatMain(args.seuil, args.fenetre, args.repos, args.mouvements)

    try:
        boucle(backend, camera, creer_etat, miroir, args.mains > 1, args.seuil)
    except KeyboardInterrupt:
        pass
    finally:
        camera.release()
        cv2.destroyAllWindows()
        backend.fermer()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
