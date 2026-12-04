"""Filtre "cadre": la zone dessinee par tes mains passe en negatif.

Tendance TikTok: on forme un L avec le pouce et l'index, et l'interieur du
triangle ainsi dessine s'inverse. Avec deux mains, la forme s'agrandit.

Quelle forme, avec quelles mains? C'est decide automatiquement, d'apres ce
qui est visible et la pose de chaque main:

  1 main en L                     triangle: bout du pouce, bout de l'index et
                                  le coin du L
  2 mains en L                    enveloppe des deux L (cadre rectangulaire
                                  quand on place les coins en diagonale);
                                  mains ecartees = grande zone, voire tout
                                  l'ecran
  1 main en L + 1 main en pince   triangle: pouce et index du L, plus le point
                                  de pincement de l'autre main
  tout autre cas                  rien ne bouge (pas de faux declenchement)

Une main "en L" a le pouce et l'index tendus, ecartes, et les trois autres
doigts replies. Une "pince" a le bout du pouce contre le bout de l'index.

Usage:
    python main.py forme
    python -m gestes.forme --image photo.jpg --sortie resultat.png
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np

from gestes.camera import LecteurCamera, fenetre_fermee
from gestes.config import HAND_LANDMARKER
from gestes.features import CONNEXIONS

POIGNET, POUCE_MCP, POUCE_IP, POUCE_BOUT = 0, 2, 3, 4
INDEX_MCP, INDEX_PIP, INDEX_BOUT = 5, 6, 8
MAJEUR_MCP = 9
AUTRES_DOIGTS = ((12, 10), (16, 14), (20, 18))  # (bout, articulation PIP)

# Tout est exprime en multiples de la taille de la main (poignet -> base du
# majeur), donc identique que la main soit pres ou loin de la camera.
PINCE_MAX = 0.45
INDEX_TENDU_MIN = 1.5
POUCE_ECARTE_MIN = 0.7
DOIGT_REPLIE_MAX = 1.45
ANGLE_L = (35.0, 150.0)
COIN_MAX = 2.5

FENETRE = "Cadre negatif (Echap ou q pour quitter)"
AIRE_MIN = 0.004  # fraction de l'image en dessous de laquelle on ignore la forme
DUREE_OUVERTURE = 0.15
GRACE_MAIN = 0.35  # secondes pendant lesquelles on garde une main perdue
GRACE_SORTIE = 20.0  # idem pour une main sortie du cadre: elle peut revenir
MARGE_BORD = 0.04  # fraction de l'image: en dessous, la main "touche" le bord
MAX_PISTES = 2

# Modele de camera pour passer des pixels a des centimetres. Les valeurs n'ont
# pas besoin d'etre exactes: une webcam courante a ~65 degres de champ
# horizontal, et du poignet a la base du majeur on compte ~9,5 cm.
FOCALE = 0.8  # en largeurs d'image
PAUME_CM = 9.5
MAILLAGE = 8  # cellules par cote de la feuille
LUMIERE = np.array([-0.35, -0.45, -0.82])
LUMIERE = LUMIERE / np.linalg.norm(LUMIERE)
ECLAIRAGE_MIN = 0.78  # luminosite d'une feuille vue par la tranche
LISERE = 0.30  # opacite du liseré clair sur le bord de la feuille
CONFIRME_ENTREE = 2  # images consecutives pour reconnaitre un L / une pince
CONFIRME_SORTIE = 4  # images consecutives pour admettre qu'on n'est plus en L


def _d(a, b) -> float:
    return float(np.linalg.norm(a - b))


def taille_main(pts: np.ndarray) -> float:
    return max(_d(pts[POIGNET], pts[MAJEUR_MCP]), 1e-6)


def est_pince(pts: np.ndarray, tolerance: float = 1.0) -> bool:
    return _d(pts[POUCE_BOUT], pts[INDEX_BOUT]) < \
        PINCE_MAX * tolerance * taille_main(pts)


def raison_non_L(pts: np.ndarray, tolerance: float = 1.0) -> str | None:
    """Pourquoi la main n'est pas un L (None si c'en est un).

    `tolerance` > 1 assouplit tous les seuils: on s'en sert pour une main
    qui etait deja en L, afin qu'un doigt qui bouge d'un millimetre ne
    fasse pas clignoter la forme (hysteresis)."""
    s = taille_main(pts)
    if _d(pts[INDEX_BOUT], pts[POIGNET]) < INDEX_TENDU_MIN / tolerance * s:
        return "index pas assez tendu"
    if _d(pts[POUCE_BOUT], pts[INDEX_MCP]) < POUCE_ECARTE_MIN / tolerance * s:
        return "pouce pas assez ecarte"

    replies = sum(_d(pts[b], pts[POIGNET]) < DOIGT_REPLIE_MAX * tolerance * s
                  for b, _ in AUTRES_DOIGTS)
    if replies < 1:
        return "replie les autres doigts"

    v1 = pts[INDEX_BOUT] - pts[INDEX_MCP]
    v2 = pts[POUCE_BOUT] - pts[POUCE_MCP]
    cos = np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2) + 1e-9)
    angle = np.degrees(np.arccos(np.clip(cos, -1.0, 1.0)))
    if not ANGLE_L[0] / tolerance <= angle <= ANGLE_L[1] * min(tolerance, 1.15):
        return "ecarte pouce et index"
    return None


def est_L(pts: np.ndarray, tolerance: float = 1.0) -> bool:
    return raison_non_L(pts, tolerance) is None


def classer(pts: np.ndarray, avant: str = "autre") -> str:
    """"L", "pince" ou "autre". La pose precedente donne un peu de marge."""
    tol = 1.25 if avant != "autre" else 1.0
    if avant == "pince" and est_pince(pts, tol):
        return "pince"
    if est_L(pts, tol if avant == "L" else 1.0):
        return "L"
    if est_pince(pts, tol if avant == "pince" else 1.0):
        return "pince"
    return "autre"


def etat_main(pts: np.ndarray) -> str:
    pose = classer(pts)
    return {"pince": "pince", "L": "L"}.get(pose) or raison_non_L(pts) or "?"


def coin_L(pts: np.ndarray) -> np.ndarray:
    """Sommet de l'angle droit: intersection de la droite du pouce et de
    celle de l'index. Cette intersection devient tres instable quand les
    deux droites sont presque paralleles, donc on la garde au plus a une
    taille de main du creux entre les deux doigts."""
    pts = pts[:, :2]
    creux = (pts[POUCE_MCP] + pts[INDEX_MCP]) / 2
    p, r = pts[POUCE_MCP], pts[POUCE_BOUT] - pts[POUCE_MCP]
    q, t = pts[INDEX_MCP], pts[INDEX_BOUT] - pts[INDEX_MCP]
    det = r[0] * t[1] - r[1] * t[0]
    if abs(det) < 1e-6 * max(np.dot(r, r), 1e-9):
        return creux
    u = ((q[0] - p[0]) * t[1] - (q[1] - p[1]) * t[0]) / det
    coin = p + u * r
    ecart = coin - creux
    limite = _d(pts[POIGNET], pts[MAJEUR_MCP])
    n = np.linalg.norm(ecart)
    if n > limite:
        coin = creux + ecart * (limite / n)
    return coin


def point_pince(pts: np.ndarray) -> np.ndarray:
    return (pts[POUCE_BOUT, :2] + pts[INDEX_BOUT, :2]) / 2


def position(pts: np.ndarray, role: str) -> np.ndarray:
    """Position a l'ecran du point de la main qui sert d'ancre."""
    if role == "pouce":
        return pts[POUCE_BOUT, :2]
    if role == "index":
        return pts[INDEX_BOUT, :2]
    if role == "coin":
        return coin_L(pts)
    return point_pince(pts)


def position_px3(pts: np.ndarray, role: str) -> np.ndarray:
    """(x, y, z) en pixels de l'ancre; z vaut 0 si les landmarks n'en ont pas."""
    xy = position(pts, role)
    if pts.shape[1] < 3:
        return np.array([xy[0], xy[1], 0.0], np.float32)
    ids = {"pouce": (POUCE_BOUT,), "index": (INDEX_BOUT,),
           "coin": (POUCE_MCP, INDEX_MCP),
           "pince": (POUCE_BOUT, INDEX_BOUT)}[role]
    return np.array([xy[0], xy[1], pts[list(ids), 2].mean()], np.float32)


def vers_cm(p_px3: np.ndarray, taille_px: float, largeur: int, hauteur: int):
    """Point (x, y, z en pixels) -> position (X, Y, Z) en cm devant la camera.

    La distance de la main vient de sa taille a l'ecran (plus elle parait
    grande, plus elle est pres). C'est ce qui permet de comparer deux mains,
    dont la profondeur MediaPipe est relative a leur propre poignet."""
    f = FOCALE * largeur
    z = max((f + p_px3[2]) * PAUME_CM / max(taille_px, 1e-6), 5.0)
    return np.array([(p_px3[0] - largeur / 2) * z / f,
                     (p_px3[1] - hauteur / 2) * z / f, z], np.float32)


def vers_ecran(p_cm: np.ndarray, largeur: int, hauteur: int) -> np.ndarray:
    f = FOCALE * largeur
    z = np.maximum(p_cm[..., 2:3], 5.0)
    return p_cm[..., :2] * f / z + np.array([largeur / 2, hauteur / 2])


def eclairage(normale: np.ndarray) -> float:
    n = normale / (np.linalg.norm(normale) + 1e-9)
    face = min(abs(float(n @ LUMIERE)) / abs(LUMIERE[2]), 1.0)
    return ECLAIRAGE_MIN + (1 - ECLAIRAGE_MIN) * face


def feuille(coins_cm: list[np.ndarray], largeur: int, hauteur: int):
    """La forme comme un objet: une feuille tendue entre les coins, dans
    l'espace. Retourne (cellules a l'ecran, luminosite de chaque cellule,
    contour a l'ecran), les cellules classees du fond vers l'avant.

    Avec 4 coins, la feuille est une surface qui epouse leur position: si une
    main s'approche ou tourne, la surface se vrille et la perspective
    s'applique (le cote proche parait plus grand). Avec 3 coins elle reste
    plane."""
    c = np.asarray(coins_cm, np.float32)
    if len(c) == 3:
        normale = np.cross(c[1] - c[0], c[2] - c[0])
        ecran = vers_ecran(c, largeur, hauteur)
        return [ecran], [eclairage(normale)], ecran

    n = MAILLAGE
    u = np.linspace(0, 1, n + 1, dtype=np.float32)
    uu, vv = np.meshgrid(u, u, indexing="ij")
    # surface bilineaire entre les 4 coins pris dans l'ordre du contour
    grille = ((1 - uu) * (1 - vv))[..., None] * c[0] + (uu * (1 - vv))[..., None] * c[1] \
        + (uu * vv)[..., None] * c[2] + ((1 - uu) * vv)[..., None] * c[3]
    ecran = vers_ecran(grille, largeur, hauteur)

    cellules, ombres, profondeurs = [], [], []
    for i in range(n):
        for j in range(n):
            normale = np.cross(grille[i + 1, j] - grille[i, j],
                               grille[i, j + 1] - grille[i, j])
            cellules.append(np.array([ecran[i, j], ecran[i + 1, j],
                                      ecran[i + 1, j + 1], ecran[i, j + 1]]))
            ombres.append(eclairage(normale))
            profondeurs.append(grille[i:i + 2, j:j + 2, 2].mean())
    ordre = np.argsort(profondeurs)[::-1]  # le plus loin d'abord
    contour = vers_ecran(c, largeur, hauteur)
    return [cellules[k] for k in ordre], [ombres[k] for k in ordre], contour


def choisir_ancres(poses: list[str], libre: bool = False):
    """Decide quelles mains dessinent la forme, et avec quel doigt chaque coin.

    Retourne ([(indice_main, role), ...], nom) ou (None, raison)."""
    if not poses:
        return None, "aucune main"
    if libre:
        poses = ["L"] * len(poses)
    en_L = [i for i, p in enumerate(poses) if p == "L"]
    pinces = [i for i, p in enumerate(poses) if p == "pince"]

    if len(en_L) >= 2:
        a, b = en_L[:2]
        return [(a, "pouce"), (a, "index"), (b, "pouce"), (b, "index")], \
            "2 mains en L"
    if len(en_L) == 1 and pinces:
        return [(en_L[0], "pouce"), (en_L[0], "index"), (pinces[0], "pince")], \
            "L + pince"
    if len(en_L) == 1:
        i = en_L[0]
        return [(i, "pouce"), (i, "index"), (i, "coin")], "1 main en L"
    return None, "forme les doigts en L"


def points_de_la_forme(mains: list[np.ndarray], libre: bool = False,
                       poses: list[str] | None = None):
    """Points de la forme pour des mains donnees (tableaux (21, 2 ou 3) en
    pixels). Retourne (points, nom) ou (None, raison)."""
    if poses is None:
        poses = [classer(m) for m in mains]
    ancres, nom = choisir_ancres(poses, libre)
    if ancres is None:
        return None, nom
    return [position(mains[i], role) for i, role in ancres], nom


def ordre_sans_croisement(points: list[np.ndarray]) -> list[int]:
    """Ordre des 4 coins qui donne le contour le plus court, donc un
    quadrilatere qui ne se croise pas. Choisi une fois, au moment ou la forme
    se cree, puis garde: chaque coin reste attache a son doigt."""
    candidats = ([0, 1, 2, 3], [0, 1, 3, 2], [0, 2, 1, 3])

    def perimetre(ordre):
        return sum(_d(points[ordre[k]], points[ordre[(k + 1) % 4]])
                   for k in range(4))

    return list(min(candidats, key=perimetre))


def morceaux(points: list[np.ndarray]) -> list[np.ndarray]:
    """Decoupe la forme en triangles.

    Un quadrilatere dont les coins suivent les doigts peut se creuser ou se
    replier selon les positions des mains. Le decouper en deux triangles le
    long d'une diagonale donne cet effet de feuille pliee, que le quadrilatere
    soit convexe, creux ou croise."""
    pts = [np.asarray(p, np.float32) for p in points]
    if len(pts) == 3:
        return [np.array(pts)]

    def vecto(i):
        u, v = pts[i] - pts[i - 1], pts[(i + 1) % 4] - pts[i]
        return u[0] * v[1] - u[1] * v[0]

    signes = [vecto(i) > 0 for i in range(4)]
    minoritaires = [i for i in range(4) if signes.count(signes[i]) == 1]
    if len(minoritaires) == 1:  # un coin rentrant: la diagonale part de lui
        d = minoritaires[0]
    else:
        d = 0 if _d(pts[0], pts[2]) <= _d(pts[1], pts[3]) else 1
    return [np.array([pts[d], pts[(d + 1) % 4], pts[(d + 2) % 4]]),
            np.array([pts[(d + 2) % 4], pts[(d + 3) % 4], pts[d]])]


def aire(pieces: list[np.ndarray]) -> float:
    return sum(float(cv2.contourArea(m.astype(np.float32))) for m in pieces)


def appliquer_negatif(image: np.ndarray, pieces, ombres=None,
                      contour: np.ndarray | None = None) -> np.ndarray:
    """Inverse (255 - pixel) l'interieur de polygones, bords adoucis. Modifie
    `image` en place et la retourne.

    `ombres`: luminosite (0-1) de chaque polygone, dans l'ordre de dessin (le
    dernier recouvre les autres). `contour`: trace un liseré clair autour."""
    if isinstance(pieces, np.ndarray) and pieces.ndim == 2:
        pieces = [pieces]
    ombres = [1.0] * len(pieces) if ombres is None else ombres
    hauteur, largeur = image.shape[:2]
    tout = np.clip(np.concatenate(pieces), -4000, 8000)
    x0, y0 = np.floor(tout.min(axis=0)).astype(int)
    x1, y1 = np.ceil(tout.max(axis=0)).astype(int)
    x0, y0 = max(x0, 0), max(y0, 0)
    x1, y1 = min(x1 + 1, largeur), min(y1 + 1, hauteur)
    if x1 <= x0 or y1 <= y0:
        return image

    # On dessine au double de la resolution puis on reduit: les bords sont
    # lisses et les cellules voisines ne laissent pas de fines coutures.
    h, w = y1 - y0, x1 - x0
    carte = np.zeros((2 * h, 2 * w), np.uint8)
    for m, ombre in zip(pieces, ombres):
        decale = np.round((np.clip(m, -4000, 8000) - [x0, y0]) * 32)
        cv2.fillPoly(carte, [decale.astype(np.int32)],
                     int(round(1 + 254 * ombre)), shift=4)
    couverture = cv2.resize((carte > 0).astype(np.float32), (w, h),
                            interpolation=cv2.INTER_AREA)
    lumiere = cv2.resize(carte.astype(np.float32), (w, h),
                         interpolation=cv2.INTER_AREA)
    lumiere = lumiere / np.maximum(couverture, 1e-3) / 255.0

    zone = image[y0:y1, x0:x1]
    alpha = couverture[..., None]
    negatif = (255 - zone) * np.clip(lumiere, 0, 1)[..., None]
    zone[:] = (zone * (1 - alpha) + negatif * alpha).astype(np.uint8)

    if contour is not None:
        trait = zone.copy()
        cv2.polylines(trait, [np.round((contour - [x0, y0]) * 16).astype(np.int32)],
                      True, (255, 255, 255), 1, cv2.LINE_AA, shift=4)
        zone[:] = cv2.addWeighted(zone, 1 - LISERE, trait, LISERE, 0)
    return image


def touche_le_bord(pts: np.ndarray, largeur: int, hauteur: int,
                   marge: float = MARGE_BORD) -> bool:
    x, y = pts[:, 0], pts[:, 1]
    return bool(x.min() < marge * largeur or x.max() > (1 - marge) * largeur
                or y.min() < marge * hauteur or y.max() > (1 - marge) * hauteur)


class Filtre:
    """Filtre a frequence de coupure adaptative (principe du "1 euro filter").

    Main immobile: lissage fort, donc plus de tremblement. Main qui bouge
    vite: lissage faible, donc pas de trainee. Un lissage fixe oblige a
    choisir entre les deux."""

    def __init__(self, f_min: float = 1.5, beta: float = 3.0):
        self.f_min, self.beta = f_min, beta
        self.etat: np.ndarray | None = None

    def __call__(self, pts: np.ndarray, dt: float) -> np.ndarray:
        if self.etat is None or dt <= 0:
            self.etat = pts.copy()
            return self.etat
        taille = taille_main(self.etat)
        vitesse = float(np.mean(np.linalg.norm(pts - self.etat, axis=1))) \
            / taille / dt  # tailles de main par seconde
        coupure = self.f_min + self.beta * vitesse
        tau = 1.0 / (2 * np.pi * coupure)
        alpha = 1.0 / (1.0 + tau / dt)
        self.etat = alpha * pts + (1 - alpha) * self.etat
        return self.etat


class Piste:
    """Une main suivie d'une image a l'autre: landmarks lisses, pose stable,
    et survie un instant si la detection la perd.

    Pose stable: pour passer d'une pose a une autre, la nouvelle doit etre
    vue plusieurs images de suite (vite pour entrer en L, plus lentement pour
    en sortir). Un seul mauvais calcul n'allume ni n'eteint plus la forme."""

    def __init__(self, pts: np.ndarray):
        self.filtre = Filtre()
        self.pts = pts
        self.vitesse = np.zeros_like(pts)
        self.pose = "autre"
        self.candidate = "autre"
        self.compte = 0
        self.absente_depuis = 0.0
        self.au_bord = False
        self.perdue = False
        self.sortie = False

    def mettre_a_jour(self, pts: np.ndarray, dt: float,
                      au_bord: bool = False) -> None:
        avant = self.pts
        self.pts = self.filtre(pts, dt)
        if dt > 0:
            self.vitesse = 0.5 * self.vitesse + 0.5 * (self.pts - avant) / dt
        self.absente_depuis = 0.0
        self.perdue = self.sortie = False
        self.au_bord = au_bord

        # Main coupee par le bord: ses doigts sont devines, pas vus, donc la
        # pose calculee n'est pas fiable. On garde celle d'avant.
        if au_bord and self.pose != "autre":
            self.candidate, self.compte = self.pose, 0
            return

        vue = classer(self.pts, self.pose)
        if vue == self.pose:
            self.candidate, self.compte = vue, 0
            return
        self.compte = self.compte + 1 if vue == self.candidate else 1
        self.candidate = vue
        besoin = CONFIRME_ENTREE if vue != "autre" else CONFIRME_SORTIE
        if self.compte >= besoin:
            self.pose, self.compte = vue, 0

    def extrapoler(self, dt: float) -> None:
        """Main non detectee: on continue sur la lancee, en freinant, plutot
        que de la figer sur place puis la voir sauter au retour."""
        if not self.perdue:
            # Perdue au bord de l'image: elle est sortie du cadre, pas
            # "ratee". Elle continue d'exister hors de l'image.
            self.perdue, self.sortie = True, self.au_bord
        self.absente_depuis += dt
        self.vitesse *= 0.9 if self.sortie else 0.8
        self.pts = self.pts + self.vitesse * dt

    @property
    def expiree(self) -> bool:
        return self.absente_depuis > (GRACE_SORTIE if self.sortie else GRACE_MAIN)


def associer(pistes: list[Piste], mains: list[np.ndarray], portee: float):
    """Couple chaque main detectee a la piste dont le poignet est le plus
    proche (glouton). Retourne {indice_main: piste}."""
    candidats = sorted(
        (float(np.linalg.norm(m[POIGNET, :2] - pi.pts[POIGNET, :2])), i, j)
        for i, m in enumerate(mains) for j, pi in enumerate(pistes)
    )
    # Une main sortie du cadre peut reapparaitre n'importe ou.
    pris_m, pris_p, resultat = set(), set(), {}
    for distance, i, j in candidats:
        if i in pris_m or j in pris_p:
            continue
        if distance > portee * (4 if pistes[j].sortie else 1):
            continue
        pris_m.add(i)
        pris_p.add(j)
        resultat[i] = pistes[j]
    return resultat


class EffetCadre:
    def __init__(self, libre: bool = False, lisser: bool = True,
                 anime: bool = True):
        self.libre = libre
        self.anime = anime
        self.lisser = lisser
        self.pistes: list[Piste] = []
        self.dernier_instant: float | None = None
        self.ouverture = 0.0
        self.derniere = None
        self.ordre: list[tuple[int, str]] = []
        self.fige = False

    def reinitialiser(self) -> None:
        self.pistes.clear()
        self.ouverture, self.derniere, self.ordre = 0.0, None, []
        self.fige = False

    def _forme(self, actives: list[Piste], largeur: int, hauteur: int):
        """Coins de la forme, chacun attache a son doigt. Retourne
        (coins a l'ecran, coins en cm dans l'espace, nom)."""
        ancres, nom = choisir_ancres([pi.pose for pi in actives], self.libre)
        if ancres is None:
            self.fige = False
            return None, None, nom

        pos, pos3 = {}, {}
        for i, role in ancres:
            piste = actives[i]
            cle = (id(piste), role)
            pos[cle] = position(piste.pts, role)
            pos3[cle] = vers_cm(position_px3(piste.pts, role),
                                taille_main(piste.pts), largeur, hauteur)
        if len(pos) == 4:
            # L'ordre des coins est choisi quand la forme se cree (ou quand
            # les doigts concernes changent), puis il reste fige.
            if set(self.ordre) != set(pos) or not self.fige:
                self.fige = False
                cles = list(pos)
                perm = ordre_sans_croisement([pos[c] for c in cles])
                self.ordre = [cles[k] for k in perm]
            cles = self.ordre
        else:
            self.ordre, self.fige = [], False
            cles = list(pos)
        return [pos[c] for c in cles], [pos3[c] for c in cles], nom

    def traiter(self, image: np.ndarray, mains: list[np.ndarray],
                instant: float | None = None):
        """Applique l'effet sur `image`. Retourne (coins en cm ou None, texte)."""
        hauteur, largeur = image.shape[:2]
        instant = time.monotonic() if instant is None else instant
        dt = 0.0 if self.dernier_instant is None else instant - self.dernier_instant
        self.dernier_instant = instant

        lien = associer(self.pistes, mains, portee=0.3 * largeur)
        utilisees = set(map(id, lien.values()))
        nouvelles = []
        for i, m in enumerate(mains):
            piste = lien.get(i)
            if piste is None:
                piste = Piste(m)
                nouvelles.append(piste)
            piste.mettre_a_jour(m, dt if self.lisser else 0.0,
                                touche_le_bord(m, largeur, hauteur))

        # Une main que la detection ne voit plus est extrapolee; si elle
        # sortait du cadre, on la garde longtemps.
        gardees = []
        for piste in self.pistes:
            if id(piste) in utilisees:
                gardees.append(piste)
            else:
                piste.extrapoler(dt)
                if not piste.expiree:
                    gardees.append(piste)
        self.pistes = gardees + nouvelles
        while len(self.pistes) > MAX_PISTES:
            self.pistes.remove(max(self.pistes, key=lambda pi: pi.absente_depuis))

        actives = sorted(self.pistes, key=lambda pi: pi.pts[POIGNET, 0])
        coins, coins3, nom = self._forme(actives, largeur, hauteur)

        # Une forme deja etablie peut passer par une aire nulle quand on la
        # plie; seule une forme naissante trop petite est ecartee (tremblement).
        if coins is not None and not self.fige \
                and aire(morceaux(coins)) < AIRE_MIN * largeur * hauteur:
            coins3, nom = None, "forme trop petite"
        elif coins is None:
            coins3 = None

        # La forme s'ouvre et se ferme en ~0,15 s au lieu d'apparaitre d'un coup.
        pas = dt / DUREE_OUVERTURE if dt > 0 and self.anime else 1.0
        self.ouverture = min(1.0, self.ouverture + pas) if coins3 is not None \
            else max(0.0, self.ouverture - pas)
        if coins3 is not None and self.ouverture >= 1.0:
            self.fige = True
        if coins3 is None and self.ouverture > 0:
            coins3 = self.derniere
        if coins3 is not None:
            self.derniere = coins3
            centre = np.mean(coins3, axis=0)
            facteur = self.ouverture * (2 - self.ouverture)  # freine a la fin
            if facteur > 0.02:
                reduits = [centre + (c - centre) * facteur for c in coins3]
                cellules, ombres, contour = feuille(reduits, largeur, hauteur)
                appliquer_negatif(image, cellules, ombres, contour)
        return (coins3 if self.ouverture > 0 else None), nom


def creer_moteur(mode, mains: int = 2):
    options = mp.tasks.vision.HandLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(HAND_LANDMARKER)),
        running_mode=mode,
        num_hands=mains,
        # Seuils plus bas que les 0.5 par defaut: une main un peu penchee ou
        # floue est gardee au lieu d'etre perdue puis retrouvee.
        min_hand_detection_confidence=0.4,
        min_hand_presence_confidence=0.4,
        min_tracking_confidence=0.4,
    )
    return mp.tasks.vision.HandLandmarker.create_from_options(options)


def mains_en_pixels(resultat, largeur: int, hauteur: int) -> list[np.ndarray]:
    """Tableaux (21, 3): x et y en pixels, z (profondeur relative, meme echelle
    que x chez MediaPipe) en pixels aussi. Les poses se jugent en 3D: une main
    tournee vers la camera raccourcit ses doigts a l'ecran sans changer de
    forme."""
    return [np.array([[p.x * largeur, p.y * hauteur, p.z * largeur]
                      for p in main], dtype=np.float32)
            for main in resultat.hand_landmarks]


def dessiner_squelette(image: np.ndarray, mains: list[np.ndarray]) -> None:
    for m in mains:
        for a, b in CONNEXIONS:
            cv2.line(image, tuple(m[a, :2].astype(int)), tuple(m[b, :2].astype(int)),
                     (0, 255, 0), 1, cv2.LINE_AA)


def etiqueter_mains(image: np.ndarray, mains: list[np.ndarray]) -> None:
    for m in mains:
        x, y = int(m[POIGNET, 0]), int(m[POIGNET, 1])
        texte(image, etat_main(m), y=min(max(y + 24, 48), image.shape[0] - 8),
              x=max(min(x - 50, image.shape[1] - 200), 10))


def texte(image: np.ndarray, ligne: str, y: int = 24, x: int = 10) -> None:
    cv2.putText(image, ligne, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                (0, 0, 0), 3, cv2.LINE_AA)
    cv2.putText(image, ligne, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                (255, 255, 255), 1, cv2.LINE_AA)


def sur_image(chemin: Path, sortie: Path, libre: bool, miroir: bool) -> int:
    image = cv2.imread(str(chemin))
    if image is None:
        raise SystemExit(f"image illisible: {chemin}")
    if miroir:
        image = cv2.flip(image, 1)
    h, l = image.shape[:2]
    moteur = creer_moteur(mp.tasks.vision.RunningMode.IMAGE)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB,
                        data=cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
    mains = mains_en_pixels(moteur.detect(mp_image), l, h)
    poly, nom = EffetCadre(libre, lisser=False, anime=False).traiter(image, mains)
    moteur.close()
    cv2.imwrite(str(sortie), image)
    print(f"{len(mains)} main(s), {nom}, ecrit {sortie}")
    return 0 if poly is not None else 1


def main(argv: list[str] | None = None) -> int:
    parseur = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parseur.add_argument("--camera", type=int, default=0)
    parseur.add_argument("--libre", action="store_true",
                         help="ne verifie pas la pose: toute main "
                              "(pouce + index) dessine la forme")
    parseur.add_argument("--squelette", action="store_true",
                         help="affiche le squelette des mains")
    parseur.add_argument("--sans-miroir", action="store_true")
    parseur.add_argument("--image", type=Path,
                         help="traite une photo au lieu de la webcam")
    parseur.add_argument("--sortie", type=Path, default=Path("forme.png"))
    args = parseur.parse_args(argv)
    miroir = not args.sans_miroir

    if args.image:
        return sur_image(args.image, args.sortie, args.libre, miroir)

    camera = LecteurCamera(args.camera)
    moteur = creer_moteur(mp.tasks.vision.RunningMode.VIDEO)
    effet = EffetCadre(args.libre)
    debut = instant = time.monotonic()
    fps = 0.0
    try:
        while True:
            ok, image = camera.read()
            if not ok:
                print("flux video interrompu")
                break
            image = cv2.flip(image, 1) if miroir else image.copy()
            h, l = image.shape[:2]

            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB,
                                data=cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
            ms = int((time.monotonic() - debut) * 1000)
            mains = mains_en_pixels(moteur.detect_for_video(mp_image, ms), l, h)

            _, nom = effet.traiter(image, mains)
            if args.squelette:
                dessiner_squelette(image, mains)
            etiqueter_mains(image, mains)

            maintenant = time.monotonic()
            duree = maintenant - instant
            instant = maintenant
            if duree > 0:
                fps = 0.9 * fps + 0.1 / duree if fps else 1.0 / duree
            texte(image, f"{nom} | {fps:4.1f} fps | r: reinitialiser")

            cv2.imshow(FENETRE, image)
            touche = cv2.waitKey(1) & 0xFF
            if touche in (27, ord("q")) or fenetre_fermee(FENETRE):
                break
            if touche == ord("r"):
                effet.reinitialiser()
    except KeyboardInterrupt:
        pass
    finally:
        camera.release()
        cv2.destroyAllWindows()
        moteur.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
