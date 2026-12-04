import cv2
import numpy as np
import pytest

from gestes import forme

from gestes.forme import (
    EffetCadre,
    Filtre,
    Piste,
    associer,
    classer,
    aire,
    appliquer_negatif,
    coin_L,
    est_L,
    est_pince,
    points_de_la_forme,
    morceaux,
    ordre_sans_croisement,
    touche_le_bord,
)
from gestes.suivi import attribuer_cles


def main_synthetique(pose: str, centre=(300.0, 300.0), angle=0.0, echelle=1.0):
    """Main de taille ~100 px (poignet -> base du majeur), doigts vers le haut."""
    pts = np.zeros((21, 2), np.float32)
    pts[0] = (0, 0)
    pts[9] = (0, -100)
    pts[5], pts[6] = (20, -100), (20, -150)
    pts[2], pts[3] = (-30, -30), (-70, -40)
    for tip, pip, x in ((12, 10, 0), (16, 14, -15), (20, 18, -30)):
        pts[tip], pts[pip] = (x, -80), (x, -105)

    if pose == "L":
        pts[8], pts[4] = (20, -190), (-110, -50)
    elif pose == "pince":
        pts[8], pts[4] = (20, -120), (15, -110)
    elif pose == "ouverte":
        pts[8], pts[4] = (20, -190), (-90, -90)
        for tip, x in ((12, 0), (16, -15), (20, -30)):
            pts[tip] = (x, -190)
    else:
        raise ValueError(pose)

    c, s = np.cos(angle), np.sin(angle)
    rot = np.array([[c, -s], [s, c]], np.float32)
    return (pts @ rot.T) * echelle + np.array(centre, np.float32)


def test_poses_reconnues():
    assert est_L(main_synthetique("L"))
    assert not est_L(main_synthetique("pince"))
    assert est_pince(main_synthetique("pince"))
    assert not est_pince(main_synthetique("L"))
    assert not est_L(main_synthetique("ouverte"))


@pytest.mark.parametrize("angle", [0.0, 1.0, 2.5, -1.2])
@pytest.mark.parametrize("echelle", [0.4, 1.0, 2.0])
def test_pose_independante_de_la_rotation_et_de_la_distance(angle, echelle):
    assert est_L(main_synthetique("L", angle=angle, echelle=echelle))
    assert est_pince(main_synthetique("pince", angle=angle, echelle=echelle))


def test_coin_du_L():
    m = main_synthetique("L", centre=(0, 0))
    assert np.allclose(coin_L(m), (20, -17.5), atol=0.5)


def test_une_main_donne_un_triangle():
    pts, nom = points_de_la_forme([main_synthetique("L")])
    assert nom == "1 main en L"
    assert len(pts) == 3 and len(morceaux(pts)) == 1


def test_deux_mains_en_L():
    a = main_synthetique("L", centre=(150, 400))
    b = main_synthetique("L", centre=(500, 200), angle=np.pi)
    pts, nom = points_de_la_forme([a, b])
    assert nom == "2 mains en L"
    assert len(pts) == 4  # pouce et index de chaque main
    seule = aire(morceaux(points_de_la_forme([a])[0]))
    quad = [pts[k] for k in ordre_sans_croisement(pts)]
    assert aire(morceaux(quad)) > 2 * seule


def test_L_et_pince_donnent_un_triangle_avec_le_point_de_pincement():
    a = main_synthetique("L", centre=(500, 300))
    b = main_synthetique("pince", centre=(100, 300))
    pts, nom = points_de_la_forme([b, a])
    assert nom == "L + pince"
    assert len(pts) == 3
    assert min(p[0] for p in pts) < 200


def test_sans_L_pas_de_forme():
    for mains in ([], [main_synthetique("ouverte")],
                  [main_synthetique("pince"), main_synthetique("pince", (100, 100))],
                  [main_synthetique("ouverte"), main_synthetique("ouverte", (100, 100))]):
        pts, _ = points_de_la_forme(mains)
        assert pts is None


def test_mode_libre_ignore_la_pose():
    pts, _ = points_de_la_forme([main_synthetique("ouverte")], libre=True)
    assert pts is not None


def test_negatif_a_l_interieur_seulement():
    image = np.full((100, 100, 3), 40, np.uint8)
    poly = np.array([[20, 20], [80, 20], [80, 80], [20, 80]], np.float32)
    appliquer_negatif(image, poly)
    assert (image[50, 50] == 215).all()
    assert (image[5, 5] == 40).all()
    assert (image[95, 95] == 40).all()


def test_negatif_applique_deux_fois_restitue_l_image():
    rng = np.random.default_rng(0)
    original = rng.integers(0, 256, (60, 80, 3), dtype=np.uint8)
    image = original.copy()
    poly = np.array([[10, 10], [70, 20], [40, 55]], np.float32)
    appliquer_negatif(image, poly)
    assert (image[30, 40] == 255 - original[30, 40]).all()
    appliquer_negatif(image, poly)
    # les bords adoucis ne sont pas strictement involutifs: on juge l'interieur
    assert (image[30, 40] == original[30, 40]).all()
    assert (image[2, 2] == original[2, 2]).all()


def test_polygone_depassant_l_image_ne_plante_pas():
    image = np.full((50, 50, 3), 10, np.uint8)
    appliquer_negatif(image, np.array([[-100, -100], [300, -50], [100, 400]],
                                      np.float32))
    assert (image[25, 25] == 245).all()


def test_effet_s_ouvre_puis_se_ferme_sans_clignoter():
    effet = EffetCadre()
    m = main_synthetique("L")
    t = 0.0
    etats = []
    for _ in range(12):
        image = np.full((600, 600, 3), 40, np.uint8)
        poly, _ = effet.traiter(image, [m], instant=t)
        etats.append(poly is not None and (image != 40).any())
        t += 0.04
    assert not etats[0]            # pas de forme sur une image isolee
    assert all(etats[4:])          # ensuite elle est stable

    # une image perdue ne fait rien: la main survit
    image = np.full((600, 600, 3), 40, np.uint8)
    poly, _ = effet.traiter(image, [], instant=t)
    assert poly is not None and (image != 40).any()

    # main absente pour de bon: la forme finit par disparaitre
    for _ in range(25):
        t += 0.04
        image = np.full((600, 600, 3), 40, np.uint8)
        poly, _ = effet.traiter(image, [], instant=t)
    assert poly is None and (image == 40).all()


def test_pose_confirmee_sur_plusieurs_images():
    piste = Piste(main_synthetique("L"))
    bonne, mauvaise = main_synthetique("L"), main_synthetique("ouverte")
    piste.mettre_a_jour(bonne, 0.04)
    assert piste.pose == "autre"
    piste.mettre_a_jour(bonne, 0.04)
    assert piste.pose == "L"
    for _ in range(3):  # trois mauvaises images: on reste en L
        piste.mettre_a_jour(mauvaise, 0.04)
    assert piste.pose == "L"
    piste.mettre_a_jour(bonne, 0.04)  # une bonne remet le compteur a zero
    for _ in range(3):
        piste.mettre_a_jour(mauvaise, 0.04)
    assert piste.pose == "L"
    for _ in range(12):  # le filtre de lissage met quelques images a suivre
        piste.mettre_a_jour(mauvaise, 0.04)
    assert piste.pose == "autre"


def test_piste_perdue_continue_sur_sa_lancee_puis_expire():
    piste = Piste(main_synthetique("L", (100, 300)))
    for k in range(1, 6):
        piste.mettre_a_jour(main_synthetique("L", (100 + 20 * k, 300)), 0.04)
    x = piste.pts[0, 0]
    piste.extrapoler(0.04)
    assert piste.pts[0, 0] > x
    for _ in range(10):
        piste.extrapoler(0.04)
    assert piste.absente_depuis > 0.35


def test_forme_minuscule_ignoree():
    image = np.full((600, 600, 3), 40, np.uint8)
    poly, nom = EffetCadre().traiter(image, [main_synthetique("L", echelle=0.05)])
    assert poly is None and (image == 40).all()


def test_filtre_supprime_le_tremblement_mais_suit_le_mouvement():
    rng = np.random.default_rng(1)
    base = main_synthetique("L")
    f = Filtre()
    f(base, 0.05)
    ecarts_bruts, ecarts_filtres = [], []
    for _ in range(40):
        bruit = base + rng.normal(0, 2.0, base.shape).astype(np.float32)
        ecarts_bruts.append(np.abs(bruit - base).mean())
        ecarts_filtres.append(np.abs(f(bruit, 0.05) - base).mean())
    assert np.mean(ecarts_filtres[10:]) < 0.6 * np.mean(ecarts_bruts[10:])

    # un vrai deplacement rapide est rattrape en quelques images
    f = Filtre()
    f(base, 0.05)
    for _ in range(6):
        sortie = f(base + 200, 0.05)
    assert np.abs(sortie - (base + 200)).mean() < 20


def test_hysteresis_de_la_pose():
    m = main_synthetique("L", centre=(0, 0))
    limite = m.copy()
    limite[8] = limite[0] + (limite[8] - limite[0]) * 0.72  # index a peine trop court
    assert classer(limite, "autre") == "autre"
    assert classer(limite, "L") == "L"


def test_les_pistes_suivent_chaque_main_malgre_un_changement_d_ordre():
    g, d = main_synthetique("L", (100, 300)), main_synthetique("L", (500, 300))
    pistes = [Piste(g), Piste(d)]
    lien = associer(pistes, [d + 10, g + 10], portee=200)
    assert lien[0] is pistes[1] and lien[1] is pistes[0]
    assert associer(pistes, [g + 1000], portee=200) == {}


def test_cles_uniques_si_etiquettes_en_double():
    assert attribuer_cles(["Left", "Right"], [0.7, 0.2], True) == ["Left", "Right"]
    assert attribuer_cles(["Right", "Right"], [0.7, 0.2], True) == ["Right", "Left"]
    assert attribuer_cles(["Right", "Right"], [0.7, 0.2], False) == ["Left", "Right"]
    assert len(set(attribuer_cles(["Left"] * 3, [0.1, 0.5, 0.9], True))) == 3


def test_L_reconnu_meme_tourne_vers_la_camera():
    m = main_synthetique("L", centre=(0, 0))
    m3 = np.concatenate([m, np.zeros((21, 1), np.float32)], axis=1)
    for a in (0.6, 1.0):  # rotation autour de l'axe vertical: x raccourci a l'ecran
        c, s = np.cos(a), np.sin(a)
        rot = np.array([[c, 0, -s], [0, 1, 0], [s, 0, c]], np.float32)
        tourne = m3 @ rot.T
        tourne[:, :2] += 300
        assert est_L(tourne)
        pts, nom = points_de_la_forme([tourne])
        assert nom == "1 main en L" and len(pts) == 3


def test_ordre_des_coins_sans_croisement():
    carre = [np.array(p, np.float32) for p in ((0, 0), (100, 100), (100, 0), (0, 100))]
    ordre = ordre_sans_croisement(carre)
    ranges = [tuple(carre[k]) for k in ordre]
    # deux coins consecutifs sont toujours voisins: jamais une diagonale
    for k in range(4):
        a, b = ranges[k], ranges[(k + 1) % 4]
        assert abs(a[0] - b[0]) + abs(a[1] - b[1]) == 100


def test_quadrilatere_creux_decoupe_depuis_le_coin_rentrant():
    # le coin 2 est rentre: la diagonale doit partir de lui pour rester dedans
    quad = [(0, 0), (100, 0), (40, 40), (0, 100)]
    pieces = morceaux(quad)
    assert len(pieces) == 2
    image = np.full((120, 120, 3), 40, np.uint8)
    appliquer_negatif(image, pieces)
    assert (image[10, 10] == 215).all()      # dans la forme
    assert (image[90, 90] == 40).all()       # dans le creux, pas inverse


def test_forme_pliee_reste_dessinable():
    croise = [(0, 0), (100, 100), (100, 0), (0, 100)]  # noeud papillon
    image = np.full((120, 120, 3), 40, np.uint8)
    appliquer_negatif(image, morceaux(croise))
    assert (image != 40).any()


def test_coins_restent_attaches_aux_doigts_quand_les_mains_se_croisent():
    effet = EffetCadre(lisser=False, anime=False)
    a0 = main_synthetique("L", (150, 400))
    b0 = main_synthetique("L", (500, 200), angle=np.pi)
    effet.traiter(np.zeros((600, 600, 3), np.uint8), [a0, b0], instant=0.0)
    effet.traiter(np.zeros((600, 600, 3), np.uint8), [a0, b0], instant=0.04)
    ordre = list(effet.ordre)
    assert len(ordre) == 4

    # la main B passe a gauche de la main A: l'ordre x change, pas l'ordre des coins
    for k in range(2, 10):
        b = main_synthetique("L", (500 - 60 * k, 200), angle=np.pi)
        effet.traiter(np.zeros((600, 600, 3), np.uint8), [a0, b], instant=k * 0.04)
    assert b[0, 0] < a0[0, 0]
    assert effet.ordre == ordre


def test_main_sortie_du_cadre_garde_la_forme():
    effet = EffetCadre(lisser=False, anime=False)
    largeur = 640
    m = main_synthetique("L", (600, 300))  # contre le bord droit
    assert touche_le_bord(m, largeur, 600)
    for k in range(4):
        effet.traiter(np.zeros((600, largeur, 3), np.uint8), [m], instant=k * 0.04)

    # la detection perd la main: bien plus que les 0,35 s d'une perte ordinaire
    for k in range(4, 60):
        image = np.zeros((600, largeur, 3), np.uint8)
        poly, _ = effet.traiter(image, [], instant=k * 0.04)
        assert poly is not None
    assert effet.pistes[0].sortie

    # retour de la main: elle est reconnue comme la meme (meme piste, meme pose)
    piste = effet.pistes[0]
    effet.traiter(np.zeros((600, largeur, 3), np.uint8),
                  [main_synthetique("L", (300, 300))], instant=3.0)
    assert effet.pistes == [piste] and not piste.sortie and piste.pose == "L"


def test_main_perdue_au_milieu_de_l_image_expire_vite():
    effet = EffetCadre(lisser=False, anime=False)
    m = main_synthetique("L", (300, 300))
    for k in range(4):
        effet.traiter(np.zeros((600, 600, 3), np.uint8), [m], instant=k * 0.04)
    for k in range(4, 30):
        poly, _ = effet.traiter(np.zeros((600, 600, 3), np.uint8), [], instant=k * 0.04)
    assert poly is None


def test_pose_figee_quand_la_main_est_coupee_par_le_bord():
    piste = Piste(main_synthetique("L"))
    bonne = main_synthetique("L")
    piste.mettre_a_jour(bonne, 0.04)
    piste.mettre_a_jour(bonne, 0.04)
    assert piste.pose == "L"
    mauvaise = main_synthetique("ouverte")
    for _ in range(20):
        piste.mettre_a_jour(mauvaise, 0.04, au_bord=True)
    assert piste.pose == "L"
    for _ in range(20):
        piste.mettre_a_jour(mauvaise, 0.04, au_bord=False)
    assert piste.pose == "autre"


def test_jamais_plus_de_deux_pistes():
    effet = EffetCadre(lisser=False, anime=False)
    img = lambda: np.zeros((600, 600, 3), np.uint8)
    effet.traiter(img(), [main_synthetique("L", (100, 300)), main_synthetique("L", (500, 300))], instant=0.0)
    effet.traiter(img(), [], instant=0.04)
    effet.traiter(img(), [main_synthetique("L", (300, 100))], instant=0.08)
    assert len(effet.pistes) <= 2


def test_feuille_plane_face_camera_est_un_quadrilatere_regulier():
    # des coins a meme profondeur: la feuille se projette en rectangle, eclairage max
    coins = [np.array(p, np.float32) for p in
             [(-10, -8, 40), (10, -8, 40), (10, 8, 40), (-10, 8, 40)]]
    cellules, ombres, contour = forme.feuille(coins, 640, 480)
    assert len(cellules) == forme.MAILLAGE ** 2
    assert min(ombres) > 0.99
    assert abs(forme.aire(cellules) - cv2.contourArea(contour.astype(np.float32))) < 5


def test_feuille_vrillee_perspective_et_ombre():
    # un cote plus proche de la camera parait plus grand, et la feuille s'incline
    coins = [np.array(p, np.float32) for p in
             [(-10, -8, 30), (10, -8, 50), (10, 8, 50), (-10, 8, 30)]]
    cellules, ombres, contour = forme.feuille(coins, 640, 480)
    gauche = np.linalg.norm(contour[0] - contour[3])
    droite = np.linalg.norm(contour[1] - contour[2])
    assert gauche > droite * 1.4
    assert min(ombres) < 0.99
    assert min(ombres) >= forme.ECLAIRAGE_MIN - 1e-6


def test_feuille_pas_de_noeud_papillon_quand_une_main_se_rapproche():
    # contrairement a deux triangles libres, la surface reste un seul objet:
    # son contour ne se croise pas quand un coin avance vers la camera
    for z in (50, 40, 30, 20, 10):
        coins = [np.array(p, np.float32) for p in
                 [(-10, -8, 50), (10, -8, z), (10, 8, z), (-10, 8, 50)]]
        _, _, contour = forme.feuille(coins, 640, 480)
        assert cv2.isContourConvex(contour.astype(np.float32))


def test_vers_cm_plus_la_main_parait_grande_plus_elle_est_proche():
    proche = forme.vers_cm(np.array([320, 240, 0.0]), 160, 640, 480)
    loin = forme.vers_cm(np.array([320, 240, 0.0]), 40, 640, 480)
    assert proche[2] < loin[2]
    assert np.allclose(forme.vers_ecran(proche, 640, 480), [320, 240], atol=1e-3)


def test_negatif_ombre_assombrit_sans_deborder():
    image = np.full((100, 100, 3), 200, np.uint8)
    carre = np.array([[20, 20], [60, 20], [60, 60], [20, 60]], np.float32)
    forme.appliquer_negatif(image, [carre], [0.8])
    assert abs(int(image[40, 40, 0]) - 44) <= 2
    assert (image[5, 5] == 200).all() and (image[80, 80] == 200).all()
