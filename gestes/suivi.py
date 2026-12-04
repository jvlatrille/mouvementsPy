"""Attribution d'une identite stable a chaque main d'une frame.

Avec deux mains a l'ecran, chacune doit garder sa propre memoire d'une
frame a l'autre (anti-spam des gestes, trajectoire des balayages): sinon la
main gauche qui bouge ferait declencher un balayage a la main droite.

L'identite vient de la lateralite annoncee par MediaPipe, mais celle-ci est
estimee image par image et se trompe: il arrive qu'elle donne "Right" aux
deux mains. Deux mains de meme etiquette ecraseraient alors le meme etat,
donc on les departage par leur position a l'ecran.
"""

from __future__ import annotations


def attribuer_cles(
    etiquettes: list[str], abscisses: list[float], miroir: bool
) -> list[str]:
    """Retourne une cle unique ("Left" / "Right") par main.

    `etiquettes` est la lateralite deja corrigee du miroir, `abscisses` la
    position horizontale de chaque main (0 = bord gauche de l'image affichee).
    """
    if len(set(etiquettes)) == len(etiquettes):
        return list(etiquettes)

    # Collision: on classe de gauche a droite sur l'image affichee. Vue en
    # miroir, la main gauche de la personne est a gauche de l'ecran; sans
    # miroir (camera "normale"), c'est l'inverse.
    de_gauche_a_droite = sorted(range(len(abscisses)), key=lambda i: abscisses[i])
    noms = ("Left", "Right") if miroir else ("Right", "Left")

    cles = [""] * len(etiquettes)
    for rang, indice in enumerate(de_gauche_a_droite):
        # Au-dela de deux mains (--mains 3 ou plus) il n'y a plus de cote
        # naturel: on numerote, l'important est que la cle reste unique.
        cles[indice] = noms[rang] if rang < len(noms) else f"Main{rang}"
    return cles
