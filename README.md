# Reconnaissance de gestes et de mouvements de la main

Detection de gestes de la main sur un flux webcam, a partir des 21 landmarks
fournis par MediaPipe. Deux choses differentes sont traitees separement :

- **les gestes** (une pose : main ouverte, poing, pouce leve...), reconnus
  image par image ;
- **les mouvements** (un balayage gauche / droite / haut / bas), qui
  n'existent que dans le temps et se detectent sur une trajectoire.

## Demarrage rapide

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

python main.py
```

C'est tout : les modeles MediaPipe manquants (~16 Mo) sont telecharges
automatiquement, puis la webcam s'ouvre et reconnait 7 gestes et les
balayages de la main, sans aucun entrainement.

`Echap` ou `q` pour quitter.

```bash
python main.py --aide     # tout ce qu'on peut faire
python main.py etat       # ce qui est en place, et la suite
```

## Deux mains en meme temps

La demo suit deux mains (`--mains 2` par defaut). Chacune a sa propre
memoire: un balayage de la main gauche ne declenche rien sur la droite, et
les messages precisent le cote ("Salut (gauche)").

## Filtre "cadre" : l'interieur de tes mains en negatif

```bash
python main.py forme
```

Forme un L avec le pouce et l'index (les trois autres doigts replies):
l'interieur du triangle passe en negatif. La forme est choisie toute seule
selon ce qui est visible:

| Ce que tu fais | Forme |
| --- | --- |
| une main en L | triangle (bout du pouce, bout de l'index, coin du L) |
| deux mains en L | quadrilatere dont les 4 coins sont les pouces et index des deux mains |
| une main en L + l'autre en pince | triangle avec le point de pincement |
| autre chose | rien ne change |

Avec deux mains, la forme est une **feuille** tendue entre les quatre
doigts, traitee comme un objet dans l'espace: la profondeur de chaque main
est estimee d'apres sa taille a l'ecran, puis la feuille est projetee avec
la perspective. Approche une main de la camera et son cote grandit; incline
une main et la feuille se vrille d'un seul tenant, plus sombre quand elle
est vue de biais, avec un fin liseré clair sur le bord. Elle ne se plie plus
en noeud papillon. Chaque coin reste attache a son doigt. Si une main sort
du cadre, la forme continue a la suivre hors de l'image (jusqu'a 20 s, le
temps qu'elle revienne). `r` reinitialise, `Echap`, `q` ou la croix de la
fenetre quittent.

Options: `--libre` (toute main dessine la forme, sans verifier la pose),
`--squelette`, `--image photo.jpg --sortie resultat.png` (sur une photo).

## Entrainer un modele sur d'autres gestes

Le modele pre-entraine connait 7 gestes. Pour en reconnaitre d'autres, on
entraine un classifieur sur un vrai dataset public plutot que sur des photos
maison : [HaGRID](https://github.com/hukenovs/hagrid) regroupe des dizaines
de milliers de photos annotees, prises par des centaines de personnes, avec
des eclairages et des arriere-plans varies. C'est cette variete qui fait
qu'un modele tient la route ailleurs que devant une seule webcam.

```bash
python main.py dataset    # echantillon du dataset (~1,5 Go, licence MIT)
python main.py extract    # images -> landmarks, mis en cache
python main.py train      # entrainement : quelques secondes, sans GPU
python main.py nettoie    # supprime les images, devenues inutiles
python main.py custom     # temps reel avec le modele obtenu
```

L'etape `dataset` est limitee par la bande passante, pas par le CPU : les
images sont en FullHD, comptez une bonne demi-heure. Pour voir le pipeline
tourner tout de suite, prendre moins d'images :

```bash
python main.py dataset --classes palm fist no_gesture --par-classe 60
```

Une fois `extract` passe, les images ne servent plus a rien : seuls les
landmarks comptent. `python main.py nettoie` les supprime et rend le disque.

Classes disponibles dans le dataset : `call dislike fist four grabbing grip
like middle_finger mute no_gesture ok one palm peace peace_inverted point
rock stop stop_inverted three three2 three3 two_up two_up_inverted`.

```bash
python -m gestes.fetch_hagrid --classes rock ok peace no_gesture --par-classe 400
```

Pour entrainer sur ses propres photos, il suffit de ranger les images dans
un dossier par geste et de pointer `extract` dessus :

```bash
python -m gestes.extract --source mon_dataset --sortie data/features_perso.npz
python -m gestes.train --features data/features_perso.npz
```

## Comment ca marche

```
images ou webcam
   -> MediaPipe HandLandmarker : 21 points 3D + main gauche/droite
   -> normalisation (gestes/features.py) : 64 valeurs
   -> classifieur scikit-learn : le geste
   -> trajectoire du poignet (gestes/mouvements.py) : le mouvement
```

On ne classifie jamais les pixels. Le detecteur de main de MediaPipe est
deja excellent et fait le travail difficile ; il ne reste qu'a reconnaitre
une forme dans 21 points, ce qu'un petit reseau fait en quelques secondes
d'entrainement sur CPU, sans GPU ni TensorFlow.

La normalisation est la partie qui compte. Les coordonnees brutes melangent
le geste avec la position de la main dans l'image et sa distance a la
camera. On recentre donc sur le poignet et on divise par la taille de la
main, de sorte qu'un meme geste donne le meme vecteur partout dans le champ.
L'orientation, elle, est conservee volontairement : elle distingue des
gestes bien reels (pouce en haut / pouce en bas).

Les mains gauches sont exprimees comme des mains droites par symetrie, pour
ne pas avoir a apprendre deux fois chaque geste ; la lateralite reste
disponible comme derniere valeur du vecteur.

## Structure

| Fichier | Role |
| --- | --- |
| `main.py` | point d'entree unique |
| `gestes/features.py` | normalisation des landmarks (le coeur) |
| `gestes/fetch_hagrid.py` | telechargement d'un echantillon de HaGRID |
| `gestes/extract.py` | images -> matrice de features, en cache |
| `gestes/train.py` | entrainement + rapport d'evaluation |
| `gestes/live.py` | temps reel webcam |
| `gestes/mouvements.py` | detection des balayages |
| `gestes/suivi.py` | identite stable de chaque main (gauche/droite) |
| `gestes/forme.py` | filtre "cadre" en negatif (suivi des mains, lissage, pose stable) |
| `gestes/camera.py` | lecture webcam en thread, sans retard |
| `gestes/config.py` | chemins, classes, messages |
| `tests/` | tests des invariants et du filtre (`python main.py tests`) |
| `legacy/` | version precedente, conservee pour reference |

Les actions declenchees par chaque geste se configurent dans le
dictionnaire `ACTIONS` de `gestes/config.py`.

## Options utiles

`main.py` passe ce qu'il ne connait pas au module concerne, et les modules
restent appelables directement :

```bash
python main.py --mains 1                       # ne suivre qu'une main
python main.py --seuil 0.75                    # plus exigeant
python main.py --fenetre 7                     # geste plus stable avant action
python main.py --camera 1                      # autre webcam
python main.py train --modele svm --cv 5       # autre classifieur + validation croisee

python -m gestes.live --help                   # toutes les options
```

## Limites connues

- Un mouvement ne se detecte pas sur une photo. Un dataset d'images fixes ne
  peut pas apprendre un balayage, quel que soit le nombre d'images.
- Les gestes a deux mains (coeur, time-out) ne sont pas geres : le
  classifieur raisonne sur une main a la fois (le suivi, lui, gere deux
  mains independantes).
- Le filtre "cadre" ne reconnait pas encore de forme a trois points ou plus
  autre que les L et la pince. La profondeur vient de la taille des mains
  a l'ecran: approximative, mais suffisante pour une feuille crédible.
- `no_gesture` est indispensable dans le jeu de classes. Sans elle, le
  modele attribue de force un geste a toute main visible. Attention : une
  classe neutre faite d'images *sans main* ne sert a rien ici, puisqu'elle
  ne produit aucun landmark. `extract` previent quand une classe disparait
  ainsi. La bonne classe neutre contient des mains dans une pose
  quelconque.
