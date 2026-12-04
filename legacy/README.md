# Version precedente

Scripts d'origine, conserves pour reference. Ils sont remplaces par le
paquet `gestes/` et ne sont plus maintenus.

- `test_main.py` -> `gestes/live.py`
- `train_model.py` -> `gestes/extract.py` + `gestes/train.py`

Ce qui a change et pourquoi :

- **Couleurs inversees.** `test_main.py` passait l'image BGR d'OpenCV a
  MediaPipe en declarant le format `SRGB`. Rouge et bleu etaient permutes,
  ce qui degrade la detection de la peau.
- **Horodatage factice.** Le temps video etait calcule en `numero_de_frame
  * 33 ms`, ce qui suppose une webcam a exactement 30 fps. Des que le debit
  varie, le suivi temporel de MediaPipe se desynchronise. On utilise
  maintenant l'horloge reelle.
- **Geste non redeclenchable.** `dernier_geste` n'etait jamais remis a
  zero : une fois un geste joue, il ne pouvait plus l'etre. Le
  `Declencheur` rearme des que la main disparait ou change de pose.
- **Pas de lissage.** Une seule frame suffisait a declencher une action,
  d'ou des declenchements parasites pendant la mise en place de la main.
  On exige maintenant un vote majoritaire sur plusieurs frames.
- **`train_model.py` reposait sur `mediapipe-model-maker`**, qui impose
  TensorFlow et une version ancienne de MediaPipe. L'entrainement se fait
  desormais sur les landmarks avec scikit-learn, en quelques secondes.

## `dataset/`

Les 50 photos webcam d'origine, deplacees ici depuis la racine. Elles ne
sont plus utilisees, pour une raison de fond : `mainOuverteGauche` et
`mainOuverteDroite` contiennent **la meme main dans la meme pose**, seule
la distance a la camera change. C'etait une tentative de capturer un
*mouvement* avec des photos fixes, ce qui est impossible par construction :
aucune image isolee ne contient l'information "la main va vers la droite".
Les balayages sont desormais traites par `gestes/mouvements.py`, qui
travaille sur une trajectoire.

Le dossier `none` ne contenait aucune main, donc aucun landmark : la classe
disparaissait silencieusement a l'entrainement. Une classe neutre utile
contient des mains dans une pose quelconque, pas des images sans main.

Supprimable sans rien casser.
