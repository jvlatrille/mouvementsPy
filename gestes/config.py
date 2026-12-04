"""Chemins et constantes partages par tous les modules."""

from pathlib import Path

RACINE = Path(__file__).resolve().parent.parent

DOSSIER_MODELES = RACINE / "models"
DOSSIER_DONNEES = RACINE / "data"
DOSSIER_RAPPORTS = RACINE / "reports"

# Modeles MediaPipe pre-entraines (scripts/download_models.sh)
HAND_LANDMARKER = DOSSIER_MODELES / "hand_landmarker.task"
GESTURE_RECOGNIZER = DOSSIER_MODELES / "gesture_recognizer.task"

# Nos artefacts
FEATURES_NPZ = DOSSIER_DONNEES / "features.npz"
MODELE_GESTES = DOSSIER_MODELES / "gestes.joblib"

# Les 7 gestes que le modele pre-entraine de MediaPipe connait deja,
# sans aucun entrainement de notre part.
GESTES_PRE_ENTRAINES = (
    "Closed_Fist",
    "Open_Palm",
    "Pointing_Up",
    "Thumb_Down",
    "Thumb_Up",
    "Victory",
    "ILoveYou",
)

# Messages declenches en temps reel. Les cles sont des noms de classe,
# qu'ils viennent du modele pre-entraine ou du notre.
ACTIONS = {
    # modele pre-entraine
    "Open_Palm": "Salut",
    "Thumb_Up": "Super",
    "Thumb_Down": "Bof",
    "Victory": "Victoire !",
    "Closed_Fist": "Stop",
    "Pointing_Up": "Attention",
    "ILoveYou": "Love",
    # classes HaGRID (modele custom)
    "palm": "Salut",
    "like": "Super",
    "dislike": "Bof",
    "peace": "Victoire !",
    "fist": "Stop",
    "one": "Un",
    "two_up": "Deux",
    "three": "Trois",
    "four": "Quatre",
    "ok": "OK",
    "rock": "Rock",
    "call": "Appelle-moi",
    "stop": "Stop",
    "mute": "Silence",
}

# Classe fourre-tout: presente dans le dataset pour que le modele apprenne
# a ne rien declencher. Jamais associee a une action.
CLASSE_NEUTRE = "no_gesture"
