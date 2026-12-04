#!/usr/bin/env bash
# Telecharge les modeles MediaPipe pre-entraines dans models/.
set -euo pipefail

cd "$(dirname "$0")/.."
mkdir -p models

base="https://storage.googleapis.com/mediapipe-models"

telecharger() {
  if [ -f "models/$2" ]; then
    echo "deja present: models/$2"
  else
    echo "telechargement: models/$2"
    curl -fsSL -o "models/$2" "$1"
  fi
}

# Detecteur des 21 landmarks de la main: utilise par extract.py et par
# live.py en mode custom.
telecharger "$base/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task" hand_landmarker.task

# Reconnaisseur de gestes pret a l'emploi (7 gestes): utilise par live.py
# en mode --pre-entraine.
telecharger "$base/gesture_recognizer/gesture_recognizer/float16/1/gesture_recognizer.task" gesture_recognizer.task

echo "OK"
