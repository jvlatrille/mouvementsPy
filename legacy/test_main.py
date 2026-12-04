import cv2
import mediapipe as mp

# =========================
# MEDIAPIPE
# =========================

BaseOptions = mp.tasks.BaseOptions
GestureRecognizer = mp.tasks.vision.GestureRecognizer
GestureRecognizerOptions = mp.tasks.vision.GestureRecognizerOptions
VisionRunningMode = mp.tasks.vision.RunningMode

options = GestureRecognizerOptions(
    base_options=BaseOptions(
        model_asset_path="models/gesture_recognizer.task"
    ),
    running_mode=VisionRunningMode.VIDEO,
    num_hands=1
)

# =========================
# CONFIG
# =========================

frame_id = 0
cooldown = 0
dernier_geste = None

# messages associés
actions = {
    "Open_Palm": "Salut",
    "Thumb_Up": "Super",
    "Victory": "Victoire !",
    "Closed_Fist": "Stop",
    "Pointing_Up": "Non",
    "ILoveYou": "Love"
}

SEUIL_SCORE = 0.6

# =========================
# CAMERA
# =========================

camera = cv2.VideoCapture(0)

with GestureRecognizer.create_from_options(options) as recognizer:

    while True:

        ok, image = camera.read()
        if not ok:
            break

        image = cv2.flip(image, 1)

        mp_image = mp.Image(
            image_format=mp.ImageFormat.SRGB,
            data=image
        )

        frame_id += 1
        timestamp_ms = frame_id * 33

        result = recognizer.recognize_for_video(
            mp_image,
            timestamp_ms
        )

        if result.gestures:

            geste = result.gestures[0][0].category_name
            score = result.gestures[0][0].score
            main = result.hand_landmarks[0]

            # ===== AFFICHAGE VIDEO =====
            cv2.putText(
                image,
                f"{geste} {score:.2f}",
                (10, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (0,255,0),
                2
            )

            # ===== LANDMARKS =====
            for lm in main:
                x = int(lm.x * image.shape[1])
                y = int(lm.y * image.shape[0])
                cv2.circle(image, (x,y), 3, (0,255,0), -1)

            # ===== ACTIONS =====
            if (
                geste in actions
                and score > SEUIL_SCORE
                and cooldown == 0
                and geste != dernier_geste
            ):
                print(actions[geste])

                dernier_geste = geste
                cooldown = 20

        # ===== cooldown =====
        if cooldown > 0:
            cooldown -= 1

        cv2.imshow("Gesture Recognizer", image)

        if cv2.waitKey(1) & 0xFF == 27:
            break

camera.release()
cv2.destroyAllWindows()
