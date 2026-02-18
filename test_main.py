import cv2
import mediapipe as mp
from collections import deque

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
# VARIABLES
# =========================

hist_salut = deque(maxlen=15)
hist_non = deque(maxlen=10)

cool_salut = 0
cool_non = 0
cool_super = 0

frame_id = 0
dernier_geste_affiche = None


# =========================
# ACTIONS
# =========================

def action_salut():
    print(">>> ACTION : Salut")

def action_super():
    print(">>> ACTION : Super")

def action_non():
    print(">>> ACTION : Non")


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

            # ===== DEBUG CONSOLE =====
            if geste != dernier_geste_affiche:
                print(f"[MODELE] {geste} ({score:.2f})")
                dernier_geste_affiche = geste

            # ===== DEBUG VIDEO =====
            cv2.putText(
                image,
                f"{geste} {score:.2f}",
                (10, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (0,255,0),
                2
            )

            # draw landmarks
            for lm in main:
                x = int(lm.x * image.shape[1])
                y = int(lm.y * image.shape[0])
                cv2.circle(image, (x,y), 3, (0,255,0), -1)

            # =====================
            # SUPER
            # =====================
            if geste == "Thumb_Up" and score > 0.7:
                if cool_super == 0:
                    action_super()
                    cool_super = 25

            # =====================
            # SALUT
            # =====================
            if geste == "Open_Palm":

                hist_salut.append(main[0].x)

                if len(hist_salut) == hist_salut.maxlen:
                    amp = max(hist_salut) - min(hist_salut)

                    if amp > 0.20 and cool_salut == 0:
                        action_salut()
                        cool_salut = 20
                        hist_salut.clear()

            # =====================
            # NON
            # =====================
            if geste == "Pointing_Up":

                hist_non.append(main[8].x)

                if len(hist_non) == hist_non.maxlen:
                    amp = max(hist_non) - min(hist_non)

                    if amp > 0.10 and cool_non == 0:
                        action_non()
                        cool_non = 20
                        hist_non.clear()

        # cooldowns
        if cool_salut > 0:
            cool_salut -= 1
        if cool_non > 0:
            cool_non -= 1
        if cool_super > 0:
            cool_super -= 1

        cv2.imshow("Gesture Recognizer", image)

        if cv2.waitKey(1) & 0xFF == 27:
            break

camera.release()
cv2.destroyAllWindows()
