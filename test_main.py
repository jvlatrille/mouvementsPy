import cv2
import mediapipe as mp
from collections import deque

# =========================
# CONFIG MEDIAPIPE
# =========================

BaseOptions = mp.tasks.BaseOptions
HandLandmarker = mp.tasks.vision.HandLandmarker
HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
VisionRunningMode = mp.tasks.vision.RunningMode

options = HandLandmarkerOptions(
    base_options=BaseOptions(
        model_asset_path="models/hand_landmarker.task"
    ),
    running_mode=VisionRunningMode.VIDEO,
    num_hands=1
)

# =========================
# VARIABLES
# =========================

hist_wrist_x = deque(maxlen=15)
hist_index_y = deque(maxlen=10)
hist_index_x = deque(maxlen=10)

last_dir_salut = 0
changes_salut = 0

cool_salut = 0
cool_viens = 0
cool_super = 0
cool_non = 0


# =========================
# ACTIONS
# =========================

def action_coucou():
    print("Salut")

def action_viens():
    print("je viens")

def action_super():
    print("Super")

def action_non():
    print("Non")


# =========================
# OUTILS GESTES
# =========================

def doigt_leve(main, tip, pip):
    return main[tip].y < main[pip].y


def main_ouverte(main):
    doigts = [(8,6),(12,10),(16,14),(20,18)]
    return sum(doigt_leve(main,t,p) for t,p in doigts) >= 3


def paume_face_camera(main):
    # approximation simple
    return main[5].x < main[17].x


def index_plie(main):
    return main[8].y > main[6].y


def pouce_leve(main):
    # pouce vers le haut
    return main[4].y < main[3].y


def autres_doigts_plie(main):
    doigts = [(8,6),(12,10),(16,14),(20,18)]
    return all(main[t].y > main[p].y for t,p in doigts)


def index_seul_leve(main):
    return (
        doigt_leve(main,8,6)
        and not doigt_leve(main,12,10)
        and not doigt_leve(main,16,14)
        and not doigt_leve(main,20,18)
    )


# =========================
# CAMERA
# =========================

camera = cv2.VideoCapture(0)

with HandLandmarker.create_from_options(options) as landmarker:

    frame_id = 0

    while True:
        ok, image = camera.read()
        if not ok:
            break

        image = cv2.flip(image, 1)

        mp_image = mp.Image(
            image_format=mp.ImageFormat.SRGB,
            data=image
        )

        result = landmarker.detect_for_video(mp_image, frame_id)
        frame_id += 1

        if result.hand_landmarks:

            main = result.hand_landmarks[0]

            # ----- DRAW -----
            for lm in main:
                x = int(lm.x * image.shape[1])
                y = int(lm.y * image.shape[0])
                cv2.circle(image, (x,y), 4, (0,255,0), -1)

            # =============================
            # SALUT (coucou)
            # =============================
            if main_ouverte(main) and paume_face_camera(main):

                wrist_x = main[0].x
                hist_wrist_x.append(wrist_x)

                if len(hist_wrist_x) >= 3:

                    dx = hist_wrist_x[-1] - hist_wrist_x[-2]
                    direction = 1 if dx > 0 else -1

                    if last_dir_salut != 0 and direction != last_dir_salut:
                        changes_salut += 1

                    last_dir_salut = direction

                    if changes_salut >= 3 and cool_salut == 0:
                        action_coucou()
                        changes_salut = 0
                        cool_salut = 20

            # =============================
            # VIENS (index plié haut/bas)
            # =============================
            if index_plie(main):

                hist_index_y.append(main[8].y)

                if len(hist_index_y) == hist_index_y.maxlen:
                    amp = max(hist_index_y) - min(hist_index_y)

                    if amp > 0.08 and cool_viens == 0:
                        action_viens()
                        cool_viens = 20
                        hist_index_y.clear()

            # =============================
            # SUPER (pouce en l'air)
            # =============================
            if pouce_leve(main) and autres_doigts_plie(main):
                if cool_super == 0:
                    action_super()
                    cool_super = 30

            # =============================
            # NON (index caméra + gauche/droite)
            # =============================
            if index_seul_leve(main):

                hist_index_x.append(main[8].x)

                if len(hist_index_x) == hist_index_x.maxlen:

                    amp_x = max(hist_index_x) - min(hist_index_x)

                    if amp_x > 0.10 and cool_non == 0:
                        action_non()
                        cool_non = 20
                        hist_index_x.clear()

        # ===== cooldown =====
        if cool_salut > 0:
            cool_salut -= 1
        if cool_viens > 0:
            cool_viens -= 1
        if cool_super > 0:
            cool_super -= 1
        if cool_non > 0:
            cool_non -= 1

        cv2.imshow("Hand Tracking", image)

        if cv2.waitKey(1) & 0xFF == 27:
            break

camera.release()
cv2.destroyAllWindows()
