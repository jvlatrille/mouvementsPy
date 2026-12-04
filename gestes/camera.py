"""Lecture webcam dans un thread a part.

Sans cela, la boucle alterne "attendre la prochaine image" puis "calculer":
les deux se font a la queue leu leu, le debit tombe sous celui de la camera,
et OpenCV sert souvent une image deja perimee gardee en tampon, ce qui
ajoute du retard entre la main reelle et ce qu'on voit. Ici la camera lit
en continu et le calcul prend toujours l'image la plus recente.
"""

from __future__ import annotations

import threading

import cv2


class LecteurCamera:
    def __init__(self, indice: int):
        self.camera = cv2.VideoCapture(indice)
        if not self.camera.isOpened():
            raise SystemExit(f"impossible d'ouvrir la camera {indice}")
        # MJPEG permet 30 fps en 640x480 sur la plupart des webcams, et un
        # tampon d'une image evite de lire du passe.
        self.camera.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        self.camera.set(cv2.CAP_PROP_BUFFERSIZE, 1)

        self.verrou = threading.Condition()
        self.image = None
        self.numero = 0
        self.vu = 0
        self.ok = True
        self.arret = False
        self.fil = threading.Thread(target=self.boucle, daemon=True)
        self.fil.start()

    def boucle(self) -> None:
        while not self.arret:
            ok, image = self.camera.read()
            with self.verrou:
                self.ok = ok
                self.image = image
                self.numero += 1
                self.verrou.notify_all()
            if not ok:
                break

    def read(self):
        """Image la plus recente, jamais deux fois la meme."""
        with self.verrou:
            self.verrou.wait_for(lambda: self.numero > self.vu or self.arret,
                                 timeout=2.0)
            if self.numero == self.vu:
                return False, None
            self.vu = self.numero
            return self.ok, self.image

    def release(self) -> None:
        self.arret = True
        self.fil.join(timeout=1.0)
        self.camera.release()


def fenetre_fermee(nom: str) -> bool:
    """Vrai si l'utilisateur a clique sur la croix de la fenetre. OpenCV ne
    signale pas ce clic: waitKey continue de repondre 0 et imshow rouvre la
    fenetre a l'image suivante."""
    try:
        return cv2.getWindowProperty(nom, cv2.WND_PROP_VISIBLE) < 1
    except cv2.error:
        return True
