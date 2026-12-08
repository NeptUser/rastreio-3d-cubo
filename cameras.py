"""Captura estéreo com duas webcams USB.

Webcams comuns não têm disparo sincronizado. Cada câmera é lida em sua própria
thread, com instante de captura, e o par devolvido é o de instantes mais próximos."""
import threading
import time
from collections import deque

import cv2

import config as C


class Camera:
    def __init__(self, indice):
        if indice is None:
            raise RuntimeError('Câmeras não definidas: rode `python escolher_cameras.py`.')
        self.cap = cv2.VideoCapture(indice, cv2.CAP_V4L2)
        if not self.cap.isOpened():
            raise RuntimeError(f'Não foi possível abrir a câmera {indice}. '
                               'A câmera está conectada? Rode `python escolher_cameras.py` para ver as disponíveis.')
        # MJPG: duas câmeras sem compressão costumam estourar a banda do USB
        self.cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*'MJPG'))
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, C.RESOLUCAO[0])
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, C.RESOLUCAO[1])
        self.cap.set(cv2.CAP_PROP_FPS, C.FPS)
        self.cap.set(cv2.CAP_PROP_AUTOFOCUS, 0)   # mudar o foco muda K
        ok, img = self.cap.read()
        if not ok:
            self.cap.release()
            raise RuntimeError(f'A câmera {indice} abriu, mas não entrega imagens.')
        if img.shape[1::-1] != C.RESOLUCAO:
            self.cap.release()
            raise RuntimeError(f'Câmera {indice} entrega {img.shape[1::-1]}, e não {C.RESOLUCAO}. '
                               'Ajuste RESOLUCAO em config.py.')
        self.quadros = deque(maxlen=4)
        self.ativa = True
        self.thread = threading.Thread(target=self._ler, daemon=True)
        self.thread.start()

    def _ler(self):
        while self.ativa:
            ok, img = self.cap.read()
            agora = time.monotonic()
            if not ok:
                self.ativa = False
                break
            # o V4L2 informa o instante (relógio monotônico) em que o quadro chegou
            t = self.cap.get(cv2.CAP_PROP_POS_MSEC) / 1000
            self.quadros.append((t if abs(agora - t) < 1 else agora, img))

    def fechar(self):
        self.ativa = False
        self.thread.join(timeout=2)
        self.cap.release()


class ParEstereo:
    def __init__(self, esq=C.CAM_ESQ, dir_=C.CAM_DIR):
        self.esq = Camera(esq)
        try:
            self.dir = Camera(dir_)
        except RuntimeError:
            self.esq.fechar()
            raise
        self.ultimo = (-1.0, -1.0)

    def ler(self):
        """Próximo par (t_esq, img_esq, t_dir, img_dir); None se uma câmera parar."""
        limite = time.monotonic() + 3
        while self.esq.ativa and self.dir.ativa and time.monotonic() < limite:
            es = [q for q in list(self.esq.quadros) if q[0] > self.ultimo[0]]
            ds = [q for q in list(self.dir.quadros) if q[0] > self.ultimo[1]]
            if es and ds:
                # fixa o quadro mais recente da câmera mais atrasada e casa o outro com ele
                alvo = min(es[-1][0], ds[-1][0])
                e = min(es, key=lambda q: abs(q[0] - alvo))
                d = min(ds, key=lambda q: abs(q[0] - alvo))
                self.ultimo = (e[0], d[0])
                return e[0], e[1], d[0], d[1]
            time.sleep(0.001)
        return None

    def fechar(self):
        self.esq.fechar()
        self.dir.fechar()
