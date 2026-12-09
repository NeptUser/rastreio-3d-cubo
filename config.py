"""Parâmetros do projeto. Unidades: metros, segundos e pixels."""
import cv2
import numpy as np

# --- Câmeras: escolha com `python escolher_cameras.py`, que preenche as duas linhas abaixo ---
# Aceita um caminho (/dev/v4l/by-id/..., /dev/video2) ou um índice inteiro.
# "Esquerda" e "direita" são do ponto de vista das câmeras.
CAM_ESQ = '/dev/v4l/by-id/usb-Microsoft_Microsoft®_LifeCam_Cinema_TM_-video-index0'
CAM_DIR = '/dev/v4l/by-path/pci-0000:00:14.0-usb-0:1:1.0-video-index0'
ESPELHAR = True             # só na tela, como um espelho (tecla m alterna); não afeta o cálculo
RESOLUCAO = (640, 480)      # a calibração só vale para a resolução em que foi feita
FPS = 30

# --- Tabuleiro de calibração ---
PADRAO = (9, 6)             # cantos internos (colunas, linhas)
TAM_QUADRADO = 0.025        # MEÇA no papel impresso e corrija aqui
PASTA_PARES = 'pares_calibracao'
ARQ_CALIBRACAO = 'calibracao.npz'

# --- Cubo ---
DICIONARIO = cv2.aruco.DICT_4X4_50
CELULAS = 6                 # 4 bits + borda preta de 1 célula de cada lado
LADO_CUBO = 0.060           # MEÇA no cubo montado
LADO_TAG = 0.048            # lado do quadrado preto da tag; MEÇA também

# id da tag: (nome, normal da face, direção "para cima" da tag), no referencial do cubo.
# Corresponde à planificação gerada por gerar_impressos.py.
FACES = {
    0: ('frente',   (0, 0, 1),  (0, 1, 0)),
    1: ('direita',  (1, 0, 0),  (0, 1, 0)),
    2: ('tras',     (0, 0, -1), (0, 1, 0)),
    3: ('esquerda', (-1, 0, 0), (0, 1, 0)),
    4: ('cima',     (0, 1, 0),  (0, 0, -1)),
    5: ('baixo',    (0, -1, 0), (0, 0, 1)),
}


def cantos_face(id_tag, lado=LADO_TAG):
    """Cantos 3D (sup-esq, sup-dir, inf-dir, inf-esq) de uma tag no referencial do cubo."""
    _, n, cima = FACES[id_tag]
    n, cima = np.array(n, float), np.array(cima, float)
    direita = np.cross(cima, n)          # direita de quem olha a face por fora
    c, h = n * LADO_CUBO / 2, lado / 2
    return np.array([c + h * (-direita + cima), c + h * (direita + cima),
                     c + h * (direita - cima), c + h * (-direita - cima)])


CANTOS_TAG = {i: cantos_face(i) for i in FACES}
CANTOS_FACE = {i: cantos_face(i, LADO_CUBO) for i in FACES}


def matriz_tag(id_tag):
    """Matriz CELULAS x CELULAS da tag (0 = preto, 1 = branco), incluindo a borda.
    O módulo aruco é usado só como tabela com o desenho das tags."""
    d = cv2.aruco.getPredefinedDictionary(DICIONARIO)
    return (cv2.aruco.generateImageMarker(d, id_tag, CELULAS) > 127).astype(np.float32)
