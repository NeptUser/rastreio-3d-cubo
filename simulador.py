"""Par estéreo sintético com gabarito, para testar sem câmeras."""
import cv2
import numpy as np

import config as C

SS = 2      # superamostragem (antisserrilhado)


class Simulador:
    def __init__(self, semente=0, atraso=0.0, ruido=3.0):
        """atraso: segundos entre a captura da câmera esquerda e a da direita."""
        self.rng = np.random.default_rng(semente)
        self.atraso, self.ruido = atraso, ruido
        self.K = [np.array([[610., 0, 325], [0, 608, 236], [0, 0, 1]]),
                  np.array([[602., 0, 314], [0, 603, 246], [0, 0, 1]])]
        self.D = [np.array([-0.12, 0.06, 0.0005, -0.0004, 0]), np.array([-0.10, 0.04, -0.0003, 0.0006, 0])]
        self.R = cv2.Rodrigues(np.radians([0.8, 2.5, -0.6]))[0]
        self.T = np.array([-0.12, 0.002, 0.003])
        w, h = C.RESOLUCAO
        g = np.stack(np.meshgrid(np.arange(w), np.arange(h)), -1).reshape(-1, 1, 2).astype(np.float64)
        # cada pixel da imagem distorcida busca sua posição na imagem pinhole ideal
        self.mapas = [((cv2.undistortPoints(g, K, D, P=K).reshape(h, w, 2) + 0.5) * SS - 0.5).astype(np.float32)
                      for K, D in zip(self.K, self.D)]
        fundo = cv2.resize(self.rng.uniform(60, 190, (12, 16)).astype(np.float32), (w * SS, h * SS),
                           interpolation=cv2.INTER_CUBIC)
        for _ in range(25):     # objetos retangulares ao fundo, para tentar enganar o detector
            x, y = self.rng.integers(0, w * SS), self.rng.integers(0, h * SS)
            a, b = self.rng.integers(30, 200, 2)
            cv2.rectangle(fundo, (int(x), int(y)), (int(x + a), int(y + b)), float(self.rng.uniform(20, 230)), -1)
        self.fundo = fundo
        self.texturas = {i: self._textura_face(i) for i in C.FACES}
        self.textura_tab = self._textura_tabuleiro()

    @staticmethod
    def _textura_face(i, px=480):
        t = int(round(px * C.LADO_TAG / C.LADO_CUBO))
        o = (px - t) // 2
        tex = np.full((px, px), 225, np.float32)
        tex[o:o + t, o:o + t] = 25 + 200 * cv2.resize(C.matriz_tag(i), (t, t), interpolation=cv2.INTER_NEAREST)
        return tex

    @staticmethod
    def _textura_tabuleiro(q=60):
        nx, ny = C.PADRAO[0] + 1, C.PADRAO[1] + 1
        j, i = np.mgrid[0:ny * q, 0:nx * q] // q
        return cv2.copyMakeBorder(np.where((i + j) % 2 == 0, 25, 225).astype(np.float32),
                                  q, q, q, q, cv2.BORDER_CONSTANT, value=225)

    def _renderizar(self, lado, planos):
        """planos: lista de (textura, 4 cantos 3D no referencial da câmera esquerda)."""
        img = self.fundo.copy()
        tam = img.shape[::-1]
        for tex, X in planos:
            if lado == 1:
                X = X @ self.R.T + self.T
            n = np.cross(X[1] - X[0], X[3] - X[0])
            if n @ X.mean(0) <= 0 or X[:, 2].min() < 0.05:      # face de costas
                continue
            p = X @ self.K[lado].T
            p = (p[:, :2] / p[:, 2:] + 0.5) * SS - 0.5
            h, w = tex.shape
            # reduz a textura para perto do tamanho na tela (evita aliasing)
            esc = max(np.linalg.norm(p[1] - p[0]), np.linalg.norm(p[3] - p[0])) / w
            if esc < 0.5:
                tex = cv2.resize(tex, None, fx=2 * esc, fy=2 * esc, interpolation=cv2.INTER_AREA)
                h, w = tex.shape
            # desenha só no retângulo que envolve a face
            x0, y0 = np.maximum(np.floor(p.min(0)).astype(int) - 2, 0)
            x1, y1 = np.minimum(np.ceil(p.max(0)).astype(int) + 3, tam)
            if x1 <= x0 or y1 <= y0:
                continue
            p = p - [x0, y0]
            H = cv2.getPerspectiveTransform(np.float32([[0, 0], [w, 0], [w, h], [0, h]]) - 0.5, p.astype(np.float32))
            brilho = 0.75 + 0.25 * abs(n[2]) / np.linalg.norm(n)
            q = cv2.warpPerspective(tex * brilho, H, (int(x1 - x0), int(y1 - y0)), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            m = np.zeros(q.shape, np.uint8)
            cv2.fillConvexPoly(m, np.round(p * 16).astype(np.int32), 1, shift=4)
            img[y0:y1, x0:x1][m > 0] = q[m > 0]
        img = cv2.GaussianBlur(img, (0, 0), 0.6 * SS)
        img = cv2.remap(img, self.mapas[lado], None, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        img += self.rng.normal(0, self.ruido, img.shape)
        return np.clip(img, 0, 255).astype(np.uint8)

    def pose_cubo(self, t):
        """Gabarito: trajetória suave com o cubo girando em torno dos três eixos."""
        pos = np.array([0.06 + 0.14 * np.sin(0.9 * t), 0.08 * np.sin(1.3 * t + 1), 0.62 + 0.20 * np.sin(0.6 * t)])
        R = cv2.Rodrigues(np.array([0.5 * t, 0, 0]))[0] @ cv2.Rodrigues(np.array([0, 0.8 * t, 0.3 * np.sin(t)]))[0]
        return R, pos

    def quadro_cubo(self, t):
        imgs = []
        for lado, instante in ((0, t), (1, t + self.atraso)):
            R, p = self.pose_cubo(instante)
            imgs.append(self._renderizar(lado, [(self.texturas[i], C.CANTOS_FACE[i] @ R.T + p) for i in C.FACES]))
        return imgs

    def pares_tabuleiro(self, n=30):
        nx, ny = C.PADRAO[0] + 1, C.PADRAO[1] + 1
        W, H = (nx + 2) * C.TAM_QUADRADO / 2, (ny + 2) * C.TAM_QUADRADO / 2
        X = np.array([[-W, -H, 0], [W, -H, 0], [W, H, 0], [-W, H, 0]])
        pares = []
        for _ in range(n):
            R = cv2.Rodrigues(self.rng.uniform(-0.5, 0.5, 3))[0]
            p = self.rng.uniform([-0.06, -0.08, 0.42], [0.18, 0.08, 0.75])
            pares.append(tuple(self._renderizar(l, [(self.textura_tab, X @ R.T + p)]) for l in (0, 1)))
        return pares


class CamerasSimuladas:
    """Mesma interface de cameras.ParEstereo."""

    def __init__(self, sim):
        import time
        self.relogio, self.sim, self.t0 = time, sim, time.monotonic()

    def ler(self):
        t = self.relogio.monotonic() - self.t0
        e, d = self.sim.quadro_cubo(t)
        return t, cv2.cvtColor(e, cv2.COLOR_GRAY2BGR), t + self.sim.atraso, cv2.cvtColor(d, cv2.COLOR_GRAY2BGR)

    def fechar(self):
        pass
