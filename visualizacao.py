"""Painel em tempo real: câmeras anotadas, gráfico 3D e curvas x(t), y(t), z(t).
Desenhado direto com OpenCV, porque o matplotlib 3D não acompanha 30 quadros/s."""
from collections import deque

import cv2
import numpy as np

import config as C

FONTE = cv2.FONT_HERSHEY_SIMPLEX
EIXOS = [(60, 60, 235), (60, 200, 60), (235, 130, 40)]      # x, y, z (BGR)
COR_FACE = {0: (80, 80, 230), 1: (80, 200, 80), 2: (230, 140, 60),
            3: (60, 210, 230), 4: (210, 90, 200), 5: (200, 200, 90)}
LARG, ALT = 640, 480
JANELA_T = 10.0     # s


def _p(v):
    return int(round(float(v[0]))), int(round(float(v[1])))


class Painel:
    def __init__(self, titulo='Rastreio 3D'):
        self.titulo = titulo
        self.az, self.el, self.zoom = np.radians(-35), np.radians(25), 1.0
        self.historico = deque(maxlen=2000)     # (t, posição ou None)
        self.alcance = 1.0
        self.mouse = None
        self.espelhar = C.ESPELHAR

    def abrir(self):
        cv2.namedWindow(self.titulo, cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO)
        cv2.resizeWindow(self.titulo, 2 * LARG, 2 * ALT)
        cv2.setMouseCallback(self.titulo, self._mouse)

    def _mouse(self, ev, x, y, flags, _):
        if ev == cv2.EVENT_LBUTTONDOWN:
            self.mouse = (x, y)
        elif ev == cv2.EVENT_LBUTTONUP:
            self.mouse = None
        elif ev == cv2.EVENT_MOUSEMOVE and self.mouse:
            self.az += (x - self.mouse[0]) * 0.008
            self.el = np.clip(self.el + (y - self.mouse[1]) * 0.008, -1.5, 1.5)
            self.mouse = (x, y)
        elif ev == cv2.EVENT_MOUSEWHEEL:
            self.zoom *= 1.1 if cv2.getMouseWheelDelta(flags) > 0 else 1 / 1.1

    # ---------- imagens das câmeras ----------
    def anotar(self, img, rastreador, pose, estimador, lado):
        # espelha a imagem antes de desenhar, para o texto não sair invertido;
        # os pontos calculados na imagem original passam por m()
        w = img.shape[1]
        img = cv2.flip(img, 1) if self.espelhar else img.copy()
        m = (lambda q: np.column_stack([w - 1 - q[:, 0], q[:, 1]])) if self.espelhar else (lambda q: q)
        for i, q in rastreador.tags.items():
            q = m(q)
            fluxo = rastreador.idade[i] > 0
            cv2.polylines(img, [np.round(q).astype(np.int32)], True, (0, 165, 255) if fluxo else (0, 255, 0), 2)
            cv2.circle(img, _p(q[0]), 4, (0, 0, 255), -1)
            cv2.putText(img, f'{i} {C.FACES[i][0]}' + (' (LK)' if fluxo else ''), _p(q.mean(0) - [25, 0]),
                        FONTE, 0.45, (255, 0, 255), 1, cv2.LINE_AA)
        if pose:
            a = C.LADO_CUBO
            o = m(estimador.projetar(np.vstack([np.zeros(3), np.eye(3) * a]) @ pose.R.T + pose.t, lado))
            for k in range(3):
                cv2.arrowedLine(img, _p(o[0]), _p(o[k + 1]), EIXOS[k], 2, cv2.LINE_AA, tipLength=0.15)
        cv2.putText(img, 'esquerda' if lado == 0 else 'direita', (10, 22), FONTE, 0.6, (255, 255, 0), 2)
        return cv2.resize(img, (LARG, ALT)) if img.shape[:2] != (ALT, LARG) else img

    # ---------- gráfico 3D ----------
    def _proj(self, X):
        """Câmera virtual orbitando a cena. No gráfico: x à direita, y para cima, z = profundidade."""
        P = np.atleast_2d(X) * [-1 if self.espelhar else 1, -1, 1] - [0, 0, self.alcance / 2]
        ca, sa, ce, se = np.cos(self.az), np.sin(self.az), np.cos(self.el), np.sin(self.el)
        P = P @ np.array([[ca, 0, sa], [0, 1, 0], [-sa, 0, ca]]).T
        P = P @ np.array([[1, 0, 0], [0, ce, se], [0, -se, ce]]).T
        z = np.maximum(P[:, 2] + 2.2 * self.alcance, 0.05)
        f = 900 * self.zoom
        return np.column_stack([LARG / 2 + f * P[:, 0] / z, ALT / 2 - f * P[:, 1] / z]), z

    def _linha(self, img, a, b, cor, esp=1):
        p, _ = self._proj(np.array([a, b], float))
        cv2.line(img, _p(p[0]), _p(p[1]), cor, esp, cv2.LINE_AA)

    def grafico_3d(self, pose, T, R):
        img = np.full((ALT, LARG, 3), 28, np.uint8)
        if pose:
            self.alcance = max(self.alcance, np.ceil((pose.t[2] + 0.1) * 4) / 4)
        A, chao, passo = self.alcance, 0.25, 0.1 if self.alcance <= 1.5 else 0.5
        m = np.ceil(A / 2 / passo) * passo
        for x in np.arange(-m, m + 1e-6, passo):
            self._linha(img, (x, chao, 0), (x, chao, A), (65, 65, 65))
        for z in np.arange(0, A + 1e-6, passo):
            self._linha(img, (-m, chao, z), (m, chao, z), (65, 65, 65))
            if round(z / passo) % 2 == 0:
                cv2.putText(img, f'{z:.1f}', _p(self._proj([m + 0.02, chao, z])[0][0]), FONTE, 0.38, (150, 150, 150), 1,
                            cv2.LINE_AA)
        # eixos do referencial (câmera esquerda) e as duas câmeras
        for k, nome in enumerate('XYZ'):
            fim = np.eye(3)[k] * 0.15
            self._linha(img, (0, 0, 0), fim, EIXOS[k], 2)
            cv2.putText(img, nome, _p(self._proj(fim * 1.15)[0][0]), FONTE, 0.45, EIXOS[k], 1, cv2.LINE_AA)
        base = np.array([[-4, -3, 6], [4, -3, 6], [4, 3, 6], [-4, 3, 6]]) * 0.008
        for Rc, c in ((np.eye(3), np.zeros(3)), (R.T, -R.T @ T)):
            q = base @ Rc.T + c
            for k in range(4):
                self._linha(img, c, q[k], (200, 200, 200))
                self._linha(img, q[k], q[(k + 1) % 4], (200, 200, 200))
        # trajetória
        rastro = [p for _, p in list(self.historico)[-300:]]
        for k in range(1, len(rastro)):
            if rastro[k] is not None and rastro[k - 1] is not None:
                self._linha(img, rastro[k - 1], rastro[k], (0, int(80 + 150 * k / len(rastro)), 255), 2)
        if pose:
            self._linha(img, pose.t, (pose.t[0], chao, pose.t[2]), (120, 120, 120))     # sombra no chão
            faces = []
            for i in C.FACES:
                p, z = self._proj(C.CANTOS_FACE[i] @ pose.R.T + pose.t)
                faces.append((z.mean(), i, np.round(p).astype(np.int32)))
            for _, i, p in sorted(faces, key=lambda f: -f[0]):      # de trás para a frente
                cv2.fillConvexPoly(img, p, COR_FACE[i], cv2.LINE_AA)
                cv2.polylines(img, [p], True, (255, 255, 255), 1, cv2.LINE_AA)
        cv2.putText(img, 'arraste: girar | roda: zoom | m: espelhar | c: limpar | q: sair', (10, ALT - 10), FONTE, 0.42,
                    (150, 150, 150), 1, cv2.LINE_AA)
        return img

    # ---------- curvas no tempo e textos ----------
    def curvas(self, pose, fps, dt):
        img = np.full((ALT, LARG, 3), 28, np.uint8)
        def txt(s, y, cor=(230, 230, 230), esc=0.55):
            cv2.putText(img, s, (12, y), FONTE, esc, cor, 1, cv2.LINE_AA)
        if pose:
            x, y, z = pose.t * 100
            rx, ry, rz = pose.angulos
            txt(f'posicao (cm):  x {x:7.1f}   y {y:7.1f}   z {z:7.1f}', 26)
            txt(f'rotacao (graus):  rx {rx:6.1f}   ry {ry:6.1f}   rz {rz:6.1f}', 50)
            txt(f'face para a camera: {C.FACES[pose.face][0]} (id {pose.face})', 74, COR_FACE[pose.face])
            txt(f'{"estereo" if pose.estereo else "monocular (Z menos preciso)"} | reproj. {pose.erro:.2f} px | '
                f'{fps:.0f} fps | dt cameras {dt * 1000:+.0f} ms', 98, (170, 170, 170), 0.45)
        else:
            txt('cubo nao encontrado', 26, (80, 80, 255))
            txt(f'{fps:.0f} fps', 98, (170, 170, 170), 0.45)
        if not self.historico:
            return img
        agora = self.historico[-1][0]
        dados = [(t, p) for t, p in self.historico if t > agora - JANELA_T]
        x0, x1, h = 60, LARG - 12, 112
        for k, nome in enumerate('xyz'):
            y0 = 116 + k * (h + 8)
            cv2.rectangle(img, (x0, y0), (x1, y0 + h), (70, 70, 70), 1)
            cv2.putText(img, f'{nome} cm', (8, y0 + h // 2), FONTE, 0.42, EIXOS[k], 1, cv2.LINE_AA)
            v = np.array([p[k] * 100 for _, p in dados if p is not None])
            if not len(v):
                continue
            meio, meia = (v.max() + v.min()) / 2, max((v.max() - v.min()) / 2 * 1.1, 2.0)
            cv2.putText(img, f'{meio + meia:.0f}', (28, y0 + 10), FONTE, 0.36, (150, 150, 150), 1, cv2.LINE_AA)
            cv2.putText(img, f'{meio - meia:.0f}', (28, y0 + h), FONTE, 0.36, (150, 150, 150), 1, cv2.LINE_AA)
            ant = None
            for t, p in dados:      # falhas de rastreio aparecem como interrupções na curva
                pt = None if p is None else (int(x1 - (agora - t) / JANELA_T * (x1 - x0)),
                                             int(y0 + h / 2 - (p[k] * 100 - meio) / meia * h / 2))
                if pt and ant:
                    cv2.line(img, ant, pt, EIXOS[k], 1, cv2.LINE_AA)
                ant = pt
        return img

    def montar(self, imgs, rastreadores, pose, estimador, t, fps, dt):
        self.historico.append((t, None if pose is None else pose.t))
        cams = [self.anotar(imgs[l], rastreadores[l], pose, estimador, l) for l in (0, 1)]
        if estimador.desalinho > 3:
            for img in cams:
                cv2.rectangle(img, (0, ALT - 52), (LARG, ALT), (0, 0, 160), -1)
                cv2.putText(img, f'Calibracao nao confere ({estimador.desalinho:.0f} px fora da linha epipolar).',
                            (8, ALT - 31), FONTE, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
                cv2.putText(img, 'Uma camera se mexeu? Fixe as duas e calibre de novo.', (8, ALT - 10), FONTE, 0.5,
                            (255, 255, 255), 1, cv2.LINE_AA)
        if self.espelhar:       # como num espelho, a câmera da esquerda fica do lado direito da tela
            cams = cams[::-1]
        g3d = self.grafico_3d(pose, estimador.cal['T'], estimador.cal['R'])
        return np.vstack([np.hstack(cams), np.hstack([g3d, self.curvas(pose, fps, dt)])])
