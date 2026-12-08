"""Pose 3D do cubo a partir dos cantos das tags nas duas câmeras."""
from dataclasses import dataclass

import cv2
import numpy as np

import config as C

ERRO_MAX = 3.0          # px: acima disso a pose é rejeitada
EPIPOLAR_MAX = 3.0      # px: |v_esq - v_dir| máximo no par retificado
HUBER = 1.0             # px


@dataclass
class Pose:
    R: np.ndarray       # rotação cubo -> câmera esquerda
    t: np.ndarray       # centro do cubo no referencial da câmera esquerda (m)
    erro: float         # RMS de reprojeção (px)
    estereo: bool       # False: só geometria monocular (menos precisa em Z)
    face: int           # id da face mais voltada para a câmera esquerda

    @property
    def angulos(self):
        """Rotação em graus (rx, ry, rz), com R = Rz Ry Rx."""
        R = self.R
        return np.degrees([np.arctan2(R[2, 1], R[2, 2]), np.arcsin(np.clip(-R[2, 0], -1, 1)),
                           np.arctan2(R[1, 0], R[0, 0])])


def alinhar(A, B):
    """Rotação e translação que levam A em B (mínimos quadrados, SVD)."""
    ca, cb = A.mean(0), B.mean(0)
    U, _, Vt = np.linalg.svd((A - ca).T @ (B - cb))
    R = Vt.T @ np.diag([1, 1, np.linalg.det(Vt.T @ U.T)]) @ U.T
    return R, cb - R @ ca


class EstimadorPose:
    def __init__(self, cal):
        self.cal = {k: np.asarray(v, float) for k, v in cal.items()}
        P1, P2 = self.cal['P1'], self.cal['P2']
        self.f, self.cx, self.cy = P1[0, 0], P1[0, 2], P1[1, 2]
        self.B = -P2[0, 3] / P2[0, 0]
        self.anterior = None        # (R, t) no referencial retificado
        self.desalinho = 0.0        # |v_esq - v_dir| típico (px); grande = câmeras se mexeram

    def _retificar(self, tags, lado):
        c = self.cal
        K, D, R, P = (c['Ke'], c['De'], c['R1'], c['P1']) if lado == 0 else (c['Kd'], c['Dd'], c['R2'], c['P2'])
        return {i: cv2.undistortPoints(q.astype(np.float64).reshape(-1, 1, 2), K, D, R=R, P=P).reshape(4, 2)
                for i, q in tags.items()}

    def triangular(self, pe, pd):
        """Par retificado: Z = fB/d."""
        Z = self.f * self.B / (pe[:, 0] - pd[:, 0])
        return np.column_stack([(pe[:, 0] - self.cx) * Z / self.f, (pe[:, 1] - self.cy) * Z / self.f, Z])

    def _residuos(self, R, t, M, uv, b):
        q = M @ R.T
        X = q + t
        x, z = X[:, 0] - b, np.maximum(X[:, 2], 1e-3)
        res = np.column_stack([self.f * x / z + self.cx, self.f * X[:, 1] / z + self.cy]) - uv
        n = np.linalg.norm(res, axis=1)
        custo = np.where(n < HUBER, n ** 2, HUBER * (2 * n - HUBER)).sum()
        return res, custo, q, x, X[:, 1], z, n

    def _refinar(self, R, t, M, uv, b, iteracoes=20):
        """Minimiza o erro de reprojeção nas duas câmeras (Levenberg-Marquardt, perda de Huber).
        b = 0 para pontos da câmera esquerda e B para os da direita."""
        lam, atual = 1e-3, self._residuos(R, t, M, uv, b)
        for _ in range(iteracoes):
            res, custo, q, x, y, z, n = atual
            zero = np.zeros_like(z)
            Jx = np.stack([np.column_stack([self.f / z, zero, -self.f * x / z ** 2]),
                           np.column_stack([zero, self.f / z, -self.f * y / z ** 2])], axis=1)
            # X = exp(w) R M + t  =>  dX/dw = -[q]x
            S = np.stack([np.column_stack([zero, q[:, 2], -q[:, 1]]),
                          np.column_stack([-q[:, 2], zero, q[:, 0]]),
                          np.column_stack([q[:, 1], -q[:, 0], zero])], axis=1)
            J = np.concatenate([Jx @ S, Jx], axis=2).reshape(-1, 6)
            w = np.repeat(np.minimum(1, HUBER / np.maximum(n, 1e-9)), 2)
            A, g = J.T @ (w[:, None] * J), J.T @ (w * res.ravel())
            passo = -np.linalg.solve(A + lam * np.diag(np.diag(A)) + 1e-12 * np.eye(6), g)
            Rn, tn = cv2.Rodrigues(passo[:3])[0] @ R, t + passo[3:]
            novo = self._residuos(Rn, tn, M, uv, b)
            if novo[1] < custo:
                R, t, atual, lam = Rn, tn, novo, lam * 0.1
                if custo - novo[1] < 1e-6 * custo:
                    break
            else:
                lam *= 10
                if lam > 1e6:
                    break
        return R, t, atual[1]

    def _hipoteses(self, e, d):
        """Poses iniciais (R, t): triangulação, homografia de uma tag e quadro anterior."""
        hip = [self.anterior] if self.anterior else []
        comuns = [i for i in e if i in d and np.abs(e[i][:, 1] - d[i][:, 1]).max() < EPIPOLAR_MAX
                  and (e[i][:, 0] - d[i][:, 0]).min() > 1]
        if comuns:
            X = np.vstack([self.triangular(e[i], d[i]) for i in comuns])
            hip.append(alinhar(np.vstack([C.CANTOS_TAG[i] for i in comuns]), X))
        # uma tag plana vista de uma câmera admite duas poses parecidas: testam-se ambas
        K = self.cal['P1'][:, :3]
        for tags, b in ((e, 0.0), (d, self.B)):
            if not tags:
                continue
            i = max(tags, key=lambda k: cv2.contourArea(tags[k].astype(np.float32)))
            _, rv, tv, _ = cv2.solvePnPGeneric(C.CANTOS_TAG[i], tags[i].reshape(-1, 1, 2), K, None,
                                               flags=cv2.SOLVEPNP_IPPE)
            hip += [(cv2.Rodrigues(r)[0], v.ravel() + [b, 0, 0]) for r, v in zip(rv, tv)]
        return hip, bool(comuns)

    def estimar(self, tags_e, tags_d):
        e, d = self._retificar(tags_e, 0), self._retificar(tags_d, 1)
        comuns = [i for i in e if i in d]
        if comuns:
            v = np.median(np.concatenate([np.abs(e[i][:, 1] - d[i][:, 1]) for i in comuns]))
            self.desalinho = 0.8 * self.desalinho + 0.2 * v
        if not e and not d:
            self.anterior = None
            return None
        M = np.vstack([C.CANTOS_TAG[i] for i in [*e, *d]])
        uv = np.vstack([*e.values(), *d.values()])
        b = np.repeat([0.0, self.B], [4 * len(e), 4 * len(d)])

        hip, estereo = self._hipoteses(e, d)
        sol = [self._refinar(R, t, M, uv, b) for R, t in hip]
        sol = [s for s in sol if s[1][2] > 0.03]
        if not sol:
            self.anterior = None
            return None
        melhor = min(sol, key=lambda s: s[2])
        if self.anterior:
            # entre soluções quase equivalentes, fica a mais próxima da orientação anterior
            perto = [s for s in sol if s[2] < 1.5 * melhor[2] + 0.05 * len(M)]
            melhor = max(perto, key=lambda s: np.trace(self.anterior[0].T @ s[0]))
        R, t, _ = melhor
        erro = float(np.sqrt((self._residuos(R, t, M, uv, b)[0] ** 2).sum(1).mean()))
        if erro > ERRO_MAX:
            self.anterior = None
            return None
        self.anterior = (R, t)

        # do referencial retificado para o da câmera esquerda real
        R1 = self.cal['R1']
        R, t = R1.T @ R, R1.T @ t
        def frontal(i):     # cosseno entre a normal da face e a direção da câmera
            n, centro = R @ np.array(C.FACES[i][1], float), R @ C.CANTOS_FACE[i].mean(0) + t
            return -n @ centro / np.linalg.norm(centro)
        return Pose(R, t, erro, estereo, max(C.FACES, key=frontal))

    def projetar(self, X, lado):
        """Projeta pontos do referencial da câmera esquerda na imagem original."""
        c = self.cal
        if lado == 0:
            return cv2.projectPoints(X, np.zeros(3), np.zeros(3), c['Ke'], c['De'])[0].reshape(-1, 2)
        return cv2.projectPoints(X, cv2.Rodrigues(c['R'])[0], c['T'], c['Kd'], c['Dd'])[0].reshape(-1, 2)
