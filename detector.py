"""Detecção das tags com técnicas clássicas e rastreio por fluxo óptico."""
import cv2
import numpy as np

import config as C

cv2.setNumThreads(2)    # imagens pequenas: criar mais threads custa mais do que rende

PX_CELULA = 8
LADO = C.CELULAS * PX_CELULA
CANONICO = np.array([[0, 0], [LADO, 0], [LADO, LADO], [0, LADO]], np.float32) - 0.5
NCC_DETECCAO = 0.85     # correlação mínima para aceitar uma tag nova
NCC_FLUXO = 0.70        # mais tolerante: a identidade já é conhecida (quadro borrado)
CONTRASTE_MIN = 12      # desvio-padrão mínimo das células (níveis de cinza)
LADO_MIN = 14           # px
MAX_QUADROS_FLUXO = 10  # sem redetectar, o LK acumula deriva


def _normalizar(v):
    v = v - v.mean(axis=-1, keepdims=True)
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


IDS = list(C.FACES)
# templates de todas as tags nas 4 rotações: (n_tags, 4, CELULAS²)
TEMPLATES = _normalizar(np.array([[np.rot90(C.matriz_tag(i), k).ravel() for k in range(4)] for i in IDS]))


PROX = [1, 2, 3, 0]     # índice do canto seguinte


def _area(q):
    """Área com sinal: positiva se os cantos estão em sentido horário na imagem."""
    (a, b), (c, d), (e, f), (g, h) = q.tolist()
    return 0.5 * ((e - a) * (h - b) - (g - a) * (f - b) + (c - a) * (f - b) - (e - a) * (d - b))


def _lados(q):
    d = q - q[PROX]
    return np.sqrt((d * d).sum(axis=1))


def correlacoes(cinza, quad):
    """Desfaz a perspectiva por homografia e correlaciona (NCC) com os templates."""
    H = cv2.getPerspectiveTransform(quad.astype(np.float32), CANONICO)
    p = cv2.warpPerspective(cinza, H, (LADO, LADO), flags=cv2.INTER_LINEAR)
    cel = p.reshape(C.CELULAS, PX_CELULA, C.CELULAS, PX_CELULA)[:, 2:-2, :, 2:-2].mean(axis=(1, 3)).ravel()
    if cel.std() < CONTRASTE_MIN:
        return None
    return TEMPLATES @ _normalizar(cel)


N_AMOSTRAS = 16
_FRACOES = np.linspace(0.12, 0.88, N_AMOSTRAS)[None, :, None]


def refinar(cinza, quad):
    """Cantos subpixel: localiza a borda preto->branco ao longo da normal de cada lado,
    ajusta uma reta por lado (mínimos quadrados) e intersecta retas vizinhas.
    Mais preciso que cornerSubPix, cuja janela enxerga a margem branca e a aresta do cubo."""
    q = quad.astype(np.float64)
    for passada in range(2):
        celula = _lados(q).min() / C.CELULAS
        w = np.clip(celula * (0.6 if passada == 0 else 0.45), 1.5, 5)
        prox = q[PROX]
        d = prox - q
        d /= np.linalg.norm(d, axis=1, keepdims=True) + 1e-9
        n = np.column_stack([d[:, 1], -d[:, 0]])                        # normal para fora (sentido horário)
        base = q[:, None] + _FRACOES * (prox - q)[:, None]              # (4, N, 2)
        s = np.arange(-w, w + 0.25, 0.5)
        pts = (base[:, :, None] + s[None, None, :, None] * n[:, None, None]).astype(np.float32)
        perfil = cv2.remap(cinza, pts.reshape(4 * N_AMOSTRAS, len(s), 2), None, cv2.INTER_LINEAR,
                           borderMode=cv2.BORDER_REPLICATE).astype(np.float64)
        g = np.maximum(np.diff(perfil, axis=1), 0)                      # só transições escuro -> claro
        g[g < 0.3 * g.max(axis=1, keepdims=True)] = 0
        soma = g.sum(axis=1)
        desloc = (g @ ((s[1:] + s[:-1]) / 2) / np.maximum(soma, 1e-9)).reshape(4, N_AMOSTRAS)
        valido = (soma > 8).reshape(4, N_AMOSTRAS)
        retas = []
        for k in range(4):
            p, v = base[k] + desloc[k][:, None] * n[k], valido[k]
            if v.sum() < N_AMOSTRAS // 2:
                return None
            for _ in range(2):      # ajusta, descarta discrepantes e reajusta
                c = p[v].mean(0)
                x, y = (p[v] - c).T
                # direção principal dos pontos (autovetor 2x2 em forma fechada)
                ang = 0.5 * np.arctan2(2 * (x @ y), x @ x - y @ y)
                normal = np.array([-np.sin(ang), np.cos(ang)])
                r = np.abs((p - c) @ normal)
                novo = v & (r < max(0.3, 2.5 * np.median(r[v])))
                if novo.sum() < N_AMOSTRAS // 2:
                    break
                v = novo
            retas.append((normal, normal @ c))
        novos = []
        for k in range(4):
            ((a, b), e), ((c, d), f) = retas[k - 1], retas[k]
            det = a * d - b * c
            if abs(det) < 0.1:
                return None
            novos.append([(e * d - b * f) / det, (a * f - e * c) / det])
        novos = np.array(novos)
        if np.abs(novos - q).max() > 3 * w + 2:
            return None
        q = novos
    return q.astype(np.float32)


def detectar(cinza):
    """Devolve {id: cantos (4,2)} na ordem sup-esq, sup-dir, inf-dir, inf-esq da tag."""
    melhores, vistos = {}, []
    suave = cv2.GaussianBlur(cinza, (5, 5), 0)      # sem isso o ruído gera milhares de contornos
    for janela in (15, 41):     # duas escalas: tags pequenas e grandes na imagem
        binaria = cv2.adaptiveThreshold(suave, 255, cv2.ADAPTIVE_THRESH_MEAN_C,
                                        cv2.THRESH_BINARY_INV, janela, 7)
        contornos, _ = cv2.findContours(binaria, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
        for cont in contornos:
            if len(cont) < 4 * LADO_MIN * 0.7:
                continue
            ap = cv2.approxPolyDP(cont, 0.04 * cv2.arcLength(cont, True), True)
            if len(ap) != 4 or not cv2.isContourConvex(ap):
                continue
            q = ap.reshape(4, 2).astype(np.float32)
            if _area(q) < 0:
                q = q[::-1].copy()
            if _lados(q).min() < LADO_MIN * 0.5 or _area(q) < LADO_MIN ** 2 * 0.5:
                continue
            centro = q.mean(axis=0)
            if any(abs(centro - c).max() < 2 and abs(a / _area(q) - 1) < 0.3 for c, a in vistos):
                continue        # mesma tag já aceita na outra escala
            ncc = correlacoes(cinza, q)
            if ncc is None or ncc.max() < NCC_FLUXO:    # triagem barata antes do refinamento
                continue
            q = refinar(cinza, q)
            ncc = None if q is None else correlacoes(cinza, q)
            if ncc is None:
                continue
            i, k = np.unravel_index(np.argmax(ncc), ncc.shape)
            if ncc[i, k] >= NCC_DETECCAO and ncc[i, k] > melhores.get(IDS[i], (0,))[0]:
                melhores[IDS[i]] = (ncc[i, k], np.roll(q, k, axis=0))
                vistos.append((centro, _area(q)))
    return {i: q for i, (_, q) in melhores.items()}


class RastreadorTags:
    """Uma instância por câmera: detecta as tags e, quando a detecção de uma delas
    falha, leva seus cantos do quadro anterior ao atual com Lucas-Kanade."""

    def __init__(self):
        self.cinza = self.t = None
        self.tags = {}          # id -> cantos
        self.idade = {}         # id -> quadros seguidos só com fluxo
        self.velocidade = {}    # id -> px/s de cada canto

    def processar(self, img, t):
        cinza = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
        tags = detectar(cinza)
        idade = {i: 0 for i in tags}
        for i, q in self._fluxo(cinza, [i for i in self.tags if i not in tags]).items():
            tags[i], idade[i] = q, self.idade[i] + 1
        self.velocidade = {}
        if self.t is not None and 0 < t - self.t < 0.2:
            self.velocidade = {i: (q - self.tags[i]) / (t - self.t)
                               for i, q in tags.items() if i in self.tags}
        self.cinza, self.t, self.tags, self.idade = cinza, t, tags, idade
        return tags

    def _fluxo(self, cinza, ids):
        ids = [i for i in ids if self.idade[i] < MAX_QUADROS_FLUXO]
        if not ids:
            return {}
        p0 = np.concatenate([self.tags[i] for i in ids]).astype(np.float32).reshape(-1, 1, 2)
        lk = dict(winSize=(21, 21), maxLevel=3)
        p1, s1, _ = cv2.calcOpticalFlowPyrLK(self.cinza, cinza, p0, None, **lk)
        p2, s2, _ = cv2.calcOpticalFlowPyrLK(cinza, self.cinza, p1, None, **lk)   # ida e volta
        ok = (s1.ravel() == 1) & (s2.ravel() == 1) & (np.linalg.norm((p2 - p0).reshape(-1, 2), axis=1) < 1)
        saida = {}
        for n, i in enumerate(ids):
            q = p1[4 * n:4 * n + 4].reshape(4, 2)
            if not ok[4 * n:4 * n + 4].all() or _area(q) < LADO_MIN ** 2 * 0.5 or not cv2.isContourConvex(q):
                continue
            r = refinar(cinza, q)           # encaixa nas bordas e elimina a deriva do LK
            q = q if r is None else r
            ncc = correlacoes(cinza, q)     # o que foi seguido ainda se parece com a tag?
            if ncc is not None and ncc[IDS.index(i), 0] >= NCC_FLUXO:
                saida[i] = q
        return saida

    def tags_no_instante(self, t):
        """Cantos extrapolados para o instante t: compensa a falta de sincronismo."""
        dt = t - self.t
        if abs(dt) > 0.05:
            return dict(self.tags)
        return {i: q + self.velocidade[i] * dt if i in self.velocidade else q for i, q in self.tags.items()}
