"""Gera os PDFs (A4) do tabuleiro de calibração e da planificação do cubo.
Imprimir em 100% / "tamanho real", sem "ajustar à página"."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon, Rectangle

import config as C


def pagina_a4():
    fig = plt.figure(figsize=(297 / 25.4, 210 / 25.4))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set(xlim=(0, 297), ylim=(0, 210))
    ax.axis('off')
    return fig, ax


def tabuleiro(arquivo):
    fig, ax = pagina_a4()
    q = C.TAM_QUADRADO * 1000
    nx, ny = C.PADRAO[0] + 1, C.PADRAO[1] + 1
    x0, y0 = (297 - nx * q) / 2, (210 - ny * q) / 2
    assert x0 > 5 and y0 > 5, 'Tabuleiro não cabe no A4'
    for i in range(nx):
        for j in range(ny):
            if (i + j) % 2 == 0:
                ax.add_patch(Rectangle((x0 + i * q, y0 + j * q), q, q, color='k', lw=0))
    ax.text(148.5, 6, f'{C.PADRAO[0]}x{C.PADRAO[1]} cantos internos | quadrado = {q:g} mm (conferir com régua)',
            ha='center', fontsize=8)
    fig.savefig(arquivo)


def cubo(arquivo):
    fig, ax = pagina_a4()
    L, t, aba = C.LADO_CUBO * 1000, C.LADO_TAG * 1000, 8
    x0, y0 = (297 - 4 * L - aba) / 2, (210 - 3 * L) / 2
    assert x0 > 4 and y0 > 4, 'Planificação não cabe no A4'
    # posição (coluna, linha) de cada face na planificação em cruz
    pos = {3: (3, 1), 2: (2, 1), 1: (1, 1), 0: (0, 1), 4: (0, 2), 5: (0, 0)}
    cinza = dict(fill=False, ec='0.6', lw=0.6)
    for i, (cx, cy) in pos.items():
        x, y = x0 + cx * L, y0 + cy * L
        ax.add_patch(Rectangle((x, y), L, L, **cinza))
        m, c = C.matriz_tag(i), t / C.CELULAS
        xt, yt = x + (L - t) / 2, y + (L + t) / 2
        ax.add_patch(Rectangle((xt, yt - t), t, t, color='k', lw=0))
        for li in range(C.CELULAS):
            for co in range(C.CELULAS):
                if m[li, co]:
                    ax.add_patch(Rectangle((xt + co * c, yt - (li + 1) * c), c, c, color='w', lw=0))
    # abas de colagem: em cima/embaixo das faces 1, 2 e 3 e na ponta da tira
    for col in (1, 2, 3):
        for y, s in ((y0 + 2 * L, 1), (y0 + L, -1)):
            x = x0 + col * L
            ax.add_patch(Polygon([(x, y), (x + 5, y + s * aba), (x + L - 5, y + s * aba), (x + L, y)], **cinza))
    x, y = x0 + 4 * L, y0 + L
    ax.add_patch(Polygon([(x, y), (x + aba, y + 5), (x + aba, y + L - 5), (x, y + L)], **cinza))
    ax.text(x0 + 1.3 * L, y0 + 0.5 * L,
            f'Cubo {L:g} mm, tag {t:g} mm (conferir com régua)\n'
            'Recortar o contorno, dobrar nas linhas e colar as abas por dentro.\n'
            'Tira: ' + ', '.join(f'{C.FACES[i][0]} (id {i})' for i in range(4)) +
            f'\nAcima: {C.FACES[4][0]} (id 4) | Abaixo: {C.FACES[5][0]} (id 5)', fontsize=8, va='center')
    fig.savefig(arquivo)


if __name__ == '__main__':
    tabuleiro('tabuleiro_calibracao.pdf')
    cubo('cubo_aruco.pdf')
    print('Gerados: tabuleiro_calibracao.pdf e cubo_aruco.pdf (imprimir em 100%)')
