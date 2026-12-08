"""Captura pares do tabuleiro para a calibração estéreo.

O par é salvo sozinho quando o tabuleiro aparece nas duas câmeras, está parado
(as câmeras não são sincronizadas) e numa pose diferente das já salvas.  q = sair"""
import glob
import os

import cv2
import numpy as np

import config as C
from calibrar import achar_cantos
from cameras import ParEstereo

PARADO = 1.0        # px: deslocamento médio máximo entre quadros
QUADROS_PARADO = 8
POSE_NOVA = 25.0    # px: distância média mínima até as poses já salvas


def main():
    os.makedirs(C.PASTA_PARES, exist_ok=True)
    n = len(glob.glob(f'{C.PASTA_PARES}/esq_*.png'))
    if n:
        raise SystemExit(f'{C.PASTA_PARES}/ já tem {n} pares. Se a montagem das câmeras mudou, '
                         'mova ou apague a pasta antes de capturar de novo.')
    cams = ParEstereo()
    salvos, anterior, parado = [], None, 0
    try:
        while (par := cams.ler()) is not None:
            _, ie, _, id_ = par
            ce = achar_cantos(cv2.cvtColor(ie, cv2.COLOR_BGR2GRAY), rapido=True)
            cd = achar_cantos(cv2.cvtColor(id_, cv2.COLOR_BGR2GRAY), rapido=True)
            ve, vd = ie.copy(), id_.copy()
            msg = 'mostre o tabuleiro inteiro nas duas cameras'
            if ce is not None and cd is not None:
                atual = np.vstack([ce, cd]).reshape(-1, 2)
                movimento = np.inf if anterior is None else np.linalg.norm(atual - anterior, axis=1).mean()
                parado = parado + 1 if movimento < PARADO else 0
                anterior = atual
                nova = all(np.linalg.norm(atual - s, axis=1).mean() > POSE_NOVA for s in salvos)
                msg = 'segure parado...' if nova else 'mude a posicao / inclinacao'
                if nova and parado >= QUADROS_PARADO:
                    k = len(salvos)
                    cv2.imwrite(f'{C.PASTA_PARES}/esq_{k:03d}.png', ie)
                    cv2.imwrite(f'{C.PASTA_PARES}/dir_{k:03d}.png', id_)
                    salvos.append(atual)
                    parado = 0
                    ve[:], vd[:] = 255, 255      # "flash"
                cv2.drawChessboardCorners(ve, C.PADRAO, ce, True)
                cv2.drawChessboardCorners(vd, C.PADRAO, cd, True)
            else:
                anterior, parado = None, 0
            # regiões já cobertas: faltando pontos nos cantos da imagem, leve o tabuleiro até lá
            m = C.PADRAO[0] * C.PADRAO[1]
            for s in salvos:
                for img, pts in ((ve, s[:m]), (vd, s[m:])):
                    for x, y in pts.astype(int):
                        cv2.circle(img, (int(x), int(y)), 1, (0, 200, 255), -1)
            vis = np.hstack([cv2.flip(vd, 1), cv2.flip(ve, 1)]) if C.ESPELHAR else np.hstack([ve, vd])
            cv2.putText(vis, f'{len(salvos)} pares (meta: 25+) | {msg} | q = sair', (10, 25),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
            cv2.imshow('Captura', vis)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
        else:
            print('Uma das câmeras parou de enviar imagens.')
    finally:
        cams.fechar()
        cv2.destroyAllWindows()
    print(f'{len(salvos)} pares salvos em {C.PASTA_PARES}/. Agora rode: python calibrar.py')


if __name__ == '__main__':
    main()
