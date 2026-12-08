"""Rastreio 3D do cubo em tempo real.

  python rastrear.py              câmeras reais (precisa de calibracao.npz)
  python rastrear.py --simular    cena sintética, sem câmeras
  python rastrear.py --csv traj.csv    grava a trajetória"""
import argparse
import csv
import os
import time

import cv2
import numpy as np

import config as C
from detector import RastreadorTags
from pose import EstimadorPose
from visualizacao import Painel


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--simular', action='store_true')
    ap.add_argument('--csv')
    args = ap.parse_args()

    if args.simular:
        from calibrar import calibrar
        from simulador import CamerasSimuladas, Simulador
        sim = Simulador()
        print('Calibrando as câmeras simuladas...')
        cal, cams = calibrar(sim.pares_tabuleiro()), CamerasSimuladas(sim)
    else:
        from cameras import ParEstereo
        if not os.path.exists(C.ARQ_CALIBRACAO):
            raise SystemExit('Falta calibrar: rode capturar_calibracao.py e depois calibrar.py '
                             '(ou use --simular para ver o sistema sem câmeras).')
        cal = dict(np.load(C.ARQ_CALIBRACAO))
        if tuple(cal['tam']) != C.RESOLUCAO:
            raise SystemExit(f'A calibração foi feita em {tuple(map(int, cal["tam"]))}, não em {C.RESOLUCAO}.')
        cams = ParEstereo()

    rastreadores, estimador, painel = (RastreadorTags(), RastreadorTags()), EstimadorPose(cal), Painel()
    arq = open(args.csv, 'w', newline='') if args.csv else None
    escritor = csv.writer(arq) if arq else None
    if escritor:
        escritor.writerow(['t_s', 'x_m', 'y_m', 'z_m', 'rx_graus', 'ry_graus', 'rz_graus', 'face',
                           'estereo', 'erro_reproj_px'])
    painel.abrir()
    t0, fps, ultimo = None, 0.0, time.monotonic()
    try:
        while (par := cams.ler()) is not None:
            te, ie, td, id_ = par
            t0 = te if t0 is None else t0
            tags_e = rastreadores[0].processar(ie, te)
            rastreadores[1].processar(id_, td)
            pose = estimador.estimar(tags_e, rastreadores[1].tags_no_instante(te))
            if escritor and pose:
                escritor.writerow([f'{te - t0:.4f}', *(f'{v:.5f}' for v in pose.t), *(f'{v:.2f}' for v in pose.angulos),
                                   C.FACES[pose.face][0], int(pose.estereo), f'{pose.erro:.3f}'])
            agora = time.monotonic()
            fps = 0.9 * fps + 0.1 / max(agora - ultimo, 1e-3)
            ultimo = agora
            cv2.imshow(painel.titulo, painel.montar((ie, id_), rastreadores, pose, estimador, te, fps, td - te))
            tecla = cv2.waitKey(1) & 0xFF
            if tecla == ord('c'):
                painel.historico.clear()
            elif tecla == ord('m'):
                painel.espelhar = not painel.espelhar
            elif tecla in (ord('q'), 27) or cv2.getWindowProperty(painel.titulo, cv2.WND_PROP_VISIBLE) < 1:
                break
        else:
            print('Uma das câmeras parou de enviar imagens.')
    finally:
        cams.fechar()
        if arq:
            arq.close()
        cv2.destroyAllWindows()


if __name__ == '__main__':
    main()
