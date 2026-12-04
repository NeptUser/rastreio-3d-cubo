"""Avalia o sistema completo contra o gabarito do simulador:
calibração -> detecção -> pose, com câmeras sincronizadas e com atraso entre elas."""
import time

import cv2
import numpy as np

from calibrar import calibrar
from detector import RastreadorTags
from pose import EstimadorPose
from simulador import Simulador
from visualizacao import Painel


def avaliar(cal, atraso, compensar=True, n=600, imagem=None):
    sim = Simulador(semente=1, atraso=atraso)
    rast, est, painel = (RastreadorTags(), RastreadorTags()), EstimadorPose(cal), Painel()
    ep, er, face, est_ok, tempo = [], [], [], 0, []
    for k in range(n):
        t = k / 30
        e, d = sim.quadro_cubo(t)
        ini = time.perf_counter()
        te = rast[0].processar(e, t)
        td = rast[1].processar(d, t + atraso)
        pose = est.estimar(te, rast[1].tags_no_instante(t) if compensar else td)
        tempo.append(time.perf_counter() - ini)
        if imagem:
            vis = painel.montar([cv2.cvtColor(i, cv2.COLOR_GRAY2BGR) for i in (e, d)], rast, pose, est, t, 30, atraso)
            if k == n // 2:
                cv2.imwrite(imagem, vis)
        if pose is None:
            continue
        R, p = sim.pose_cubo(t)
        ep.append(np.linalg.norm(pose.t - p) * 1000)
        er.append(np.degrees(np.arccos(np.clip((np.trace(pose.R.T @ R) - 1) / 2, -1, 1))))
        est_ok += pose.estereo
    ep, er = np.array(ep), np.array(er)
    print(f'atraso {atraso * 1000:3.0f} ms, compensação {"sim" if compensar else "não"}: '
          f'pose em {len(ep) / n:6.1%} (estéreo {est_ok / n:6.1%}) | '
          f'posição: mediana {np.median(ep):5.2f}, p95 {np.percentile(ep, 95):5.2f}, máx {ep.max():6.2f} mm | '
          f'rotação: mediana {np.median(er):4.2f}, p95 {np.percentile(er, 95):5.2f}, máx {er.max():6.2f}° | '
          f'{np.mean(tempo) * 1000:.1f} ms/par')
    return len(ep) / n, np.median(ep), np.percentile(ep, 95), np.median(er)


if __name__ == '__main__':
    sim = Simulador()
    cal = calibrar(sim.pares_tabuleiro())
    print(f'Baseline real: {np.linalg.norm(sim.T) * 100:.2f} cm | fx esq. estimado {cal["Ke"][0, 0]:.1f} '
          f'(real {sim.K[0][0, 0]:.1f})\n')
    taxa, med, p95, rot = avaliar(cal, 0.0, imagem='painel_simulado.png')
    avaliar(cal, 0.015, compensar=False)
    avaliar(cal, 0.015)
    assert taxa > 0.95 and med < 5 and p95 < 15 and rot < 2, 'Desempenho abaixo do esperado'
    print('\nOK')
