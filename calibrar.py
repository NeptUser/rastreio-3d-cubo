"""Calibração intrínseca de cada câmera e calibração/retificação estéreo."""
import glob

import cv2
import numpy as np

import config as C


def achar_cantos(cinza, rapido=False):
    flags = cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_NORMALIZE_IMAGE
    if rapido:
        flags |= cv2.CALIB_CB_FAST_CHECK
    ok, c = cv2.findChessboardCorners(cinza, C.PADRAO, flags=flags)
    if not ok:
        return None
    # janela menor que meio quadrado, para não incluir cantos vizinhos
    p = c.reshape(C.PADRAO[1], C.PADRAO[0], 2)
    passo = min(np.linalg.norm(np.diff(p, axis=0), axis=2).min(),
                np.linalg.norm(np.diff(p, axis=1), axis=2).min())
    j = int(np.clip(passo * 0.4, 2, 11))
    crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 1e-3)
    return cv2.cornerSubPix(cinza, c, (j, j), (-1, -1), crit)


def calibrar(pares):
    """pares: lista de (cinza_esq, cinza_dir). Devolve o dicionário salvo em calibracao.npz."""
    objp = np.zeros((C.PADRAO[0] * C.PADRAO[1], 3), np.float32)
    objp[:, :2] = np.mgrid[0:C.PADRAO[0], 0:C.PADRAO[1]].T.reshape(-1, 2) * C.TAM_QUADRADO

    pts_e, pts_d = [], []
    for ie, id_ in pares:
        ce, cd = achar_cantos(ie), achar_cantos(id_)
        if ce is None or cd is None:
            continue
        # a numeração pode começar em extremos opostos do tabuleiro em cada imagem
        if np.dot((ce[-1] - ce[0]).ravel(), (cd[-1] - cd[0]).ravel()) < 0:
            cd = cd[::-1].copy()
        pts_e.append(ce)
        pts_d.append(cd)
    print(f'Tabuleiro encontrado em {len(pts_e)} de {len(pares)} pares')
    if len(pts_e) < 10:
        raise SystemExit('São necessários ao menos 10 pares válidos (ideal: 25 ou mais).')
    tam = pares[0][0].shape[::-1]

    def individual(pts):
        # k3 fixo em 0: com poucas imagens ele se ajusta ao ruído nas bordas
        r = cv2.calibrateCameraExtended([objp] * len(pts), pts, tam, None, None, flags=cv2.CALIB_FIX_K3)
        return r[0], r[1], r[2], r[-1].ravel()

    # calibra, descarta pares ruins (borrados/mal detectados) e recalibra
    _, _, _, err_e = individual(pts_e)
    _, _, _, err_d = individual(pts_d)
    erro = np.maximum(err_e, err_d)
    bons = np.flatnonzero(erro <= max(0.5, 2.5 * np.median(erro)))
    print(f'Pares descartados por erro alto: {len(pts_e) - len(bons)}')
    pts_e, pts_d = [pts_e[i] for i in bons], [pts_d[i] for i in bons]
    rms_e, Ke, De, _ = individual(pts_e)
    rms_d, Kd, Dd, _ = individual(pts_d)

    # Os intrínsecos individuais servem só de ponto de partida e são refinados junto
    # com R e T: fixá-los deixava erros de até 5 px na restrição epipolar com webcams reais.
    rms, Ke, De, Kd, Dd, R, T, E, F = cv2.stereoCalibrate(
        [objp] * len(pts_e), pts_e, pts_d, Ke, De, Kd, Dd, tam,
        criteria=(cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 200, 1e-7),
        flags=cv2.CALIB_USE_INTRINSIC_GUESS | cv2.CALIB_FIX_K3)
    T = T.ravel()
    if T[0] > 0:
        raise SystemExit('As câmeras estão trocadas: inverta CAM_ESQ e CAM_DIR em config.py (ou rode escolher_cameras.py), apague a pasta de pares e capture de novo.')
    if abs(T[0]) < 2 * abs(T[1]):
        raise SystemExit('As câmeras devem ficar lado a lado na horizontal.')
    R1, R2, P1, P2, Q, _, _ = cv2.stereoRectify(Ke, De, Kd, Dd, tam, R, T.reshape(3, 1),
                                                flags=cv2.CALIB_ZERO_DISPARITY, alpha=0)

    # verificação: após a retificação, correspondentes têm de estar na mesma linha
    ve = cv2.undistortPoints(np.vstack(pts_e), Ke, De, R=R1, P=P1).reshape(-1, 2)[:, 1]
    vd = cv2.undistortPoints(np.vstack(pts_d), Kd, Dd, R=R2, P=P2).reshape(-1, 2)[:, 1]
    epi = np.abs(ve - vd).mean()

    print(f'RMS esquerda {rms_e:.3f} px | direita {rms_d:.3f} px | estéreo {rms:.3f} px')
    print(f'Baseline {np.linalg.norm(T) * 100:.2f} cm (confira com régua)')
    print(f'Erro epipolar médio |v_esq - v_dir|: {epi:.3f} px')
    if rms > 1 or epi > 0.5:
        print('ATENÇÃO: erro alto. Refaça a captura com o tabuleiro plano, parado e bem iluminado.')
    return dict(Ke=Ke, De=De, Kd=Kd, Dd=Dd, R=R, T=T, E=E, F=F, R1=R1, R2=R2, P1=P1, P2=P2, Q=Q,
                tam=np.array(tam), rms=rms, erro_epipolar=epi)


if __name__ == '__main__':
    arq = sorted(glob.glob(f'{C.PASTA_PARES}/esq_*.png'))
    if not arq:
        raise SystemExit(f'Nenhum par em {C.PASTA_PARES}/. Rode antes: python capturar_calibracao.py')
    cal = calibrar([(cv2.imread(a, 0), cv2.imread(a.replace('esq_', 'dir_'), 0)) for a in arq])
    np.savez(C.ARQ_CALIBRACAO, **cal)
    print(f'Salvo em {C.ARQ_CALIBRACAO}')
