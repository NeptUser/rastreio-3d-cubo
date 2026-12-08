"""Mostra todas as câmeras conectadas e grava em config.py quais são a esquerda e a direita.

As câmeras são gravadas pelo caminho em /dev/v4l/by-id (ligado à câmera física),
ou pela porta USB quando duas câmeras iguais não têm número de série.
O número /dev/videoN não serve, pois muda conforme a ordem em que se conectam."""
import glob
import os
import re

import cv2
import numpy as np

import config as C


def listar():
    """Lista [(caminho estável, /dev/videoN, nome)] só dos nós que entregam imagem."""
    cams = []
    for sys in sorted(glob.glob('/sys/class/video4linux/video*'), key=lambda s: int(s.rsplit('video', 1)[1])):
        with open(f'{sys}/index') as f:
            if f.read().strip() != '0':     # index 1 costuma ser o nó de metadados
                continue
        with open(f'{sys}/name') as f:
            nome = f.read().strip().split(': ')[0]
        dev = '/dev/' + os.path.basename(sys)
        alias = {kind: [p for p in glob.glob(f'/dev/v4l/{kind}/*') if os.path.realpath(p) == dev]
                 for kind in ('by-id', 'by-path')}
        cams.append([dev, nome, alias['by-id'], [p for p in alias['by-path'] if '-usbv2-' not in p]])
    ids = [c[2][0] for c in cams if c[2]]
    saida = []
    for dev, nome, by_id, by_path in cams:
        unico = by_id and ids.count(by_id[0]) == 1
        saida.append((by_id[0] if unico else (by_path[0] if by_path else dev), dev, nome))
    return saida


def miniatura(dev, n, nome):
    cap = cv2.VideoCapture(dev, cv2.CAP_V4L2)
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*'MJPG'))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, C.RESOLUCAO[0])
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, C.RESOLUCAO[1])
    img = None
    for _ in range(10):     # os primeiros quadros saem escuros (exposição automática)
        ok, q = cap.read()
        img = q if ok else img
    cap.release()
    if img is None:
        vis = np.zeros((240, 320, 3), np.uint8)
        res = 'sem imagem'
    else:
        res = f'{img.shape[1]}x{img.shape[0]}'
        vis = cv2.resize(img, (320, 240))
    cv2.rectangle(vis, (0, 0), (320, 50), (0, 0, 0), -1)
    cv2.putText(vis, f'[{n}] {dev}', (6, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 0), 1, cv2.LINE_AA)
    cv2.putText(vis, f'{nome[:28]} {res}', (6, 42), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
    return vis, img is not None and img.shape[1::-1] == C.RESOLUCAO


def gravar(esq, dir_):
    s = open('config.py').read()
    for var, val in (('CAM_ESQ', esq), ('CAM_DIR', dir_)):
        s, n = re.subn(rf'^{var} = .*$', f'{var} = {val!r}', s, flags=re.M)
        assert n == 1, f'{var} não encontrado em config.py'
    open('config.py', 'w').write(s)


def main():
    cams = listar()
    if len(cams) < 2:
        raise SystemExit(f'Só {len(cams)} câmera(s) encontrada(s). Conecte as duas webcams.')
    print('Abrindo as câmeras...')
    mini = [miniatura(dev, n, nome) for n, (_, dev, nome) in enumerate(cams)]
    for n, ((estavel, dev, nome), (_, ok)) in enumerate(zip(cams, mini)):
        aviso = '' if ok else f'  (NÃO entrega {C.RESOLUCAO[0]}x{C.RESOLUCAO[1]})'
        print(f'[{n}] {dev:12} {nome}{aviso}\n     {estavel}')
    linhas = [np.hstack([m for m, _ in mini[i:i + 3]] + [np.zeros_like(mini[0][0])] * (-len(mini[i:i + 3]) % 3))
              for i in range(0, len(mini), 3)]
    cv2.imshow('Cameras conectadas', np.vstack(linhas) if len(linhas) > 1 else linhas[0][:, :320 * len(mini)])
    cv2.waitKey(500)
    print('\n"Esquerda" e "direita" são do ponto de vista das câmeras, olhando para a cena.')

    def perguntar(lado, excluir=None):
        while True:
            r = input(f'Número da câmera {lado}: ').strip()
            if r.isdigit() and int(r) < len(cams) and int(r) != excluir:
                return int(r)
            print('Número inválido.')

    e = perguntar('ESQUERDA')
    d = perguntar('DIREITA', excluir=e)
    cv2.destroyAllWindows()
    gravar(cams[e][0], cams[d][0])
    print(f'Gravado em config.py:\n  CAM_ESQ = {cams[e][0]!r}\n  CAM_DIR = {cams[d][0]!r}')
    if os.path.exists(C.ARQ_CALIBRACAO):
        print(f'Se a montagem mudou, a calibração em {C.ARQ_CALIBRACAO} não vale mais: calibre de novo.')
    print('Se as câmeras ficarem trocadas, o calibrar.py avisa.')


if __name__ == '__main__':
    main()
