# Projeto Final - Visão Robótica [READMENÃO REVISADO]

Discente: Pedro Felipe Costa de Albuquerque

---
## Introdução
O objetivo do projeto é a partir da imagem de duas câmeras calibradas (visão estereo) conseguir rastrear um objeto num espaço 3D, sendo possível vizualizar em um gráfico a posição do objeto em tempo real.

O objeto a ser utilizado no rastreio constitui-se de um cubo com faces cobetas por ArUco tags, isto permite também ao código saber a orientação e qual face está apontada para a câmera.

## Metodologia

### Visão geral

Nenhuma etapa usa aprendizado de máquina. O módulo `cv2.aruco` serve só como tabela com o desenho das tags; a detecção foi implementada no projeto com técnicas clássicas.

| Etapa | Técnica | Arquivo |
|---|---|---|
| Calibração | Tabuleiro de xadrez, calibração intrínseca e estéreo, retificação | `capturar_calibracao.py`, `calibrar.py` |
| Detecção das tags | Limiarização adaptativa, contornos, quadriláteros, homografia | `detector.py` |
| Identificação da face | Template matching (correlação normalizada) | `detector.py` |
| Cantos subpixel | Gradiente ao longo da normal das bordas e ajuste de retas | `detector.py` |
| Falhas de detecção | Fluxo óptico de Lucas-Kanade | `detector.py` |
| Posição e orientação | Triangulação estéreo e minimização do erro de reprojeção | `pose.py` |
| Gráfico em tempo real | Projeção perspectiva de uma câmera virtual | `visualizacao.py` |

### 1. Calibração

São capturados pares de imagens do tabuleiro (9×6 cantos internos). Primeiro estimam-se $K$ e a distorção de cada câmera. Depois, a calibração estéreo estima $R$ e $T$ entre as câmeras refinando também os intrínsecos: com eles fixos, o erro epipolar nas webcams reais foi de 2,07 px; refinando, caiu para 0,24 px. A retificação deixa as linhas epipolares horizontais. A qualidade é verificada pelo RMS de reprojeção e pela diferença $|v_{esq} - v_{dir}|$ após a retificação.

### 2. Detecção e identificação das faces

1. A imagem é suavizada e binarizada com limiar adaptativo em duas escalas.
2. Os contornos são aproximados por polígonos, mantendo apenas quadriláteros convexos.
3. Uma homografia leva cada candidato a uma vista frontal, dividida em 6×6 células.
4. As médias das células são correlacionadas com os templates das 6 tags em 4 rotações. O melhor template define a face e a ordem dos cantos.
5. Em cada lado, a transição preto→branco é localizada ao longo da normal. Ajusta-se uma reta por lado, e os cantos são as interseções das retas.

### 3. Fluxo óptico

Se uma tag vista no quadro anterior não é detectada, seus cantos são levados ao quadro atual por Lucas-Kanade piramidal. O resultado só é aceito se passar no teste de ida e volta e ainda se parecer com a tag (correlação). O limite é de 10 quadros seguidos sem nova detecção.

### 4. Pose 3D

Para cada canto visto nas duas câmeras, com disparidade $d = u_{esq} - u_{dir}$ nas coordenadas retificadas:

$$Z = \frac{fB}{d}, \quad X = \frac{(u - c_x)Z}{f}, \quad Y = \frac{(v - c_y)Z}{f}$$

O alinhamento (SVD) entre os pontos triangulados e o modelo do cubo dá uma pose inicial. Ela é refinada minimizando o erro de reprojeção de todos os cantos visíveis nas duas câmeras:

$$\min_{R,t} \sum_{c \in \{esq, dir\}} \sum_i \rho\left( \lVert x_i^c - \pi_c(R X_i + t) \rVert \right)$$

em que $\rho$ é a perda de Huber. Se nenhuma tag é vista pelas duas câmeras ao mesmo tempo, a pose inicial vem da geometria monocular (homografia de um plano conhecido) e a tela indica o modo "monocular".

A face voltada para a câmera é aquela cuja normal mais aponta para a câmera esquerda. As coordenadas são dadas no referencial da câmera esquerda: $x$ à direita, $y$ para baixo e $z$ para a frente.

### 5. Sincronismo

Webcams comuns não disparam juntas, e com o cubo em movimento a defasagem vira erro de disparidade. O sistema pareia os quadros de instantes mais próximos e usa a velocidade de cada canto na imagem para levar os cantos da câmera direita ao instante da esquerda.

## Como usar

Requer Python 3 com `opencv-python`, `numpy` e `matplotlib`.

1. `python gerar_impressos.py` gera `tabuleiro_calibracao.pdf` e `cubo_aruco.pdf`. Imprimir em A4, em 100%, sem "ajustar à página". Colar o tabuleiro em uma superfície rígida e plana.
2. Medir o que foi impresso e corrigir `TAM_QUADRADO`, `LADO_CUBO` e `LADO_TAG` em `config.py`.
3. Fixar as câmeras lado a lado, quase paralelas, a cerca de 10 cm uma da outra, e rodar `python escolher_cameras.py`. Ele mostra todas as câmeras conectadas e grava em `config.py` qual é a esquerda e qual é a direita. Elas são gravadas pelo número de série, então trocar a porta USB não as inverte.
4. `python capturar_calibracao.py`: mostrar o tabuleiro em 25 ou mais poses, variando distância, inclinação e região da imagem. O par é salvo sozinho quando o tabuleiro está parado.
5. `python calibrar.py`: conferir se o baseline bate com a régua e se o RMS fica abaixo de 1 px (idealmente 0,5 px).
6. `python rastrear.py`, ou `python rastrear.py --csv trajetoria.csv` para gravar a trajetória.

Depois de calibrar, as câmeras não podem se mover uma em relação à outra, nem mudar de foco ou de resolução.

Sem câmeras, `python rastrear.py --simular` mostra o sistema em uma cena sintética.

## Resultados em simulação

`python teste_simulado.py` executa calibração, detecção e pose em imagens sintéticas com gabarito (640×480, baseline de 12 cm, cubo de 6 cm entre 0,42 e 0,82 m, 600 pares por caso):

| Cenário | Erro de posição (mediana / p95) | Erro de rotação (mediana / p95) |
|---|---|---|
| Câmeras sincronizadas | 0,23 / 0,76 mm | 0,12° / 0,61° |
| Defasagem de 15 ms, sem compensação | 4,73 / 9,04 mm | 0,51° / 2,24° |
| Defasagem de 15 ms, com compensação | 0,23 / 0,77 mm | 0,12° / 0,67° |

O processamento leva de 18 a 25 ms por par, sem contar o desenho da tela. A simulação inclui distorção de lente e ruído, mas não borrão de movimento, oclusão por mãos nem erros de impressão e montagem. Com câmeras reais, espera-se erro maior.
