"""A14 — Exclusão das classes lateralizadas e correlação área--IoU.

Produz os dois números que a dissertação reporta na Tab. 22 (mIoU sob exclusão
progressiva das classes laterais afetadas) e na Tab. 25 (correlação entre área
da classe e IoU, por censo de área).

Motivação. Dois problemas independentes atingem as MESMAS quatro classes
lateralizadas — as duas sobrancelhas e os dois olhos:

* **UB-27** — o esquema de marcos era escolhido pelo cabeçalho do arquivo, e
  não por imagem, de modo que toda vista de perfil recebia o mapeamento de 73
  pontos: o olho esquerdo ganha um polígono ~14x maior que o normal e o
  direito fica reduzido a um vestígio.
* **UB-30** — o espelhamento horizontal não permutava os rótulos do par
  lateral, de modo que, nessas quatro classes, o rótulo deixou de ser função
  da imagem durante o treinamento.

A Tab. 22 original excluía apenas DUAS das quatro (sobrancelha e olho
direitos), porque foi escrita antes de UB-30 ser descoberto. Este script
refaz a agregação com as quatro fora, e o resultado é material: a diferença
U-Net menos Swin-UNet++ cai de +0,0447 para +0,0004.

O mesmo raciocínio se aplica à correlação área--IoU de QP2. A contagem de
pixels da Fig. 8 é sobre o corpus como processado, isto é, INCLUI as 4038
máscaras de perfil cujas áreas UB-27 corrompeu. Como o defeito produz tanto
as áreas extremas quanto os IoU extremos, a correlação sobre o corpus é
parcialmente autorrealizável; sobre o censo frontal (não corrompido) ela cai
de rho=0,90 para rho=0,63 e deixa de ser significativa a 5%.

Entradas: valores das Tabs. 18 e 20 da dissertação, transcritos abaixo, mais
os artefatos ``outputs/pixels_per_class.csv`` e
``outputs/mask_defect_census.csv`` quando presentes — usados apenas para
CONFERIR a transcrição, nunca para substituí-la em silêncio.

Uso::

    cd /home/doga/Documents/UBench/data/scripts
    ../../.venv/bin/python a14_classes_afetadas.py
"""

from __future__ import annotations

import csv
from decimal import Decimal, ROUND_HALF_UP

from scipy.stats import spearmanr

from _common import OUT_DIR

# --- Tab. 18: IoU por classe, agregado sobre as cinco partições -------------
# Ordem das classes idêntica à da tabela (índice 0 = fundo).
CLASSES = [
    "Fundo", "Contorno inferior do rosto", "Sobrancelha esquerda",
    "Sobrancelha direita", "Nariz", "Olho esquerdo", "Olho direito",
    "Boca", "Lábios", "Testa",
]
IOU = {
    "U-Net":       [.8826, .7162, .4176, .3012, .3771, .4958, .4190, .2891, .2666, .4891],
    "TransUNet":   [.8976, .7623, .4285, .3213, .4150, .5194, .4314, .3225, .3104, .5133],
    "Swin-UNet++": [.8884, .7342, .3288, .1931, .3359, .4788, .2325, .2983, .2800, .4875],
}

FUNDO = 0
# As quatro classes que UB-27 e UB-30 atingem: sobrancelhas e olhos.
LATERAIS = [2, 3, 5, 6]
# O recorte da versão anterior da Tab. 22: apenas o par lateral DIREITO.
LATERAIS_DIREITAS = [3, 6]

# --- Tab. 20: área média por imagem, coluna FRONTAL (px/imagem) -------------
# Censo não corrompido: as vistas frontais recebem o mapeamento correto.
AREA_FRONTAL = [12173, 243, 233, 877, 429, 414, 967, 356, 3313]
# --- Fig. 8: contagem total de pixels no corpus como processado ------------
# Inclui as 4038 máscaras de perfil, cujas áreas UB-27 corrompeu.
AREA_CORPUS = [96573436, 2736382, 1610266, 5773719, 26488675, 1747184,
               3940234, 1435101, 13371323]

NOVE = [i for i in range(len(CLASSES)) if i != FUNDO]


def media(valores: list[float], indices: list[int]) -> Decimal:
    """Média macro entre classes, na convenção da §4.7.1 (fundo sempre fora).

    Em ``Decimal``, e não em ponto flutuante binário, por uma razão concreta:
    a média das quatro classes laterais da TransUNet vale exatamente 0,42515,
    um empate de arredondamento na 4a casa. Em ``float`` o valor armazenado
    cai arbitrariamente de um dos lados do empate, e a célula publicada
    passaria a depender da plataforma. Com ``Decimal`` e ROUND_HALF_UP ela é
    determinística: 0,4252.

    As diferenças entre arquiteturas são calculadas sobre os valores BRUTOS e
    só então arredondadas — é a diferença das grandezas, não a diferença dos
    arredondamentos —, de modo que uma célula de diferença pode divergir em
    uma unidade da 4a casa da subtração das duas células exibidas.
    """
    return sum(Decimal(str(valores[i])) for i in indices) / len(indices)


def q4(x: Decimal) -> Decimal:
    """Arredonda a 4 casas, meio para cima, sem depender de binário."""
    return x.quantize(Decimal("0.0001"), rounding=ROUND_HALF_UP)


def confere_areas() -> None:
    """Confere AREA_CORPUS contra o artefato do pipeline, se ele existir.

    Transcrever números de uma tabela para um script é exatamente a classe de
    problema UB-02 (o mesmo contrato codificado em dois lugares que divergem).
    Aqui a transcrição é inevitável — a Tab. 18 não tem artefato bruto
    correspondente —, então ao menos o que TEM artefato é conferido.
    """
    p = OUT_DIR / "pixels_per_class.csv"
    if not p.exists():
        print(f"[aviso] {p.name} ausente; transcrição de área não conferida.\n")
        return
    with open(p, encoding="utf-8") as fh:
        linhas = [l for l in csv.DictReader(fh) if l["classe"] != "background"]
    do_artefato = [int(l["pixel_count"]) for l in linhas]
    if do_artefato != AREA_CORPUS:
        raise SystemExit(
            f"[ERRO] AREA_CORPUS diverge de {p.name}:\n"
            f"  script:   {AREA_CORPUS}\n  artefato: {do_artefato}"
        )
    print(f"[ok] AREA_CORPUS confere com {p.name} ({len(do_artefato)} classes).\n")


def tabela_exclusao() -> None:
    agregacoes = [
        ("9 classes (todas, excl. fundo)", NOVE),
        ("7 classes (excl. laterais dir.)", [i for i in NOVE if i not in LATERAIS_DIREITAS]),
        ("5 classes (excl. as 4 laterais)", [i for i in NOVE if i not in LATERAIS]),
        ("apenas as 4 laterais", LATERAIS),
    ]
    cab = f"{'Agregação':34s}" + "".join(f"{a:>13s}" for a in IOU)
    print(cab + f"{'TU-UN':>10s}{'UN-SW':>10s}{'TU-SW':>10s}")
    print("-" * len(cab + " " * 30))
    for nome, idx in agregacoes:
        u, t, s = (media(IOU[k], idx) for k in ("U-Net", "TransUNet", "Swin-UNet++"))
        print(f"{nome:34s}{q4(u):>13}{q4(t):>13}{q4(s):>13}"
              f"{q4(t - u):>+10}{q4(u - s):>+10}{q4(t - s):>+10}")
    print()


def tabela_correlacao() -> None:
    iou_medio = [sum(IOU[k][i] for k in IOU) / len(IOU) for i in NOVE]
    print(f"{'Fonte da área':34s}{'rho':>10s}{'p':>10s}")
    print("-" * 54)
    for rotulo, area in [("Fig. 8 (corpus como processado)", AREA_CORPUS),
                         ("Tab. 20 (apenas frontais)", AREA_FRONTAL)]:
        r, p = spearmanr(iou_medio, area)
        print(f"{rotulo:34s}{r:+10.3f}{p:10.4f}")
    print("\nPor arquitetura, sobre as áreas frontais:")
    for k in IOU:
        r, p = spearmanr([IOU[k][i] for i in NOVE], AREA_FRONTAL)
        print(f"  {k:14s}rho={r:+.3f}  p={p:.4f}")
    print()


def main() -> None:
    confere_areas()
    print("== Tab. 22 — mIoU sob exclusão progressiva das classes laterais ==\n")
    tabela_exclusao()
    print("== Tab. 25 — correlação área x IoU, por censo de área ==\n")
    tabela_correlacao()
    print("Esperado: 9 classes -> 0,4191 / 0,4471 / 0,3743; "
          "5 classes -> 0,4276 / 0,4647 / 0,4272;")
    print("UN-SW cai de +0,0447 para +0,0004; "
          "rho cai de +0,900 (p=0,0009) para +0,633 (p=0,0671).")


if __name__ == "__main__":
    main()
