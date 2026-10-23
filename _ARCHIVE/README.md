# `_ARCHIVE/` — material fora do controle de versão

Este diretório guarda material **preservado em disco mas deliberadamente fora do
git** (ver a regra em `.gitignore`). O objetivo é manter o repositório pequeno o
bastante para o GitHub sem descartar dados ou rascunhos.

Nada aqui é importável nem executado pelos testes, pelo `Makefile` ou pelo build
do MyST. Só este manifesto está versionado.

## `notebooks/`

| Arquivo | O que é | Por que saiu do repo |
|---|---|---|
| `galactic_hi_uirapuru.full-outputs.ipynb` (70 MB) | Cópia integral do `notebooks/galactic_hi_uirapuru.ipynb` **com as saídas originais**, incluindo a figura `text/html` de 68,7 MB do Bokeh na célula 11 | A saída de uma única célula respondia por 98 % do tamanho do notebook |
| `galactic_hi_uirapuru copy.ipynb` (68 MB) | Duplicata do anterior | Duplicata |
| `Untitled-2.ipynb`, `Untitled-3.ipynb` (74 kB cada) | Rascunhos idênticos do `notebooks/baseline_stability.ipynb` | Rascunho |
| `.outputs_backup/` (47 MB) | Backups de saídas de `baseline_stability`, `galactic_hi` e `galactic_hi_uirapuru` | Backup local |
| `.galactic_hi.real-outputs.bak.ipynb.bak` (956 kB) | Backup de saídas reais do `galactic_hi.ipynb` | Backup local |

O notebook que **permanece** em `notebooks/galactic_hi_uirapuru.ipynb` é o mesmo
documento, com todo o código, o markdown e as demais figuras (1,5 MB); só a
waterfall de 68,7 MB foi removida — ela é regenerada rodando a célula.

## `portfolio/`

`index.md` + `01_radioskysimsuite.md` … `06_radiohorn.md`: as páginas do
**portfólio de softwares da equipe BINGO-PB** (um site MyST separado). Elas não
estavam no `toc` do `myst.yml` deste projeto, cujo site é o de `docs/`. Ficam
aqui caso o portfólio seja retomado em um repositório próprio.

## Regras

1. Não mover nada daqui de volta para o repositório sem reduzir as saídas
   primeiro (um notebook acima de ~1 MB já atrapalha o fluxo de edição).
2. Dados de aquisição (`observations/`) **não** moram aqui: eles são ignorados
   pelo git no próprio diretório, porque notebooks e `examples/` os referenciam
   por caminho.
