# 論文の LaTeX ソース

[`../Arpeggio_JA.pdf`](../Arpeggio_JA.pdf) のソースです。NeurIPS 2026 の公式スタイル(`neurips_2026.sty`、変更なし)を使います。

`latexmk main.tex` で組めます(upLaTeX、upBibTeX、dvipdfmx。設定は `latexmkrc`)。Overleaf では、コンパイラに LaTeX を選びます。

`main.tex` の `\def\withname{}` の行を消すと、投稿用(匿名、行番号つき)になります。

| ファイル | 内容 |
|---|---|
| `main.tex`, `preamble.tex` | 題名、概要、パッケージとマクロ |
| `sec1.tex` – `sec7.tex` | 本文。`sec7.tex` は7節と8節 |
| `appendix.tex`, `app1.tex` – `app4.tex`, `code.tex` | 付録と、その中の計算の全体 |
| `checklist.tex` | NeurIPS のチェックリスト |
| `tab_*.tex` | 表の中身。もとの数値は [`../../code/results`](../../code/results) にあります |
| `figs/*.tex`, `figs/pdf/*.pdf` | 図の TikZ ソースと、組版済みの図。`figs/pdf` がなければ、ソースから組みます |
| `refs.bib` | 参考文献 |
