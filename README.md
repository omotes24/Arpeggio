<p align="center">
  <picture>
    <source media="(max-width: 500px) and (prefers-color-scheme: dark)" srcset="assets/score-phone-dark.svg">
    <source media="(max-width: 500px)" srcset="assets/score-phone-light.svg">
    <source media="(prefers-color-scheme: dark)" srcset="assets/score-dark.svg">
    <img src="assets/score-light.svg" width="100%" alt="Arpeggio。どの部分も見慣れている。見慣れないのは、その組み合わさり方。2段の譜面で、音符の頭が写真になっている。上の段は、馬の写真の小片が船の写真に替わっていき、音は半分のところまで上がって、元の高さに戻る。下の段は、数字の写真に替わっていき、音は上がったまま、最後に少し下がる。">
  </picture>
</p>

<h3 align="center">Unfamiliarity Is the Fraction of Lost Relations</h3>

<p align="center">
  <a href="paper/Arpeggio_JA.pdf"><b>論文（PDF）</b></a>&emsp;&ensp;<a href="paper/ja"><b>LaTeX</b></a>&emsp;&ensp;<a href="poster/Arpeggio_poster_A1.pdf"><b>ポスター</b></a>&emsp;&ensp;<a href="code"><b>コード</b></a>&emsp;&ensp;<a href="code/results"><b>結果の数値</b></a>
</p>

上の譜面は、実際に測った値です。馬の写真を64個の小片に分け、1音ごとに8個ずつ、もう1枚の写真の、同じ場所の小片に替えています。音の高さは、CIFAR-10で学習した生成モデルにとっての**見慣れなさ**$`p`$です。五線は下から0、0.25、0.5、0.75、1で、0は学習画像、1は並びを壊した学習画像にあたります。

- **上の段**：もう1枚も、見慣れた写真（船）です。どの小片も見慣れていて、正しい場所にあります。それでも、半分ずつ混ぜたときに、最も見慣れなく見えます。
- **下の段**：もう1枚は、見慣れない写真（数字）です。小片の半分だけが見慣れない画像のほうが、全体が見慣れない画像よりも、見慣れなく見えます。分布外の38組のうち31組で、そうなりました。

生成モデルにとって見慣れないのは、部分ではなく、**部分どうしの関係**です。見慣れなさは、失われた関係の割合です。Arpeggioは、この割合を使って、分布外の画像を見分けます。5つの拡散モデルでの平均AUROCは97.3%（先行研究の最良は87.7%）で、判定は1枚0.078ミリ秒で終わります。

名前のArpeggio（アルペジオ）は、音楽で、くずした和音（broken chord）のことです。1つ1つの音は正しいのに、そろって鳴りません。

## 失われた関係を数える

2枚の写真を小片ごとに混ぜると、部分どうしの関係は、3通りに分かれます。

<p align="center">
  <picture>
    <source media="(max-width: 500px)" srcset="assets/relation-phone.svg">
    <source media="(prefers-color-scheme: dark)" srcset="assets/relation-dark.svg">
    <img src="assets/relation-light.svg" width="100%" alt="6×6の小片が2色に塗り分けられ、3つの小片を結ぶ三角形が3つある。1枚めの小片だけでできた組は、そのまま残る。2枚めの小片だけでできた組は、割合sだけ残る。2枚が混ざった組は、失われる。">
  </picture>
</p>

1つの関係が$`r`$個の部分からなるなら、小片の割合$`q`$を替えたときに残る関係は、上の2つの和です。見慣れなさは、残りの、失われたほうの割合になります。

```math
\frac{p}{p_1}=1-(1-q)^{r}-s\,q^{r}
```

$`p_1`$は、すべての小片を別の場所に動かしたときの見慣れなさです。$`s`$は、2枚めに初めから残っている関係の割合で、見慣れた写真なら1です。$`r`$は、小片を動かす別の実験から決まり、5つの拡散モデルのどれでも、およそ3でした。

この式は、混ぜた画像の見慣れなさを、混ぜる前に言い当てます（下の左、誤差0.07）。さらに、見慣れなさという1つの数だけから、分布外の画像をどれだけ見分けられるかも求まります（下の右、119組で誤差2.4ポイント）。

<p align="center">
  <picture>
    <source media="(max-width: 500px)" srcset="assets/told-phone.svg">
    <source media="(prefers-color-scheme: dark)" srcset="assets/told-dark.svg">
    <img src="assets/told-light.svg" width="100%" alt="左は、分布外の画像を混ぜたときの見慣れなさの散布図で、式から求めた値と測った値が、対角線の近くに並ぶ。右は、集合の見慣れなさだけから求めたAUROCと、測ったAUROCの散布図で、どの生成モデルの点も対角線の近くに並ぶ。">
  </picture>
</p>

## 物差しは、学習画像だけで作る

学習画像の並びを壊す（縦と横を入れ替える、場所を並べ替えるなど）と、部分はそのままで、部分どうしの関係だけが失われます。このとき、生成モデルの反応の広がりは、方向$`k`$ごとに$`\lambda_k`$倍になります。見慣れない画像を**そのまま**入れると、反応は同じ方向に、ほぼ$`\lambda_k^{\,p}`$倍だけ広がっていました。この$`p`$が、見慣れなさです。

<p align="center">
  <picture>
    <source media="(max-width: 500px)" srcset="assets/ruler-phone.svg">
    <source media="(prefers-color-scheme: dark)" srcset="assets/ruler-dark.svg">
    <img src="assets/ruler-light.svg" width="100%" alt="左は、両対数のグラフ。分布外の集合の広がりは、学習画像の水平な線と、並びを壊した学習画像の傾き1の線の間で、ほぼ直線になる。右は、5つのモデルの物差し。分布外の38組は、すべて0の学習画像と、1の並びを壊した学習画像の間にある。">
  </picture>
</p>

画像1枚の見慣れなさ$`p(x)`$も、モデルを1回通したときの反応$`x`$から、閉じた式で求まります。学習画像の共分散を$`\mathbf{S}`$、並びを壊した学習画像の共分散を$`\mathbf{C}`$とすると、次の$`b(x)`$が、$`p(x)`$と1対1に対応します。

```math
\begin{aligned}
b(x)&=\frac{y^{\top}\mathbf{H}\,y}{|y|^{2}}\\
y&=\mathbf{S}^{-1/2}x\\
\exp\mathbf{H}&=\mathbf{S}^{-1/2}\,\mathbf{C}\,\mathbf{S}^{-1/2}
\end{aligned}
```

$`b(x)`$は、関係が失われ始めたことを最も鋭くとらえる検定でもあります（論文の命題2）。

## 関係は、いつ、どこで見えるのか

<p align="center">
  <picture>
    <source media="(max-width: 500px)" srcset="assets/where-phone.svg">
    <source media="(prefers-color-scheme: dark)" srcset="assets/where-dark.svg">
    <img src="assets/where-light.svg" width="100%" alt="左は、CIFAR-10の生成モデルの散布図。離れた部分の関係が見えるモデルほど、AUROCが高い。学習が進むと、紺の線に沿って右上へ動く。小片を並べ替えた画像で学習したモデルは、赤の線のように左下にとどまる。右は、目と段をつなぎ替えた結果。数字で学習した目を、CIFAR-10で学習した段につなぐと92%、逆につなぐと66%。">
  </picture>
</p>

- **いつ**：左半分と右半分を別の写真にしても、学習前のネットワークには、見慣れなく見えません。学習が進むと見慣れなく見えるようになり、分布外の画像を見分ける力も、一緒に上がります（左の紺）。小片を並べ替えた画像で学習すると、どちらも育ちません（赤）。
- **どこで**：関係を見つけるのは、解像度が8×8の段です。それより前の層は、部分を読んで渡すだけの「目」です。数字の写真しか見たことのない目でも、CIFAR-10で学習した段につなげば、CIFAR-10をほかの画像と見分けられます。逆につなぐと、見分けられません（右）。

## Arpeggio：関係を見つける段だけを残す

関係を見つけるのに要るのが1つの段だけなら、前の層は、部分さえ読めればよいはずです。Arpeggioは、8×8の段だけを残し、その前の層を、小さなネットワークに替えます。判定する画像は1回だけ通し、同じくらい見慣れない学習画像が何枚あるかを、3通りに数えて、対数を足します。

<p align="center">
  <picture>
    <source media="(max-width: 500px)" srcset="assets/three-phone.svg">
    <source media="(prefers-color-scheme: dark)" srcset="assets/three-dark.svg">
    <img src="assets/three-light.svg" width="100%" alt="スコアS(x)は、近くにいる学習画像の枚数の対数、関係を失った側に同じだけ寄った枚数の対数、同じくらい見慣れない枚数の対数の和。">
  </picture>
</p>

3つとも学習画像の枚数なので、重みを決める必要がありません。分布外の画像は、一度も使いません。

## 結果

| 手法 | CIFAR<br>‑10 | SVHN | CelebA | ImageNet<br>‑64 | Fashion<br>MNIST | 平均↑ | FPR95↓ | ミリ秒↓ |
|:--|--:|--:|--:|--:|--:|--:|--:|--:|
| NLL（尤度） | 57.4 | 99.3 | 80.9 | 54.6 | 32.8 | 65.0 | 62.2 | 1006 |
| IC（PNG） | 72.7 | 91.6 | 86.5 | 48.9 | 86.3 | 77.2 | 62.5 | 1007 |
| IC（JPEG2000） | 71.4 | 72.8 | 80.9 | 47.2 | 38.4 | 62.1 | 75.5 | 1008 |
| TT | 62.1 | 99.0 | 84.6 | 59.8 | 62.1 | 73.5 | 60.8 | 1006 |
| MSMA型 | 64.5 | 99.3 | 99.3 | 65.1 | 96.6 | 85.0 | 39.7 | 56 |
| DiffPath | 72.4 | **99.8** | 99.8 | 55.5 | 80.6 | 81.6 | 47.4 | 28 |
| GEPC | 49.9 | 92.0 | 99.0 | 52.0 | 83.9 | 75.4 | 62.4 | 34 |
| EigenScore | 72.8 | 86.3 | 87.4 | 45.2 | 93.8 | 77.1 | 64.1 | 438 |
| CFS | 74.4 | 90.0 | 99.5 | 66.3 | 97.3 | 85.5 | 45.4 | 0.51 |
| CFS‑kNN | 85.4 | 92.6 | 99.8 | 60.9 | 99.8 | 87.7 | 37.5 | 0.53 |
| **Arpeggio** | **96.4** | 99.3 | **100.0** | **90.7** | **100.0** | **97.3** | **12.5** | **0.078** |

左の5列は、分布内のデータセットごとのAUROCです。数値は%で、太字は列の中で最もよい値です。手法の形は、評価と同じデータセットの別の画像で決めました。評価の画像は使っていません。

手法を決めるときに使わなかった分布外の集合との20組では、91.6%に下がります。それでも、CFS-kNNの86.5%を上回ります。

<details>
<summary><b>評価の条件</b></summary>

<br>

- 分布内のデータセットごとに、その学習画像だけで学習した拡散モデルを使い、ほかのデータセットの自然画像38組を分布外とします。
- CFSから下は、各集合2000枚で、乱数の種3つの平均です。Arpeggioの平均AUROCの95%信頼区間は、97.19〜97.35です。
- NLLからEigenScoreまでは、各集合500枚です。同じ500枚で、Arpeggioの平均AUROCは97.4%です。
- 時間は、RTX 2080 Tiで画像1枚を判定する時間の、5つのモデルの平均です。CFSから下は半精度、ほかは単精度で測りました。

</details>

<details>
<summary><b>ほかの生成モデルでの結果</b></summary>

<br>

式も定数も変えずに、ほかの生成モデルにも当てはめました（平均AUROC、%）。前の層は、替えていません。

<table>
<tr><th align="left" nowrap>モデル</th><th align="left" nowrap>分布内</th><th align="left" nowrap>分布外</th><th align="right" nowrap>CFS</th><th align="right" nowrap>CFS‑kNN</th><th align="right" nowrap>Arpeggio</th></tr>
<tr><td nowrap>ADM（256）</td><td nowrap>ImageNet</td><td nowrap>4集合</td><td align="right">75.3</td><td align="right">63.6</td><td align="right"><b>86.6</b></td></tr>
<tr><td nowrap>ADM（256）</td><td nowrap>LSUNの寝室</td><td nowrap>ほかの部屋</td><td align="right">60.4</td><td align="right">56.0</td><td align="right"><b>84.4</b></td></tr>
<tr><td nowrap rowspan="2">EDM2‑XS（512）</td><td nowrap rowspan="2">ImageNet</td><td nowrap>近い</td><td align="right">65.4</td><td align="right">64.1</td><td align="right"><b>74.9</b></td></tr>
<tr><td nowrap>遠い</td><td align="right">73.4</td><td align="right">68.0</td><td align="right"><b>93.0</b></td></tr>
<tr><td nowrap rowspan="2">DiT‑XL/2（256）</td><td nowrap rowspan="2">ImageNet</td><td nowrap>近い</td><td align="right">63.1</td><td align="right">60.4</td><td align="right"><b>74.5</b></td></tr>
<tr><td nowrap>遠い</td><td align="right">69.8</td><td align="right">61.6</td><td align="right"><b>85.8</b></td></tr>
<tr><td nowrap>U‑ViT‑S/2</td><td nowrap>CIFAR‑10</td><td nowrap>9集合</td><td align="right">64.7</td><td align="right">76.7</td><td align="right"><b>86.4</b></td></tr>
<tr><td nowrap>フローマッチング</td><td nowrap>4つの平均</td><td nowrap>自然画像</td><td align="right">87.1</td><td align="right">93.3</td><td align="right"><b>94.4</b></td></tr>
<tr><td nowrap>VAE</td><td nowrap>4つの平均</td><td nowrap>自然画像</td><td align="right">81.5</td><td align="right">–</td><td align="right"><b>88.9</b></td></tr>
</table>

近い：SSB-hardとNINCO。遠い：iNaturalist、Textures、OpenImage-O。4集合：NINCOと遠い3つ。VAEのCFSの列は、尤度の下界を使った値です。

</details>

## 見慣れたものに似た画像は、見慣れて見える

CIFAR-10のモデルにCIFAR-100の画像を入れて、クラスごとの見慣れなさの中央値を並べると、両端は次の4つずつになります。CIFAR-10には、乗用車とトラック、犬と猫と鹿がいます。

<p align="center">
  <picture>
    <source media="(max-width: 500px)" srcset="assets/classes-phone.svg">
    <source media="(prefers-color-scheme: dark)" srcset="assets/classes-dark.svg">
    <img src="assets/classes-light.svg" width="100%" alt="最も見慣れている4クラスは、小型トラック0.00、バス0.11、キツネ0.11、オオカミ0.14。最も見慣れない4クラスは、森0.48、雲0.49、キーボード0.53、洋服だんす0.55。">
  </picture>
</p>

## 限界

- 見慣れたものによく似た画像は、関係をほとんど失っていないので、見分けられません。CIFAR-10に対する、CIFAR-100の小型トラックがそうです。
- 分布内の画像を見慣れたモデルが要ります。CelebAのモデルでCIFAR-10を分布内にすると、分布外のCelebAのほうが見慣れて見えます。
- 加えるノイズが小さいので、画像の縮め方や保存の仕方の違いにも反応します。ImageNet-64では、保存の跡のない4集合に限ると、AUROCは89.8%です。

## 使い方

```python
import torch
from arpeggio import data
from arpeggio.fast import Fast
from arpeggio.score import Bank

device = torch.device("cuda")
net = data.reader("edmc10", device, eye=True)          # CIFAR-10のモデルの8×8の段と、小さな目

# 学習画像と、その並びを壊した版を読む
training = data.read(net, "cifar10_train", data.kept(50000), training=True)
bank = Bank(training, device)

# images: デバイス上の uint8 [n, 32, 32, 3]
scores = Fast(net, bank)(images)                       # S(x)。大きいほど分布内らしい

s = bank.score(data.read_images(net, images))          # 同じ値と、その内訳
-s["-p"]                                               # 見慣れなさp(x)。0は学習画像、1は並びを壊した学習画像
```

小さな目は、`python scripts/train_eye.py --model edmc10`で、1つのモデルにつき1時間から2.5時間で学習できます。準備の手順と、すべての実験の走らせ方は、[`code/README.md`](code/README.md)にあります。論文の表は、`python code/results/tables.py`で表示できます。学習済みの重みと、データセットは含みません。

## ファイルの構成

- [`paper`](paper)：論文の[PDF](paper/Arpeggio_JA.pdf)（NeurIPSの形式、本文8ページと付録）と、[LaTeXソース](paper/ja)
- [`poster`](poster)：A1のポスター（[PDF](poster/Arpeggio_poster_A1.pdf)と[PowerPoint](poster/Arpeggio_poster_A1.pptx)）
- [`code`](code)：Arpeggio、CFS、すべての実験、画像の一覧、[結果の数値](code/results)
- [`assets`](assets)：このページの図
