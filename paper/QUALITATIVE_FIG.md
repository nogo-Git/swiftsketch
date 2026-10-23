# 定性評価の図（fig:qualitative）の作り方

GPU サーバ側（リポジトリのルート）で実行する。Claude Code に渡す場合はこのファイルごと渡せばよい。

## 0. 配置

```
paper/scripts/make_qualitative.py    # 図を作る（SVG をベクタのまま合成 → PDF / PNG / SVG）
paper/scripts/select_qualitative.py  # ΔF4 で候補を並べ，コンタクトシートを作る
paper/configs/qualitative.yaml       # 設定（パスは仮。要書き換え）
```

依存：`pip install pyyaml cairosvg pillow`（日本語フォントは Noto Sans CJK JP を想定。`fc-list :lang=ja` で確認し，無ければ `font_family` を変更）

## 1. パスを合わせる

`qualitative.yaml` の `root`，`input_image`，`methods[].svg` を実際の出力構成に合わせる。

- 比較手法：`output_v2_kmeans/`（v2 フェーズ 4，現行コード，幾何損失なし）。**表 tab:quantitative と同じ run を使うこと**。フェーズ 4 の完了前に試すなら SDXL_normal（7 月）を一時的に指してよいが，最終版は v2 に差し替える
- 提案手法：`output_v2_d0b/`。seed 0 は「フェーズ 1 の 19 画像＋既存 run 31 画像」の組合せなので，画像によって置き場所が違う。画像ごとに置き場所が違う場合は `methods[].svg_overrides: {画像名: パターン}` で上書きするか，シンボリックリンクで 1 か所にまとめる
- 入力画像は，最適化に使った 512² 正規化済みのもの（対象の長辺 384 px）。SVG と座標が一致していることを確認する
- `*` を含むパターンは glob で解決し，ちょうど 1 件に一致しないとエラーになる

確認：

```
python paper/scripts/make_qualitative.py paper/configs/qualitative.yaml --check
```

## 2. スコア CSV を作る

`select_qualitative.py` は縦持ちの CSV（`image,method,n,seed,F4`）を読む。`method` は `controlsketch` / `ours`。
既存の評価出力（`tools/measure_edge_prf.py` / `tools/eval_rerun_stage.sh` の結果）から `outputs/analysis/qualitative_scores.csv` に書き出す。

## 3. 候補を選ぶ

```
python paper/scripts/select_qualitative.py paper/configs/qualitative.yaml --top 10 --per-class 1
```

- n = 16 の ΔF4（提案 − ControlSketch，全シード平均）の大きい順に表を出し，クラスが重ならない上位 10 枚のコンタクトシート `paper/fig/_qualitative_candidates.pdf` を作る
- `--per-class 2` で 1 クラス 2 枚まで，`--rank-n 24` で n = 24 の差で並べる
- 選ぶときの観点：差が**目で見て**分かる（顔・耳・車輪など部位名で言える），クラスが偏らない，4〜5 枚に絞る。ΔF4 が上位でも見た目の差が分かりにくいものは外す
- 限界を示す例（bicycle のスポーク，guitar の弦）を 1 行入れるかは本文 5.3 節の書き方と合わせて決める

## 4. 図を作る

`images` に選んだ画像を書き，必要なら `highlights` に丸印（512² のキャンバス座標）を書く。

```
python paper/scripts/make_qualitative.py paper/configs/qualitative.yaml
```

出力：`paper/fig/qualitative.pdf`（本文用），`.png`（確認用），`.svg`（手直し用）。

- 既定は 7 列 × セル幅 22.5 mm で全幅約 166 mm（figure* の `\linewidth` に収まる）
- `crop` で余白を詰めている（対象が長辺 384 px で中央配置のため）。はみ出す画像があれば `null` に戻す
- 線幅は SVG の値（5.0）をそのまま使う（図 1 と同じ）
- **シードは両手法とも 0 に固定**（選り好みを避ける。キャプションにも書く）

## 5. LaTeX

```latex
\begin{figure*}[t]
    \centering
    \includegraphics[width=\linewidth]{fig/qualitative.pdf}
    \caption{ControlSketch~\cite{swiftsketch} と提案手法による生成結果の比較。
    左端は入力画像であり、各手法についてストローク数 $n = 32, 24, 16$ の結果を示す（いずれも乱数シード 0）。
    \todo{丸印の説明。例：ControlSketch では $n = 16$ でウサギの顔や耳の輪郭が失われる（丸印）のに対し、提案手法ではそれらが保持される。}}
    \label{fig:qualitative}
\end{figure*}
```
