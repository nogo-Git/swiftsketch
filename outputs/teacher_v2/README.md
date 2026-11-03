# outputs/teacher_v2：v2 の表による教師データ

学習画像 1,200 枚（bird・cat・dog・lion・elephant・fish の各 200 枚）に、v2 の表の手法でスケッチを付けたものです。

画像の選び方：`outputs/data_split_20261027/split.json` の、取り分け（評価 100 枚）と確認用の画像を除いた残り 880 枚から、各クラス 200 枚を乱数を固定して選びました。乱数は 20261028 です。一覧は `selection.txt` と `selection.json` にあります。

## ディレクトリ

| パス | 中身 |
|---|---|
| `inputs/<class>/<sample>.npz` | 元の npz の複製です。実行の `--target` に使い、書き込みません。SAM 3 のキャッシュは入力ファイルの中身で識別されるので、n を変えても同じマスクが使われます。 |
| `data/<class>/<sample>.npz` | 教師データです。下の表のとおり、キーごとに出力した手法が違います。 |
| `sam3/`、`runs/_semantic_cache/` | (a) で作った SAM 3 の結果と、キャッシュです。 |
| `runs/T16_s0/`、`runs/T24_s0/`、`runs/T32_s0/` | 各回の出力です（final_svg.svg、meta.json など）。 |
| `dist/`、`dist_n2432/` | 分散実行の記録です。dist/ が n=16、dist_n2432/ が n=24・32 です。 |
| `checks_n16/` | n=16 の品質の確認結果です（`tools/teacher_v2_check16.py`）。 |

## data/ の各キー

| キー | 手法 | 状態 |
|---|---|---|
| `svg_8s` | ControlSketch の教師（元の npz のまま） | 元データに n=8 はありません。このキーはありません。 |
| `svg_16s` | **V2**：object_sketching_table_v2.py、--zero_order interior、乱数 0 | 1,200 / 1,200 枚、完了（2026-10-28 11:18 開始、2026-10-30 0:22 完了、`dist/`） |
| `svg_24s` | **V2**（同じ設定、n=24） | 1,200 / 1,200 枚、完了（2026-10-30 8:35 開始、2026-10-31 16:58 完了、`dist_n2432/`） |
| `svg_32s` | **V2**（同じ設定、n=32） | 1,200 / 1,200 枚、完了（2026-10-31 16:41 開始、2026-11-01 20:30 完了、`dist_n2432/`） |
| `image`、`mask`、`attn_map`、`caption` | 元の npz のまま | 変えていません。 |

**svg_16s・svg_24s・svg_32s は、1,200 枚すべてで V2 の出力です。** ControlSketch の教師は残っていません。

2026-11-03 に、1,200 枚すべてで次の 3 点を確かめました。
- 3 つのキーは、それぞれの回の final_svg.svg と同じ中身です。
- image・mask・attn_map・caption は元の npz と同じです。
- 全回で SAM 3 のキャッシュ（n=16 の (a) で作ったもの）がそのまま使われていました。

## 比較 (ii) の ControlSketch の教師

元の `train/`（`/home/takei/sketch/swiftsketch-controlsketch/controlsketch_var_data/train/`）の npz を、`selection.txt` の 1,200 枚に絞って読む予定です。元の `train/` と ControlSketch の教師は変えていません。

## コード

| 用途 | ファイル |
|---|---|
| 選択、SAM 3、svg_16s の書き込み | `tools/teacher_v2.py` |
| svg_24s・svg_32s の書き込み | `tools/teacher_v2_n2432.py` |
| n=16 の分散実行 | `ControlSketch/run_teacher_v2_dist.sh`、`run_teacher_v2_sched.sh` |
| n=24・32 の分散実行 | `ControlSketch/run_teacher_v2_n2432_dist.sh`、`run_teacher_v2_n2432_sched.sh` |
