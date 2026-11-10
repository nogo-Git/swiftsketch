# 研究会スライド用の画像

作図：`python tools/make_slides_kenkyukai.py all`（mysketch_env、GPU なし）。既存の SVG だけを使い、最適化・学習は回していない。乱数はすべて seed 0。

## 共通の描き方

- SVG は 512 × 512、白背景、線の太さは SVG の値のまま（最適化の出力は 5.0）。PNG は cairosvg で 1024 × 1024（2 倍）に描画。同じ内容の SVG を同じ名前で置いている。
- SwiftSketch の出力（224 のキャンバス・太さ 2.0）は、評価（`*_w5.png`）と同じく 512・太さ 5.0 に描き直した。パスの座標を 512/224 倍した 512 のキャンバスの SVG を書き、それを描画している。評価の `n<n>_s0_w5.png` との差（512 に縮小して比較）は、画素の平均で 0.36/255 以下。
- 入力画像は最適化の run の `input.png`（512²、背景を白にした正規化済みのもの）を Lanczos で 1024 に拡大した。入力はラスタなので SVG はない。
  - 作業 A：ControlSketch・D0b・V2 の n = 16/24/32 の 9 run の input.png が、7 枚とも同一（md5）であることを確認した。
  - 作業 B：V2 の run（opt_compare の T16_s0）の input.png。npz の画像とはマスクの内側で一致し、マスクの外側を白にしたもの。ControlSketch の SVG（npz の svg_<n>s）、SwiftSketch の SVG とは同じ座標系（最終評価で同じ参照に対して採点されている）。
- 一覧（compare_*.png）は、1 セル 512 px に縮小し、薄い灰色の枠を付けた確認用。

## 作業 A：提案手法を V2 に差し替え（`A/`、`compare_A.png`）

| 画像 | 用途 |
|---|---|
| horse_14 | 研究目的・定性評価（原稿の fig:qualitative と同じ：paper/configs/qualitative_v3.yaml） |
| airplane_0 | 研究目的・定性評価（同上）／まとめの airplane |
| teapot_0, fish_10, flower_5 | まとめ（下の注を参照） |
| elephant_3, rabbit_1 | 予備 |

- まとめの画像：中間発表のまとめの図にどの画像を使ったかの記録は見つからなかった。`outputs/slides_mid2/README.md` の「C. まとめのページに追加する結果」は horse・airplane・teapot を除いた候補 8 枚で、最終的にどれを使ったかは書かれていない。そのため指定の teapot_0, airplane_0, fish_10, flower_5 を使った（teapot_0・airplane_0・fish_10 は fig:qualitative と同じ、fish_10・flower_5 は C の候補にも入っている）。
- 元の run：ControlSketch は主表の `ControlSketch/output_v2_kmeans/KM_n<n>_s0`、D0b は原稿の版（主表の seed 0：`outputs/analysis/v2_d0b_s0_eval_inputs`、画像により `output_stage1` / `output_rerun_stage3_n` / `output_rerun_stage4_n32` / `output_v2_d0b`）、V2 は `outputs/main_v2/runs/V2_n<n>_s0`。どれも評価に使った final_sketch.png と同じ run の final_svg.svg。
- ファイル名：`<画像>_in.png`、`<画像>_{cs,d0b,v2}_n{16,24,32}.{png,svg}`。

### 目で見た所見

- horse_14 の n = 16：V2 でも頭の輪郭（両耳と顔の左右の線）は残っている。ControlSketch では頭頂の曲線と短い線だけで、頭が閉じていない。ただし V2 は頭の中で線が交差していて、D0b より込み入って見える。
- airplane_0 の n = 16：V2 でも胴体が閉じた縦長の楕円として残っている（D0b とほぼ同じ形）。ControlSketch では胴体が途中で切れ、上に長い線が突き出す。
- まとめの 4 枚（n = 16）：どれも V2 と ControlSketch の差は見て分かる。teapot_0 は胴の外形・蓋・台座が閉じる（ControlSketch は胴の線が点線状）。fish_10 は体の外形と尾びれがつながる（ControlSketch はばらばら）。ただし V2 では体の下側に交差する線がある。flower_5 は花びらの外形と中心の円が閉じる（ControlSketch は放射状の短い線）。airplane_0 は上のとおり。
- 保たれていない例はなかったので、`compare_A_alt.png` は作っていない。基準（主表の n = 16・seed 0 の F4 の差 V2 − ControlSketch の大きい順、クラスが重ならない 5 枚）による候補は `selection.json` の alt_candidates_A：
  - bicycle_7：F4 V2 0.698、ControlSketch 0.256、差 +0.442
  - house_27：F4 V2 0.520、ControlSketch 0.232、差 +0.287
  - airplane_0：F4 V2 0.818、ControlSketch 0.546、差 +0.272
  - teapot_2：F4 V2 0.628、ControlSketch 0.389、差 +0.240
  - guitar_0：F4 V2 0.567、ControlSketch 0.344、差 +0.222
  - `python tools/make_slides_kenkyukai.py alt` で同じ形式の一覧を作れる。

## 作業 B：SwiftSketch の生成例（`B/`、`compare_B_n16.png`、`compare_B_n32.png`）

### 選び方（画像を見る前に決めた）

- 対象：`outputs/opt_compare/selection.txt` の 120 枚のうち lion・bird・cat（各 20 枚）。
- 典型例：各クラスで、(iii) の n = 16・seed 0 の F4（太さ 5.0、`outputs/swiftsketch_eval/final/summary/per_image.csv`）が 20 枚の中央値に最も近い 1 枚。
- 限界の例（lion）：(iii) の n = 16・seed 0 の目（eyes）の再現率が 0 で、(ii) では 0 より大きい画像（`outputs/swiftsketch_eval/element_recall/recall.csv`）。典型例の lion_1964 もこの条件に当てはまったので、それを除いた 6 枚（lion_1264, 2116, 3086, 321, 331, 4517）から、(iii) の F4 が中央値に最も近いものにした。

| クラス | 中央値（(iii) n16 F4） | 典型例 | その F4 |
|---|---|---|---|
| lion | 0.453 | lion_1964 | 0.456 |
| bird | 0.438 | bird_1329 | 0.434 |
| cat | 0.431 | cat_805 | 0.426 |

限界の例：lion_1264（(iii) n16 F4 0.462）。

### 選んだ画像の指標（seed 0、太さ 5.0）

| 画像 | 種類 | 生徒 | n | F4 | Recognition | 外形の再現率 | 目の再現率 |
|---|---|---|---|---|---|---|---|
| lion_1964 | 典型例 | (ii) | 16 | 0.370 | 0.727 | 0.406 | 0.193 |
| lion_1964 | 典型例 | (ii) | 32 | 0.467 | 0.971 | 0.459 | 0.266 |
| lion_1964 | 典型例 | (iii) | 16 | 0.456 | 0.014 | 0.525 | 0.000 |
| lion_1964 | 典型例 | (iii) | 32 | 0.532 | 0.039 | 0.612 | 0.138 |
| lion_1264 | 限界の例 | (ii) | 16 | 0.282 | 0.140 | 0.194 | 0.185 |
| lion_1264 | 限界の例 | (ii) | 32 | 0.438 | 0.101 | 0.315 | 0.177 |
| lion_1264 | 限界の例 | (iii) | 16 | 0.462 | 0.081 | 0.570 | 0.000 |
| lion_1264 | 限界の例 | (iii) | 32 | 0.524 | 0.246 | 0.679 | 0.031 |
| bird_1329 | 典型例 | (ii) | 16 | 0.410 | 0.007 | 0.323 | 0.725 |
| bird_1329 | 典型例 | (ii) | 32 | 0.541 | 0.346 | 0.396 | 0.650 |
| bird_1329 | 典型例 | (iii) | 16 | 0.434 | 0.006 | 0.425 | 0.575 |
| bird_1329 | 典型例 | (iii) | 32 | 0.498 | 0.000 | 0.506 | 0.425 |
| cat_805 | 典型例 | (ii) | 16 | 0.347 | 0.979 | 0.383 | 0.000 |
| cat_805 | 典型例 | (ii) | 32 | 0.462 | 0.959 | 0.577 | 0.413 |
| cat_805 | 典型例 | (iii) | 16 | 0.426 | 0.944 | 0.815 | 0.000 |
| cat_805 | 典型例 | (iii) | 32 | 0.461 | 0.888 | 0.839 | 0.000 |

- 元の SVG：ControlSketch は `outputs/opt_compare/inputs/<class>/<画像>.npz` の `svg_<n>s`、V2 は `outputs/opt_compare/runs/T<n>_s0/.../final_svg.svg`、SwiftSketch は `outputs/swiftsketch_eval/final/gen/{cond_ii,cond_iii}/heldout/s0/<class>/<画像>/n<n>_s0.svg`。
- モデル：`outputs/swiftsketch_runs/{cond_ii,cond_iii}/final.json`。拡散モデルは milestones/model000010000.pt（10K）、精製ネットワークは学習し直した refine/model000010000.pt。
- ファイル名：`<画像>_in.png`、`<画像>_{cs,v2,ssii,ssiii}_n{16,32}.{png,svg}`（ssii = SwiftSketch (ii)、ssiii = SwiftSketch (iii)）。

### 目で見た所見

- 外形：lion の 2 枚と cat_805 では、(iii) で体の外形が閉じた形で残る。たてがみ・尾・耳も残り、(ii) より輪郭がつながっている（外形の再現率も (iii) が高い）。bird_1329 は (ii)・(iii) とも、垂れ下がった片方の翼と頭・くちばしがほぼ描かれず、外形は保たれていない。
- 小さな部位：(iii) では目が欠ける。lion の 2 枚は n = 16・32 とも、顔は鼻先の U 字の線だけ。cat_805 は n = 16 で目も鼻もなく、n = 32 でも鼻の短い線だけ。(ii) では lion で目のあたりに短い線が入る。
- Recognition は lion の (iii) で低い（lion_1964 n = 16 で 0.014）。bird_1329 は (ii)・(iii) とも低い。

## 各 PNG の元の SVG

| ファイル | 元 |
|---|---|
| A/horse_14_in.png | outputs/main_v2/runs/V2_n16_s0/horse/horse_14/horse_14_16_strokes_V2_n16_s0/input.png |
| A/horse_14_cs_n16.png | ControlSketch/output_v2_kmeans/KM_n16_s0/horse/horse_14/horse_14_16_strokes_KM_n16_s0/final_svg.svg |
| A/horse_14_cs_n24.png | ControlSketch/output_v2_kmeans/KM_n24_s0/horse/horse_14/horse_14_24_strokes_KM_n24_s0/final_svg.svg |
| A/horse_14_cs_n32.png | ControlSketch/output_v2_kmeans/KM_n32_s0/horse/horse_14/horse_14_32_strokes_KM_n32_s0/final_svg.svg |
| A/horse_14_d0b_n16.png | ControlSketch/output_stage1/D0b/horse/horse_14/horse_14_16_strokes_D0b/final_svg.svg |
| A/horse_14_d0b_n24.png | ControlSketch/output_rerun_stage3_n/D0b/horse/horse_14/horse_14_24_strokes_D0b/final_svg.svg |
| A/horse_14_d0b_n32.png | ControlSketch/output_rerun_stage4_n32/D0b/horse/horse_14/horse_14_32_strokes_D0b/final_svg.svg |
| A/horse_14_v2_n16.png | outputs/main_v2/runs/V2_n16_s0/horse/horse_14/horse_14_16_strokes_V2_n16_s0/final_svg.svg |
| A/horse_14_v2_n24.png | outputs/main_v2/runs/V2_n24_s0/horse/horse_14/horse_14_24_strokes_V2_n24_s0/final_svg.svg |
| A/horse_14_v2_n32.png | outputs/main_v2/runs/V2_n32_s0/horse/horse_14/horse_14_32_strokes_V2_n32_s0/final_svg.svg |
| A/airplane_0_in.png | outputs/main_v2/runs/V2_n16_s0/airplane/airplane_0/airplane_0_16_strokes_V2_n16_s0/input.png |
| A/airplane_0_cs_n16.png | ControlSketch/output_v2_kmeans/KM_n16_s0/airplane/airplane_0/airplane_0_16_strokes_KM_n16_s0/final_svg.svg |
| A/airplane_0_cs_n24.png | ControlSketch/output_v2_kmeans/KM_n24_s0/airplane/airplane_0/airplane_0_24_strokes_KM_n24_s0/final_svg.svg |
| A/airplane_0_cs_n32.png | ControlSketch/output_v2_kmeans/KM_n32_s0/airplane/airplane_0/airplane_0_32_strokes_KM_n32_s0/final_svg.svg |
| A/airplane_0_d0b_n16.png | ControlSketch/output_stage1/D0b/airplane/airplane_0/airplane_0_16_strokes_D0b/final_svg.svg |
| A/airplane_0_d0b_n24.png | ControlSketch/output_rerun_stage3_n/D0b/airplane/airplane_0/airplane_0_24_strokes_D0b/final_svg.svg |
| A/airplane_0_d0b_n32.png | ControlSketch/output_rerun_stage4_n32/D0b/airplane/airplane_0/airplane_0_32_strokes_D0b/final_svg.svg |
| A/airplane_0_v2_n16.png | outputs/main_v2/runs/V2_n16_s0/airplane/airplane_0/airplane_0_16_strokes_V2_n16_s0/final_svg.svg |
| A/airplane_0_v2_n24.png | outputs/main_v2/runs/V2_n24_s0/airplane/airplane_0/airplane_0_24_strokes_V2_n24_s0/final_svg.svg |
| A/airplane_0_v2_n32.png | outputs/main_v2/runs/V2_n32_s0/airplane/airplane_0/airplane_0_32_strokes_V2_n32_s0/final_svg.svg |
| A/teapot_0_in.png | outputs/main_v2/runs/V2_n16_s0/teapot/teapot_0/teapot_0_16_strokes_V2_n16_s0/input.png |
| A/teapot_0_cs_n16.png | ControlSketch/output_v2_kmeans/KM_n16_s0/teapot/teapot_0/teapot_0_16_strokes_KM_n16_s0/final_svg.svg |
| A/teapot_0_cs_n24.png | ControlSketch/output_v2_kmeans/KM_n24_s0/teapot/teapot_0/teapot_0_24_strokes_KM_n24_s0/final_svg.svg |
| A/teapot_0_cs_n32.png | ControlSketch/output_v2_kmeans/KM_n32_s0/teapot/teapot_0/teapot_0_32_strokes_KM_n32_s0/final_svg.svg |
| A/teapot_0_d0b_n16.png | ControlSketch/output_stage1/D0b/teapot/teapot_0/teapot_0_16_strokes_D0b/final_svg.svg |
| A/teapot_0_d0b_n24.png | ControlSketch/output_rerun_stage3_n/D0b/teapot/teapot_0/teapot_0_24_strokes_D0b/final_svg.svg |
| A/teapot_0_d0b_n32.png | ControlSketch/output_rerun_stage4_n32/D0b/teapot/teapot_0/teapot_0_32_strokes_D0b/final_svg.svg |
| A/teapot_0_v2_n16.png | outputs/main_v2/runs/V2_n16_s0/teapot/teapot_0/teapot_0_16_strokes_V2_n16_s0/final_svg.svg |
| A/teapot_0_v2_n24.png | outputs/main_v2/runs/V2_n24_s0/teapot/teapot_0/teapot_0_24_strokes_V2_n24_s0/final_svg.svg |
| A/teapot_0_v2_n32.png | outputs/main_v2/runs/V2_n32_s0/teapot/teapot_0/teapot_0_32_strokes_V2_n32_s0/final_svg.svg |
| A/fish_10_in.png | outputs/main_v2/runs/V2_n16_s0/fish/fish_10/fish_10_16_strokes_V2_n16_s0/input.png |
| A/fish_10_cs_n16.png | ControlSketch/output_v2_kmeans/KM_n16_s0/fish/fish_10/fish_10_16_strokes_KM_n16_s0/final_svg.svg |
| A/fish_10_cs_n24.png | ControlSketch/output_v2_kmeans/KM_n24_s0/fish/fish_10/fish_10_24_strokes_KM_n24_s0/final_svg.svg |
| A/fish_10_cs_n32.png | ControlSketch/output_v2_kmeans/KM_n32_s0/fish/fish_10/fish_10_32_strokes_KM_n32_s0/final_svg.svg |
| A/fish_10_d0b_n16.png | ControlSketch/output_stage1/D0b/fish/fish_10/fish_10_16_strokes_D0b/final_svg.svg |
| A/fish_10_d0b_n24.png | ControlSketch/output_rerun_stage3_n/D0b/fish/fish_10/fish_10_24_strokes_D0b/final_svg.svg |
| A/fish_10_d0b_n32.png | ControlSketch/output_rerun_stage4_n32/D0b/fish/fish_10/fish_10_32_strokes_D0b/final_svg.svg |
| A/fish_10_v2_n16.png | outputs/main_v2/runs/V2_n16_s0/fish/fish_10/fish_10_16_strokes_V2_n16_s0/final_svg.svg |
| A/fish_10_v2_n24.png | outputs/main_v2/runs/V2_n24_s0/fish/fish_10/fish_10_24_strokes_V2_n24_s0/final_svg.svg |
| A/fish_10_v2_n32.png | outputs/main_v2/runs/V2_n32_s0/fish/fish_10/fish_10_32_strokes_V2_n32_s0/final_svg.svg |
| A/flower_5_in.png | outputs/main_v2/runs/V2_n16_s0/flower/flower_5/flower_5_16_strokes_V2_n16_s0/input.png |
| A/flower_5_cs_n16.png | ControlSketch/output_v2_kmeans/KM_n16_s0/flower/flower_5/flower_5_16_strokes_KM_n16_s0/final_svg.svg |
| A/flower_5_cs_n24.png | ControlSketch/output_v2_kmeans/KM_n24_s0/flower/flower_5/flower_5_24_strokes_KM_n24_s0/final_svg.svg |
| A/flower_5_cs_n32.png | ControlSketch/output_v2_kmeans/KM_n32_s0/flower/flower_5/flower_5_32_strokes_KM_n32_s0/final_svg.svg |
| A/flower_5_d0b_n16.png | ControlSketch/output_stage1/D0b/flower/flower_5/flower_5_16_strokes_D0b/final_svg.svg |
| A/flower_5_d0b_n24.png | ControlSketch/output_rerun_stage3_n/D0b/flower/flower_5/flower_5_24_strokes_D0b/final_svg.svg |
| A/flower_5_d0b_n32.png | ControlSketch/output_rerun_stage4_n32/D0b/flower/flower_5/flower_5_32_strokes_D0b/final_svg.svg |
| A/flower_5_v2_n16.png | outputs/main_v2/runs/V2_n16_s0/flower/flower_5/flower_5_16_strokes_V2_n16_s0/final_svg.svg |
| A/flower_5_v2_n24.png | outputs/main_v2/runs/V2_n24_s0/flower/flower_5/flower_5_24_strokes_V2_n24_s0/final_svg.svg |
| A/flower_5_v2_n32.png | outputs/main_v2/runs/V2_n32_s0/flower/flower_5/flower_5_32_strokes_V2_n32_s0/final_svg.svg |
| A/elephant_3_in.png | outputs/main_v2/runs/V2_n16_s0/elephant/elephant_3/elephant_3_16_strokes_V2_n16_s0/input.png |
| A/elephant_3_cs_n16.png | ControlSketch/output_v2_kmeans/KM_n16_s0/elephant/elephant_3/elephant_3_16_strokes_KM_n16_s0/final_svg.svg |
| A/elephant_3_cs_n24.png | ControlSketch/output_v2_kmeans/KM_n24_s0/elephant/elephant_3/elephant_3_24_strokes_KM_n24_s0/final_svg.svg |
| A/elephant_3_cs_n32.png | ControlSketch/output_v2_kmeans/KM_n32_s0/elephant/elephant_3/elephant_3_32_strokes_KM_n32_s0/final_svg.svg |
| A/elephant_3_d0b_n16.png | ControlSketch/output_stage1/D0b/elephant/elephant_3/elephant_3_16_strokes_D0b/final_svg.svg |
| A/elephant_3_d0b_n24.png | ControlSketch/output_rerun_stage3_n/D0b/elephant/elephant_3/elephant_3_24_strokes_D0b/final_svg.svg |
| A/elephant_3_d0b_n32.png | ControlSketch/output_rerun_stage4_n32/D0b/elephant/elephant_3/elephant_3_32_strokes_D0b/final_svg.svg |
| A/elephant_3_v2_n16.png | outputs/main_v2/runs/V2_n16_s0/elephant/elephant_3/elephant_3_16_strokes_V2_n16_s0/final_svg.svg |
| A/elephant_3_v2_n24.png | outputs/main_v2/runs/V2_n24_s0/elephant/elephant_3/elephant_3_24_strokes_V2_n24_s0/final_svg.svg |
| A/elephant_3_v2_n32.png | outputs/main_v2/runs/V2_n32_s0/elephant/elephant_3/elephant_3_32_strokes_V2_n32_s0/final_svg.svg |
| A/rabbit_1_in.png | outputs/main_v2/runs/V2_n16_s0/rabbit/rabbit_1/rabbit_1_16_strokes_V2_n16_s0/input.png |
| A/rabbit_1_cs_n16.png | ControlSketch/output_v2_kmeans/KM_n16_s0/rabbit/rabbit_1/rabbit_1_16_strokes_KM_n16_s0/final_svg.svg |
| A/rabbit_1_cs_n24.png | ControlSketch/output_v2_kmeans/KM_n24_s0/rabbit/rabbit_1/rabbit_1_24_strokes_KM_n24_s0/final_svg.svg |
| A/rabbit_1_cs_n32.png | ControlSketch/output_v2_kmeans/KM_n32_s0/rabbit/rabbit_1/rabbit_1_32_strokes_KM_n32_s0/final_svg.svg |
| A/rabbit_1_d0b_n16.png | ControlSketch/output_stage1/D0b/rabbit/rabbit_1/rabbit_1_16_strokes_D0b/final_svg.svg |
| A/rabbit_1_d0b_n24.png | ControlSketch/output_rerun_stage3_n/D0b/rabbit/rabbit_1/rabbit_1_24_strokes_D0b/final_svg.svg |
| A/rabbit_1_d0b_n32.png | ControlSketch/output_rerun_stage4_n32/D0b/rabbit/rabbit_1/rabbit_1_32_strokes_D0b/final_svg.svg |
| A/rabbit_1_v2_n16.png | outputs/main_v2/runs/V2_n16_s0/rabbit/rabbit_1/rabbit_1_16_strokes_V2_n16_s0/final_svg.svg |
| A/rabbit_1_v2_n24.png | outputs/main_v2/runs/V2_n24_s0/rabbit/rabbit_1/rabbit_1_24_strokes_V2_n24_s0/final_svg.svg |
| A/rabbit_1_v2_n32.png | outputs/main_v2/runs/V2_n32_s0/rabbit/rabbit_1/rabbit_1_32_strokes_V2_n32_s0/final_svg.svg |
| B/lion_1964_in.png | outputs/opt_compare/runs/T16_s0/lion/lion_1964/lion_1964_16_strokes_T16_s0/input.png |
| B/lion_1964_cs_n16.png | outputs/opt_compare/inputs/lion/lion_1964.npz の svg_16s |
| B/lion_1964_v2_n16.png | outputs/opt_compare/runs/T16_s0/lion/lion_1964/lion_1964_16_strokes_T16_s0/final_svg.svg |
| B/lion_1964_ssii_n16.png | outputs/swiftsketch_eval/final/gen/cond_ii/heldout/s0/lion/lion_1964/n16_s0.svg（512・太さ 5.0 に描き直し） |
| B/lion_1964_ssiii_n16.png | outputs/swiftsketch_eval/final/gen/cond_iii/heldout/s0/lion/lion_1964/n16_s0.svg（512・太さ 5.0 に描き直し） |
| B/lion_1964_cs_n32.png | outputs/opt_compare/inputs/lion/lion_1964.npz の svg_32s |
| B/lion_1964_v2_n32.png | outputs/opt_compare/runs/T32_s0/lion/lion_1964/lion_1964_32_strokes_T32_s0/final_svg.svg |
| B/lion_1964_ssii_n32.png | outputs/swiftsketch_eval/final/gen/cond_ii/heldout/s0/lion/lion_1964/n32_s0.svg（512・太さ 5.0 に描き直し） |
| B/lion_1964_ssiii_n32.png | outputs/swiftsketch_eval/final/gen/cond_iii/heldout/s0/lion/lion_1964/n32_s0.svg（512・太さ 5.0 に描き直し） |
| B/lion_1264_in.png | outputs/opt_compare/runs/T16_s0/lion/lion_1264/lion_1264_16_strokes_T16_s0/input.png |
| B/lion_1264_cs_n16.png | outputs/opt_compare/inputs/lion/lion_1264.npz の svg_16s |
| B/lion_1264_v2_n16.png | outputs/opt_compare/runs/T16_s0/lion/lion_1264/lion_1264_16_strokes_T16_s0/final_svg.svg |
| B/lion_1264_ssii_n16.png | outputs/swiftsketch_eval/final/gen/cond_ii/heldout/s0/lion/lion_1264/n16_s0.svg（512・太さ 5.0 に描き直し） |
| B/lion_1264_ssiii_n16.png | outputs/swiftsketch_eval/final/gen/cond_iii/heldout/s0/lion/lion_1264/n16_s0.svg（512・太さ 5.0 に描き直し） |
| B/lion_1264_cs_n32.png | outputs/opt_compare/inputs/lion/lion_1264.npz の svg_32s |
| B/lion_1264_v2_n32.png | outputs/opt_compare/runs/T32_s0/lion/lion_1264/lion_1264_32_strokes_T32_s0/final_svg.svg |
| B/lion_1264_ssii_n32.png | outputs/swiftsketch_eval/final/gen/cond_ii/heldout/s0/lion/lion_1264/n32_s0.svg（512・太さ 5.0 に描き直し） |
| B/lion_1264_ssiii_n32.png | outputs/swiftsketch_eval/final/gen/cond_iii/heldout/s0/lion/lion_1264/n32_s0.svg（512・太さ 5.0 に描き直し） |
| B/bird_1329_in.png | outputs/opt_compare/runs/T16_s0/bird/bird_1329/bird_1329_16_strokes_T16_s0/input.png |
| B/bird_1329_cs_n16.png | outputs/opt_compare/inputs/bird/bird_1329.npz の svg_16s |
| B/bird_1329_v2_n16.png | outputs/opt_compare/runs/T16_s0/bird/bird_1329/bird_1329_16_strokes_T16_s0/final_svg.svg |
| B/bird_1329_ssii_n16.png | outputs/swiftsketch_eval/final/gen/cond_ii/heldout/s0/bird/bird_1329/n16_s0.svg（512・太さ 5.0 に描き直し） |
| B/bird_1329_ssiii_n16.png | outputs/swiftsketch_eval/final/gen/cond_iii/heldout/s0/bird/bird_1329/n16_s0.svg（512・太さ 5.0 に描き直し） |
| B/bird_1329_cs_n32.png | outputs/opt_compare/inputs/bird/bird_1329.npz の svg_32s |
| B/bird_1329_v2_n32.png | outputs/opt_compare/runs/T32_s0/bird/bird_1329/bird_1329_32_strokes_T32_s0/final_svg.svg |
| B/bird_1329_ssii_n32.png | outputs/swiftsketch_eval/final/gen/cond_ii/heldout/s0/bird/bird_1329/n32_s0.svg（512・太さ 5.0 に描き直し） |
| B/bird_1329_ssiii_n32.png | outputs/swiftsketch_eval/final/gen/cond_iii/heldout/s0/bird/bird_1329/n32_s0.svg（512・太さ 5.0 に描き直し） |
| B/cat_805_in.png | outputs/opt_compare/runs/T16_s0/cat/cat_805/cat_805_16_strokes_T16_s0/input.png |
| B/cat_805_cs_n16.png | outputs/opt_compare/inputs/cat/cat_805.npz の svg_16s |
| B/cat_805_v2_n16.png | outputs/opt_compare/runs/T16_s0/cat/cat_805/cat_805_16_strokes_T16_s0/final_svg.svg |
| B/cat_805_ssii_n16.png | outputs/swiftsketch_eval/final/gen/cond_ii/heldout/s0/cat/cat_805/n16_s0.svg（512・太さ 5.0 に描き直し） |
| B/cat_805_ssiii_n16.png | outputs/swiftsketch_eval/final/gen/cond_iii/heldout/s0/cat/cat_805/n16_s0.svg（512・太さ 5.0 に描き直し） |
| B/cat_805_cs_n32.png | outputs/opt_compare/inputs/cat/cat_805.npz の svg_32s |
| B/cat_805_v2_n32.png | outputs/opt_compare/runs/T32_s0/cat/cat_805/cat_805_32_strokes_T32_s0/final_svg.svg |
| B/cat_805_ssii_n32.png | outputs/swiftsketch_eval/final/gen/cond_ii/heldout/s0/cat/cat_805/n32_s0.svg（512・太さ 5.0 に描き直し） |
| B/cat_805_ssiii_n32.png | outputs/swiftsketch_eval/final/gen/cond_iii/heldout/s0/cat/cat_805/n32_s0.svg（512・太さ 5.0 に描き直し） |

同じ内容は `sources_A.json`・`sources_B.json` にもある。選んだ基準と値は `selection.json`。

## 追加：スライドで使っている馬と飛行機（`A2/`、`compare_A2.png`）

スライドの「既存手法の問題」「研究目的」「定性評価」の馬と飛行機は horse_14・airplane_0 ではなかったため、評価画像 50 枚の horse_*・airplane_* の入力を `candidates_horse_airplane.png` に並べて特定した。

- 馬：**horse_8**（灰色のまだら模様、黒っぽいたてがみと脚、顔が左の横向き）
- 飛行機：**airplane_3**（白い旅客機を向かって左前から見たもの。両翼のエンジンと前輪が見え、尾翼が左奥に立つ）
- 既存の図の記録 `outputs/slides_figures/*_cells.json` も horse_8・airplane_3 を使っている。ただし horse_8 は **seed 1**（`slides_candidates/vs_controlsketch/horse_8_s1`）で、airplane_3 は seed 0。ここではすべて seed 0 で作った。
- 描き方・元の run・ファイル名の規則は作業 A と同じ。作図は `make_slides_kenkyukai.make_a(['horse_8', 'airplane_3'], OUT / 'A2', 'compare_A2.png')`。

### 目で見た所見（n = 16、seed 0）

- horse_8：ControlSketch では頭（顔の輪郭）が欠けている。耳と頭頂からたてがみへの曲線、首の前の線はあるが、額から鼻先・顎の線がなく、顔が描かれていない。V2 では額・鼻先・顎の輪郭がつながり、頭の形が保たれている（D0b とほぼ同じ）。
- airplane_3：ControlSketch では胴体の形が崩れている。機首の輪郭が閉じず、上に浮いた弧が 1 本あり、胴体の下側は翼の線と絡まっている。V2 では機首の丸い輪郭と胴体の上側の線が保たれている（D0b とほぼ同じ）。ただし胴体の下側は翼・エンジンの線と交差し、尾翼は 1 本の直線ではなく細いループになっている。

### 各 PNG の元の SVG

| ファイル | 元 |
|---|---|
| A2/horse_8_in.png | outputs/main_v2/runs/V2_n16_s0/horse/horse_8/horse_8_16_strokes_V2_n16_s0/input.png |
| A2/horse_8_cs_n16.png | ControlSketch/output_v2_kmeans/KM_n16_s0/horse/horse_8/horse_8_16_strokes_KM_n16_s0/final_svg.svg |
| A2/horse_8_cs_n24.png | ControlSketch/output_v2_kmeans/KM_n24_s0/horse/horse_8/horse_8_24_strokes_KM_n24_s0/final_svg.svg |
| A2/horse_8_cs_n32.png | ControlSketch/output_v2_kmeans/KM_n32_s0/horse/horse_8/horse_8_32_strokes_KM_n32_s0/final_svg.svg |
| A2/horse_8_d0b_n16.png | ControlSketch/output_stage1/D0b/horse/horse_8/horse_8_16_strokes_D0b/final_svg.svg |
| A2/horse_8_d0b_n24.png | ControlSketch/output_rerun_stage3_n/D0b/horse/horse_8/horse_8_24_strokes_D0b/final_svg.svg |
| A2/horse_8_d0b_n32.png | ControlSketch/output_rerun_stage4_n32/D0b/horse/horse_8/horse_8_32_strokes_D0b/final_svg.svg |
| A2/horse_8_v2_n16.png | outputs/main_v2/runs/V2_n16_s0/horse/horse_8/horse_8_16_strokes_V2_n16_s0/final_svg.svg |
| A2/horse_8_v2_n24.png | outputs/main_v2/runs/V2_n24_s0/horse/horse_8/horse_8_24_strokes_V2_n24_s0/final_svg.svg |
| A2/horse_8_v2_n32.png | outputs/main_v2/runs/V2_n32_s0/horse/horse_8/horse_8_32_strokes_V2_n32_s0/final_svg.svg |
| A2/airplane_3_in.png | outputs/main_v2/runs/V2_n16_s0/airplane/airplane_3/airplane_3_16_strokes_V2_n16_s0/input.png |
| A2/airplane_3_cs_n16.png | ControlSketch/output_v2_kmeans/KM_n16_s0/airplane/airplane_3/airplane_3_16_strokes_KM_n16_s0/final_svg.svg |
| A2/airplane_3_cs_n24.png | ControlSketch/output_v2_kmeans/KM_n24_s0/airplane/airplane_3/airplane_3_24_strokes_KM_n24_s0/final_svg.svg |
| A2/airplane_3_cs_n32.png | ControlSketch/output_v2_kmeans/KM_n32_s0/airplane/airplane_3/airplane_3_32_strokes_KM_n32_s0/final_svg.svg |
| A2/airplane_3_d0b_n16.png | ControlSketch/output_v2_d0b/D0b_n16_s0/airplane/airplane_3/airplane_3_16_strokes_D0b_n16_s0/final_svg.svg |
| A2/airplane_3_d0b_n24.png | ControlSketch/output_v2_d0b/D0b_n24_s0/airplane/airplane_3/airplane_3_24_strokes_D0b_n24_s0/final_svg.svg |
| A2/airplane_3_d0b_n32.png | ControlSketch/output_v2_d0b/D0b_n32_s0/airplane/airplane_3/airplane_3_32_strokes_D0b_n32_s0/final_svg.svg |
| A2/airplane_3_v2_n16.png | outputs/main_v2/runs/V2_n16_s0/airplane/airplane_3/airplane_3_16_strokes_V2_n16_s0/final_svg.svg |
| A2/airplane_3_v2_n24.png | outputs/main_v2/runs/V2_n24_s0/airplane/airplane_3/airplane_3_24_strokes_V2_n24_s0/final_svg.svg |
| A2/airplane_3_v2_n32.png | outputs/main_v2/runs/V2_n32_s0/airplane/airplane_3/airplane_3_32_strokes_V2_n32_s0/final_svg.svg |

同じ内容は `sources_A2.json`。追加分だけの zip は `slides_kenkyukai_2.zip`。
