# 要素取りこぼし：Task 0 / Task 1 の実装・実測報告

2026-09-08、`exp-controlsketch-cov`。プラン§8の停止点まで実装した。
**Task 2 / Task 3 とも実測上の着手条件を満たす。ここで停止し、以降の損失・列挙変更は入れていない。**
Task 0-c のGPU厳密照合は未達であり、測定基盤の全受け入れ条件を満たしたとは扱わない。

## 実装内容

- 幾何設定・層の重み/種類/実マスク・キャンバスサイズを含む参照場キー。
  VLM/SAMキャッシュは維持し、`reference_<24桁hash>.npz` に保存する。
  旧 `reference.npz` は警告表示して無視し、削除しない。
- `grad_log.csv` の既存18列を維持し、変位・損失項別勾配など13列を末尾追加。
  新列は100反復ごと、edge_w_sum/edge_nnzはstep 0だけ記録。
  変位は前回記録からの制御点移動量（512 px換算）。現在は全ストロークが輪郭群。
  項別勾配はスケジュールを含む重み付き項の実際の計算グラフで測定する。
  g_tplは0、内部群の値は空欄。`return_terms=True` 以外のGeoLoss戻り値は従来どおり。
- `build_parser()` と95個の既存CLI既定値スナップショット。
- `tools/compare_element_sets.py`、`tools/measure_edge_coverage.py`、共有の語彙正規化とjoin処理。
  正規化・同義語規則は `configs/element_normalization.json` / `element_synonyms.json`。
- CPU回帰テストとopt-in GPUテスト、変更前GPU生成に由来する640 BのNPYゴールデン。
  詳細なコード確認は [codebase_survey.md](codebase_survey.md)。

新しい生成CLIフラグは **`--rebuild_geo_reference`、既定false** のみ。
既存の `--rebuild_reference` はVLM/SAMも再実行する従来の意味を保つ。
今回の新機能には列挙・初期配置・損失の変更は含まれず、既存のdefault値も変更していない。

## Task 1：B_vis と A の差

50画像・150 runを画像単位に重複排除。
可視性detailは444件から50画像へ重複排除し、method/ストローク数間の不一致は**0件**。
可視性は `score > 0`（0.5を含む）。`--visibility-threshold 1.0` なら1.0だけを含む。

**B_visは417件、B_visにあってA_rawにない要素は269件（64.51%）。**
そのうち表現率50%未満の行は112件。
A_rawは175件、A_keptは129件、SAMで落ちた列挙要素は46件。
CSVは要素レベル535行、クラス別サマリ10行（いずれもヘッダーを除く）。

| クラス | B_vis | B_vis − A_raw | 欠落率 | SAM脱落 |
|---|---:|---:|---:|---:|
| airplane | 50 | 31 | 62.00% | 7 |
| bicycle | 43 | 26 | 60.47% | 9 |
| elephant | 54 | 38 | 70.37% | 1 |
| fish | 54 | 44 | 81.48% | 0 |
| flower | 15 | 2 | 13.33% | 2 |
| guitar | 45 | 32 | 71.11% | 13 |
| horse | 52 | 32 | 61.54% | 5 |
| house | 24 | 8 | 33.33% | 8 |
| rabbit | 45 | 36 | 80.00% | 1 |
| teapot | 35 | 20 | 57.14% | 0 |

表現率は全35個の `outputs_eval_*` 配下から、実際に `sketch_representation` を持つ
**2,584件のJSON**を抽出して再集計した。クラス/要素ごとに `score > 0` の比率を計算し、
CSVの `representation_n` / `representation_positive` に母数・分子を保存した。
異なる出力形式があるため、ディレクトリ名を `details` に限定していない。
反復実験・再評価・画像選択条件の異なる出力も含む記述統計であり、独立試行の成功確率とは解釈しない。

### 指定された失敗例

`house/attic_window` はhouse_15とhouse_27で **Bvis_not_A、sam_dropped=0**。
残る3画像では B_not_visible。表現率は **1/190 = 0.53%**。
一般の `window` を部分一致で `attic_window` に読み替えていない。

`bicycle/saddle` はbicycle_10 / bicycle_4 / bicycle_7で **Bvis_not_A、sam_dropped=0**。
bicycle_1 / bicycle_2では B_not_visible。表現率は **13/295 = 4.41%**。
ただし、Bが `seat` と `saddle` を別IDとして同時に持つ点には注意が必要。
主集計では厳密一致を優先し、AのseatはBのseatに対応させている。
seat自体の表現率は285/295 = 96.61%で、saddleとの差には評価語彙の影響も含まれ得る。

seatをsaddleにも対応させる感度分析では、可視なsaddleのうちbicycle_4とbicycle_7は
A_rawに存在する扱いになる。前者のseatはSAMで脱落、後者は保持されている。
bicycle_10にはseat自体がない。この別解でも欠落は267/417 = **64.03%**で、Task 2の判定は変わらない。
BのIDや評価データそのものは変更していない。

**判定：欠落率10%以上かつ低表現率要素を含むためTask 2はgo。**
ただし語彙の粒度差・同義語の評価上の扱いと、SAM脱落を分離して効果を読む必要がある。

## Task 0-b：参照エッジ被覆率

実際の損失集合である各cacheの旧 `reference.npz:edge_mask` をそのまま使用。
TEED連続画像を白背景から確率へ反転し、256→512へbilinearでリサイズ。
保存された `config.npy` のobj_bb / new_width / new_heightで39画像にreframeを適用した。
前景は部位の和集合に置き換えず、明示outlineがなければrunの `mask.png` を使用。
σ=4 pxのユークリッド距離帯、閾値0.25で測定した。
Task 0-bは連続画像の閾値化の測定であり、新たな細線化は行っていない。

50画像すべてで有効なエッジがあり、**画像平均被覆率47.47%**。
CUDA_VISIBLE_DEVICESを空にした再実行でも、同一の50画像の結果を確認した。
CSVは50行、クラス別サマリ10行。サマリには画像平均と画素数加重平均の両方を保存。

| クラス | 画像平均被覆率 |
|---|---:|
| airplane | 66.31% |
| bicycle | 88.08% |
| elephant | 46.39% |
| fish | 33.06% |
| flower | 39.13% |
| guitar | 27.15% |
| horse | 58.49% |
| house | 38.68% |
| rabbit | 40.15% |
| teapot | 37.30% |

bicycle / guitar / houseの平均は**51.30%**、elephant / rabbitは**43.27%**。
線的クラス内でもbicycleとguitar/houseに大きな差がある。
**平均が70%未満なのでTask 3もgo。** 特にguitar / houseで層2の効果を検証する余地がある。
bicycleは88.08%と高く、層2欠落だけで説明するのは難しい。

TEED元画像はSDXL_normalの1024 px出力で、現在の512 px入力と完全な画素一致ではない。
512 pxに縮小して比較した平均絶対差は全50画像平均1.76/255。
reframe済み画像より元座標のinput.pngに近いことを確認してから変換を適用した。
この解像度差・前処理差を含む既存TEEDによる測定である。

## 検証結果と未達事項

変更前のルートテストは59件成功。変更後は **79件、OK（GPU opt-inの1件をskip）**。
既存95引数の既定値、maxによる層合成、ゼロ重み層の無作用、キャッシュの設定依存性、
GeoLossの戻り値・勾配・RNG状態、ログ有無によるCPU Adam更新のビット一致を検証した。

GPUはelephant_2 × 16 strokes × 20反復で変更前・変更後・変更前の再実行を比較。
生成そのものは完了し、新列とQ=4,387を確認したが、
**要求されたatol=1e-3 / rtol=1e-4でのゴールデン照合は失敗した。**
テストを通すための閾値拡大、ゴールデンの差し替え、既定設定変更はしていない。

| 比較 | 対応ストロークの最大制御点差 | pos最大差 | cov最大差 | total最大差 |
|---|---:|---:|---:|---:|
| 変更前→変更後 | 2.8053 px | 0.046193 | 0.014519 | 0.000551 |
| 変更前→変更前再実行 | 2.4276 px | 0.032347 | 0.049599 | 0.000768 |

最終SVGのソート順も変動するため、表の制御点差は最小二乗のストローク対応付け後の値。
厳密テスト自体はゴールデン配列と直接比較して失敗する。
既存コードでも生じるGPU非決定性が確認できたが、変更の影響が完全にゼロとは証明できていない。

再構築した参照場はedge_pts / edge_w / D_E / edge_mask / sizeが旧場とビット一致。
e_hatだけ最大1.19e-7の差があった。検証条件はgeo_tan_weight=0で、この場は損失に寄与しない。
不一致を隠すために旧参照場を流用する処理は入れていない。

別途101反復を実行し、101行のgrad_logについて、新列がstep 0 / 100だけに入り、
edge定数がstep 0だけに入ることを検証した。
step 100のdisp_all = disp_surfaceは **41.6946 px**、
g_pos = 0.00117869、g_cov = 0.00132004。内部群列は空欄。

全2,000反復のTaskごとの前後比較は未実行。
GPU厳密照合が成立しない点はプランの前提との不一致として残し、Task 2以降を進める前に
決定的な検証条件または許容する統計的回帰基準を決める必要がある。

## 再実行コマンド

リポジトリルートから実行する。

```bash
/mnt/cggfs01disk/takei/miniconda3/envs/mysketch_env/bin/python -m unittest discover -s tests -p 'test_*.py'
/mnt/cggfs01disk/takei/miniconda3/envs/mysketch_env/bin/python tools/compare_element_sets.py
/mnt/cggfs01disk/takei/miniconda3/envs/mysketch_env/bin/python tools/measure_edge_coverage.py

# opt-inの厳密GPUテスト。現ホストでは前述の理由でFAILする。
CUDA_VISIBLE_DEVICES=GPU-5f6db825-0153-9223-5455-95f53dff4be8 \
SWIFTSKETCH_GPU_TESTS=1 OMP_NUM_THREADS=4 \
/mnt/cggfs01disk/takei/miniconda3/envs/mysketch_env/bin/python -m unittest discover -s tests -p test_optimization_smoke.py
```

GPU生成には同環境のbinをPATHに追加し、HF_HUB_OFFLINE=1 / TRANSFORMERS_OFFLINE=1で
既存モデルを使用した。スモークテストはこれをサブプロセス環境に設定し、
semantic cacheを一時ディレクトリへコピーして実行する。
生成入力の書き換えを避けるため `--save_svg_in_dict 0` を指定した。

測定CLIの既定値は、runs-root = `ControlSketch/output_sketches/outputs_cov`、
cache-dir = runs-root/cache、output-dir = `scores`。
要素差分のvisibility-thresholdは0.0、visibility-rootは評価側outputs_eval_20260825。
エッジ測定のedge-sourceはprecomputed、edge-dirは評価側teed_images、sigmaは4.0、thresholdは0.25。
teedモードのみdevice=cudaが使用され、既定のprecomputed測定はGPUを必要としない。

## 未検証のまま残した低 present 率要素（記録）

閾値 0.5 → 0.3 で presence が変わらなかったため、閾値をどう動かしても取れない
8要素。マスクの目視検証は行っていない。合計重み40が flower と house の2クラスに
集中している。

| クラス/要素 | 重み | present率 | 最大スコア |
|---|---:|---:|---:|
| flower/leaf | 12 | 20% | 0.816 |
| flower/sepal | 6 | 20% | 0.523 |
| flower/bud | 5 | 0% | 0.055 |
| rabbit/tail | 5 | 0% | 0.158 |
| fish/gills | 4 | 0% | 0.148 |
| house/attic_window | 4 | 20% | 0.395 |
| house/garage | 3 | 0% | 0.000 |
| house/door_knob | 1 | 0% | 0.076 |

**flower と house の回復量が全10クラス中で最低（画像平均 10.4 / 11.0、全体平均は
37.3）なのは、この8要素で説明される。** flower は leaf(12) + sepal(6) + bud(5) = 23、
house は attic_window(4) + garage(3) + door_knob(1) = 8 に加え、`unreliable` として
除外した walls(26) がある。

本走で flower と house が伸びない場合の原因はここにある。逆に flower/leaf(12) に
手を付ける場合の出発点でもある。

## 実行ホストと測定の対応

SAM3 のスコアは bf16 のため GPU 型番が変わると数千分の一動き、フィルタ境界上の
検出が反転しうる。**検出単位の厳密比較は同一ホストの測定間でのみ成立する。**

| 測定 | ホスト | GPU | 閾値 | 備考 |
|---|---|---|---|---|
| `element_recovery_t050` | host_A | RTX 6000 Ada | 0.5 | union検査なし、検証除外なし |
| `element_recovery_t020` | host_A | RTX 6000 Ada | 0.2 | 同上。閾値掃引の元データ |
| `element_recovery` | host_B | RTX A4000 | 0.3 | union検査あり、検証除外あり |

実測したホスト差:

- 閾値 0.5 での再現比較: 450件中7件が不一致（うち presence の差は2件、0.4%）
- **閾値 0.3 での再現比較: 449件中 presence の不一致は 0件**、n_instances のみ8件（1.78%）
- スコア差の絶対値: 中央値 0.00000、p95 0.0078、最大 0.0195

閾値 0.3 では presence にホスト差が出ない。0.5 付近にスコアが密集するため、
0.5 でのみ境界越えが起きる。

同一ホスト（host_A の t020 を再現）での閾値比較:
**0.5 で 6.22要素/画像、0.3 で 7.56要素/画像。** host_B での実測 7.16 との差は
検証除外35件と union 検査によるもので、ホスト差ではない。

## キャッシュ分離の証拠（第1段本走、50画像 × 4条件 = 200 run）

VLM列挙のキャッシュとSAM3セグメンテーションのキャッシュを分離した
（commit 2f188b3）。分離前は `sam3_confidence_threshold` がキャッシュキーに
入っていなかった。

### 4条件が別ファイルを持つこと

200 run すべてで、条件ごとの `segmentation_key` は一意だった。

| 条件 | element_source | weight_source | thr | segmentation_key | 別キーの数 |
|---|---|---|---:|---|---:|
| D0 | vlm_filtered | vlm | 0.5 | `e37796134739…` | 1 |
| D0c | vlm_filtered | vlm | 0.3 | `503f49ef34b1…` | 1 |
| D0b | all | table | 0.3 | `778e7eb705ed…` | 1 |
| D1 | all | table | 0.3 | `778e7eb705ed…` | 1 |

D0b と D1 がキーを共有するのは正しい。両者は `instance_floor` のみ異なり、
これは配分段の設定でセグメンテーションには影響しない（SAM3の重複実行も避けられる）。

`airplane_0` のキャッシュエントリ内の実ファイル:

```
masks_e3779613473909c7104aa136.npz  sha=a89356a705a1  n=2  px= 7321  [wings, landing gear]
masks_503f49ef34b1977922abd83e.npz  sha=88aac15b3d5f  n=4  px=18737  [fuselage, wings, engines, landing gear]
masks_778e7eb705edeaf14fa9f85b.npz  sha=2dd6ed223022  n=5  px=15986  [+ windows]
masks.npz                           sha=d1802ddfe7e7  n=2  px= 7205  (host_A から seed した旧ファイル)
```

**別ファイル・別ハッシュ・別要素数。**

### 反実仮想：分離前なら閾値の効果はゼロに見えた

分離前（commit d0be220）のキー生成は次のとおりで、条件文字列は
`(element_source, weight_source)` が既定と異なるときだけ付加されていた。

```python
cache_prompt = prompt
if (element_source, weight_source) != ("vlm_filtered", "vlm"):
    cache_prompt = f"{prompt}\n[element_source=... weight_source=...]"
```

**D0 と D0c はどちらも `(vlm_filtered, vlm)` なので、同一ハッシュ・同一
`masks.npz` を共有した。** D0c は D0 の閾値0.5のマスクを読み、保持要素は
D0 と完全に一致し、閾値の寄与は 0 と観測されたはずである。

実測では 50画像中 **18画像**で D0 と D0c の保持要素集合が異なった
（残る32画像は閾値を下げても集合が変わらない）。この18画像分の差が
分離前には観測不能だった。

なお分離前は D0b / D1 も実行できなかった。条件文字列付きの新エントリを
作るにはVLM呼び出しが要るが、VLMは別環境にしか無い。

### 閾値の寄与は 4画像時点の報告から大きく下方修正される

セッション中に airplane 4画像だけで「閾値 +1.75、要素回復 +2.25、閾値が78%」と
報告したが、**50画像全体では閾値 +0.44、要素回復 +3.60、閾値の寄与は11%**だった。
airplane は閾値感度が高い外れ値クラスである。

| クラス | D0 | D0c | D0b | 閾値 | 要素回復 | 閾値の割合 |
|---|---:|---:|---:|---:|---:|---:|
| airplane | 3.4 | 4.8 | 7.6 | +1.4 | +2.8 | 33% |
| bicycle | 2.0 | 2.0 | 8.2 | +0.0 | +6.2 | 0% |
| elephant | 4.6 | 4.6 | 10.0 | +0.0 | +5.4 | 0% |
| fish | 2.4 | 2.4 | 9.0 | +0.0 | +6.6 | 0% |
| flower | 2.4 | 2.8 | 3.0 | +0.4 | +0.2 | 67% |
| guitar | 1.8 | 2.8 | 5.4 | +1.0 | +2.6 | 28% |
| horse | 5.6 | 5.8 | 10.8 | +0.2 | +5.0 | 4% |
| house | 3.0 | 4.0 | 4.0 | +1.0 | +0.0 | 100% |
| rabbit | 3.0 | 3.4 | 7.8 | +0.4 | +4.4 | 8% |
| teapot | 3.2 | 3.2 | 6.0 | +0.0 | +2.8 | 0% |
| **平均** | **3.14** | **3.58** | **7.18** | **+0.44** | **+3.60** | **11%** |

### 訂正後の構図

**要素回復が改善の89%を占める。** 閾値の寄与は11%にとどまる。

閾値が主要因に見える house(100%) と flower(67%) は、**回復量が最低の2クラスで
あり分母が小さいだけ**である。house は D0c → D0b が +0.0、flower は +0.2 で、
要素を全部渡しても保持要素がほとんど増えない。割合が高いのは閾値の効果が
大きいからではなく、比較対象の要素回復がほぼゼロだからである。

この2クラスの回復量が最低であること（画像平均 11.0 / 10.4、全体平均 37.3）は、
本文書の「未検証のまま残した低present率要素」の節と対応する。未検証8要素のうち
7件が house と flower に属し、合計重み31（flower 23 + house 8）に加え、
house には `unreliable` として除外した walls(26) がある。**つまりこの2クラスは
閾値でも要素回復でも取れない要素に重みが集中しており、割合の分母が小さい。**

他の8クラスでは要素回復が支配的（bicycle / elephant / fish / teapot は閾値の
寄与が厳密に0）。

## ホスト差の実例（再現性の注記用）

同一条件・同一閾値・同一要素集合でも、GPU型番が変わるとマスクの画素数が動く。
`run_environment.py` が各 run の `meta.json` と各測定に hostname / GPU / driver /
kernel / torch を記録する。

比較対象:

- **host_A** — RTX 6000 Ada、kernel 6.8.0-136、`masks.npz`（`recorded: retrospective`）
- **host_C** — `npalgpu07`、RTX A5000、kernel 6.8.0-107、driver 570.211.01、
  torch 2.3.1+cu121、`masks_e3779613473909c7104aa136.npz`（`recorded: at_run_time`）

両者は `element_source=vlm_filtered` / `weight_source=vlm` / 閾値0.5 で同一。

| 指標 | 値 |
|---|---:|
| 保持要素集合が一致したキャッシュエントリ | 48 / 50 |
| うちマスク総画素数が異なるもの | **44（92%）** |
| 相対差 中央値 | **0.354%** |
| 相対差 p95 | 11.5% |
| 相対差 最大 | 17.7% |

例:

```
011e137107  [ears, eyes, legs, muzzle, neck]  17708 -> 17720   0.07%
054b6a20ac  [handle, lid, spout]              14262 -> 14651   2.73%
12b9abbaa4  [door, window]                     3058 ->  3008   1.64%
17ef6aac87  [door, roof, window]               9335 ->  7680  17.73%
```

**要素の同一性（presence）は閾値0.3で完全に安定する一方、マスクの境界は動く。**
中央値0.354%は境界1画素分の揺れだが、最大17.7%は0.5のsigmoid閾値付近で
領域がまとまって出入りした結果である。

**論文の再現性の注記に書くのは最大値の方である**: 「GPUが異なると、同一条件・
同一要素集合でもSAM3のマスク面積が最大17.7%変動する」。中央値0.354%を書くと
無視できる誤差に見えるが、別環境で再現したときに数字が合わない理由を説明できる
のは最大値である。

したがって:

- **条件間の比較は同一ホスト・同一画像でのみ厳密。** 本走はこれを満たす
  （GPUは画像単位で割り当て、1画像の4条件は同一GPU）
- **異なるホストで取った測定の画素単位の比較はできない。** presence の比較は
  閾値0.3なら可能
- 論文には実行ホストとGPU型番を明記する必要がある

## 第1段の結果（4条件 × 50画像 × n=16 × 1シード = 200 run）

`npalgpu07`、GPUは画像単位で割り当て（1画像の4条件は同一GPU）。全条件で
union検査オン。**D0 は「現行 + union バグ修正」**。

| cond | element_source | weight_source | floor | thr |
|---|---|---|---|---:|
| D0 | vlm_filtered | vlm | per_element | 0.5 |
| D0c | vlm_filtered | vlm | per_element | 0.3 |
| D0b | all | table | per_element | 0.3 |
| D1 | all | table | none | 0.3 |

### 事前の懸念は外れた（記録）

計画時に「D1 が Fσ で D0 を下回る可能性は十分ある。要素を増やしたぶん
ストロークが散る」と述べた。**この懸念は外れである。**

F4 で precision は −0.018 しか落ちず、recall は +0.038 伸びた。散っていれば
precisionの低下がrecallの増加を上回りFσが下がるが、そうなっていない。
**4条件すべてがFσでD0を上回った。**

### 全体（50画像平均）

| cond | coverage | recog | final | F2 | F4 | DreamSIM↓ | MS-SSIM |
|---|---:|---:|---:|---:|---:|---:|---:|
| D0 | 0.568 | 0.827 | 0.462 | 0.384 | 0.561 | 0.605 | 0.614 |
| D0c | 0.590 | 0.766 | 0.442 | 0.398 | 0.578 | 0.612 | 0.608 |
| **D0b** | 0.585 | 0.754 | 0.460 | **0.405** | **0.594** | 0.610 | 0.615 |
| D1 | 0.549 | 0.778 | 0.424 | 0.403 | 0.585 | 0.608 | 0.610 |

**Fσでは D0b が最良**（F2 +0.022、F4 +0.033）。DreamSIMは幅0.0065で無反応。

### 閾値と要素回復の寄与（Fσ）

| | 保持要素数 | ΔF2 | ΔF4 | F4利得/要素 |
|---|---:|---:|---:|---:|
| 閾値（D0→D0c） | +0.44 | +0.014 | +0.017 | **+0.0382** |
| 要素回復（D0c→D0b） | +3.60 | +0.008 | +0.016 | **+0.0045** |

保持要素数では 11% : 89% だが、**Fσでは拮抗する。閾値で入る要素は1要素あたり
8.5倍効率が良い。**

クラス別の相関（σ=4）:

- 閾値: 保持要素増と ΔF の相関 **r=+0.72, ρ=+0.75**
- 要素回復: **r=+0.34, ρ=+0.34**

**閾値で入る要素は参照エッジ上に乗りやすい**（スコアが境界付近＝既に検出済み
要素の近傍）。**要素回復で入る要素はVLMが一度も列挙しなかったもので、参照エッジ
上に必ずしも乗らない。** 仮説どおりである。

要素回復が Fσ を上げたのは fish / guitar / horse / rabbit / teapot、下げたのは
airplane / bicycle / elephant / flower / house。**bicycle は保持要素が +6.2 と
最大なのに ΔF4 = −0.009**、elephant も +5.4 で −0.005。要素数と Fσ は直結しない。

house は閾値の寄与が保持要素数で100%だったが、**Fσでも閾値が +0.049、要素回復が
−0.028** で一貫している。flower も同様（+0.038 / −0.021）。

### coverage と Fσ は一致しない

D0 → D1 のクラス別:

| class | Δcoverage | ΔF4 | |
|---|---:|---:|---|
| guitar | +0.140 | +0.110 | 両方上昇 |
| bicycle | +0.020 | +0.006 | 両方上昇 |
| fish | +0.073 | **−0.018** | **coverageのみ上昇** |
| horse | −0.173 | −0.006 | 両方低下 |
| flower | −0.100 | +0.023 | coverage低下でFσ上昇 |
| rabbit | −0.027 | +0.064 | 同上 |
| house | ±0.000 | +0.028 | 同上 |

**全体でも D1 の coverage は D0 より低い（−0.019）のに Fσ は高い（+0.024）。**
coverage 単独で判断してはいけないことの実例である。fish は coverage +0.073 で
最大の上昇だが Fσ は −0.018 で唯一の「coverageのみ上昇」クラス。

recognition_score は全条件でD0より低い（−0.048〜−0.073）。final_score も同様。

### D0b vs D1（配分の差）

保持要素数は同一（7.18）なので純粋に `instance_floor` の差。**D0b が F2 +0.002、
F4 +0.009 で上回る。** n=16 では `per_element` が `none` に勝っており、awfの静的
測定（n=16 で 0.898 対 0.856）と一致する。**`instance_floor` の既定を `none` に
格上げしなかった判断は正しかった。** n=24, 32 での逆転は第2段の項目。

### recognition_score の低下は仮説A（内部線）であり仮説B（シルエットの痩せ）ではない

全条件で recognition_score が D0 より低い（−0.048〜−0.073）。切り分けのため、
インクのうち物体シルエットから σ=4 以内にある量を測った。前景は sample npz の
mask（元座標系、input.png と bbox 完全一致）。インクは Fσ と同じく細線化。

| cond | インク総画素 | シルエット近傍 | 近傍割合 | シルエット被覆 |
|---|---:|---:|---:|---:|
| D0 | 2356 | 1606 | 0.698 | 0.814 |
| D0c | 2472 | 1612 | 0.668 | 0.814 |
| D0b | 2650 | 1582 | 0.606 | 0.802 |
| D1 | 2526 | 1610 | 0.648 | 0.815 |

**シルエット近傍のインク量は実質不変**（D0b で −24 画素 = −1.5%、D0c/D1 は +6/+4）。
**シルエットの被覆率も不変**（0.814 → 0.802〜0.815）。割合が下がるのは分母の総
インクが増えた（+12.5%）ためである。

**outline は痩せていない。増えたインクは内部に行った。** したがって
recognition_score の低下は内部線がCLIPの分類を乱していることによる（仮説A）。
これは予算配分の問題なので β の掃引で扱う。

### Fσ は TEED が拾える要素を優遇する（重要な限界）

閾値で入る要素の効率が要素回復の8.5倍という結果には、指標側の説明がある。

閾値 0.5 → 0.3 で入る要素は SAM3 のスコアが境界付近にあり、既に検出済みの要素の
近傍にある。**参照エッジ（TEED）上に乗っている確率が高い。** 一方、要素回復で
入る要素は VLM が一度も列挙しなかったもので、**TEED が拾わない位置にあることが
多い。** `saddle` は自転車の中央部で、TEED が拾いにくい典型である。

**つまり Fσ という指標自体が TEED の拾える要素を優遇している。`saddle` が入っても
Fσ は上がらない。** これは Fσ の実装上の欠陥ではなく、参照を TEED にしたことの
帰結である（要素マスク境界を参照にすると D0b / D1 が構造的に有利になるため、
TEED を選んだのは正しい）。

**要素回復の価値は Fσ では過小評価される。** bicycle が保持要素 +6.2 で ΔF4
−0.009 なのも、増えた要素の多くが TEED 上に無いためと説明できる。最終的な判断に
人間評価が要る理由でもある。この議論は層2（TEEDの内部エッジ）の欠落に接続する。
