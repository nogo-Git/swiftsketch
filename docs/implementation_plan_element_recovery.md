# 実装プラン（実装状況反映版）：要素の取りこぼしに対する三つの処方

対象: `/home/takei/sketch/swiftsketch`（branch `exp-controlsketch-cov`, base `a50ca7d`）

このファイルは Codex への指示書である。元プラン（ローカル Claude 作成）を、実際のコードベース調査
結果に合わせて書き直したもの。**元プランと変わった箇所は「▲元プランとの差分」として明示してある。**

**Task 1 と Task 0-b を先に完了し、結果を報告してから Task 2 以降に進むこと。** この 2 つの数字で
Task 2 と Task 3 のどちらが主戦場かが決まる。両方不発なら設計を見直す。

---

## 0. 前提：リポジトリ境界と実測済みの事実

### 0.1 二つのリポジトリ

| 役割 | パス | このプランでの扱い |
|---|---|---|
| 生成側（本リポジトリ） | `~/sketch/swiftsketch` | **変更してよい唯一の場所** |
| 評価側 | `~/sketch/eval`（`element_evaluator/`） | **読み取り専用**。1 行も変更しない |
| CommonSketch メタデータ | `~/sketch/sea/data/CommonSketch/metadata/commonsense_elements.json` | 読み取り専用 |
| TEED 本体 | `~/sketch/TEED`（`ted.py`, `checkpoints/BIPED/5/5_model.pth`） | 読み取り専用 |

▲元プランとの差分: 元プランは単一リポジトリを想定していたが、評価パイプラインは別リポジトリにある。
不変条件 1（評価パイプラインを変更しない）はリポジトリ境界で自動的に守られる。Task 1 は
`~/sketch/eval` からの読み出しのみ。

### 0.2 Python 環境

| 用途 | インタプリタ |
|---|---|
| ControlSketch 本体 / tools / tests | `/mnt/cggfs01disk/takei/miniconda3/envs/mysketch_env/bin/python`（3.9.19, numpy 1.24.4） |
| SAM 3 サブプロセス | `/mnt/cggfs01disk/takei/miniconda3/envs/sam3_env/bin/python`（3.12.13） |
| 評価側 element_evaluator | `.../envs/sea/bin/python`（3.11） |

システムの `python` / `python3` に numpy は入っていない。スクリプトのシバンや実行例は上記の絶対パス
か `conda run -n mysketch_env` を使うこと。

### 0.3 用語（実装上の対応物つき）

| 記号 | 意味 | 実装上の在処 |
|---|---|---|
| A | 生成側の部位列挙（Qwen2.5-VL） | `<cache>/<hash>/parts.json` の `vlm_parts`（SAM 前）/ `parts`（SAM 後） |
| B | CommonSketch のクラス固定要素リスト | `commonsense_elements.json` の `<class>.elements[].name` |
| B_vis | B のうち参照画像に見えると判定されたもの | 評価 detail JSON の `reference_visibility`（値は 0.0/0.5/1.0） |
| w(p) | 参照輪郭画素 p の重み | `reference["edge_w"]`（`losses/geo_loss.py:build_reference`） |
| ρ | 初期ストロークのうち物体内部に置く割合 | **未実装**（Task 4 で追加） |
| n | ストローク予算 | `--num_strokes`（16 / 24 / 32） |

### 0.4 データセットの実寸（重要な訂正）

```
SDXL_samples/<class>/<class>_<id>.npz     10 クラス × 5 枚 = 50 枚
クラス: airplane bicycle elephant fish flower guitar horse house rabbit teapot
評価済み: 50 枚 × {16,24,32} strokes = 150 run（seed 0 のみ）
```

▲元プランとの差分: 元プランは「10 クラス × 各 50 画像」「最低 3 シード」と書いているが、実データは
**1 クラス 5 枚・全 50 枚・seed 0 のみ**。Task 1 の集計母数は 50 枚（要素レベルで数百件）である。
3 シード化は Task 2 以降の新規実験にだけ適用し、既存 150 run の再実行は求めない（GPU コストが
合わないため。必要なら別途指示する）。
また元プランの「17 手法 / 要素レベル 7,089 件」という数字は本環境で裏が取れなかった。
`~/sketch/eval/outputs_eval_*` は 35 ディレクトリ・detail JSON 計 2,614 件である。
表現率を使うなら **その 2,614 件から自分で再集計し、件数を報告に明記すること**（元の 7,089 を
引用しない）。

### 0.5 A は既にキャッシュ済み（Task 1 に GPU は要らない）

```
ControlSketch/output_sketches/outputs_cov/cache/<sha256>/
    parts.json      A（vlm_parts = SAM 前、parts = SAM 後、sam_dropped_parts）
    masks.npz       部位マスク（names + mask_0000.. , uint8, 512×512）
    reference.npz   edge_pts / edge_w / D_E / e_hat / edge_mask / size
```

50 エントリすべてに 3 ファイルが揃っている（確認済み）。`<sha256>` は
`semantic_reference_cache.compute_cache_hash(画像バイト, prompt, model_id, max_parts, vlm_seed, temperature)`。
画像パスとの対応は各 run の `meta.json` にある `cache_hash` と `input_image_path` で引ける。

```
ControlSketch/output_sketches/outputs_cov/<class>/<class>_<id>/<class>_<id>_<n>_strokes/meta.json
```

▲元プランとの差分: 不変条件 4「要素列挙を実行ごとに呼び直さない」は **`ReferenceCache` として既に
実装済み**。新たに作る必要はない。Task 1 は完全にオフラインの join 処理であり、VLM も SAM も
TEED も動かさない。

### 0.6 評価側の出力形式（Task 1 の入力）

```
~/sketch/eval/outputs_eval_20260825/{normal,semantic,semantic_overlap}/
    scores.csv                          列: reference_image,sketch_image,class_name,stroke_count,
                                            method,sample_id,coverage,recognition_score,
                                            final_score,semantic_density,detail_json
    details/<class>/<class>_<id>_<n>_<tag>.json
        commonsense_elements[]           = B
        reference_visibility{}           = B_vis の生値（0.0/0.5/1.0）
        sketch_representation{}
        scores{visible_element_coverage, weighted_element_coverage, recognition_score, final_score, ...}
```

`reference_visibility` は**参照画像だけに依存する**ので、同一 (class, sample_id) では method /
stroke_count をまたいで同じ値になる。Task 1 では **(class, sample_id) で dedupe** すること
（3 methods × 3 strokes の 9 重複を数えると集計が 9 倍に膨らむ）。不一致があれば警告を出して
`normal` の値を採用し、不一致件数を報告する。

### 0.7 既に確認済みの実装事実（Task 0 の調査項目に対する回答）

元プランの Task 0 調査表はここで埋まっている。Codex は**再調査せず**、以下を検証しながら
`docs/codebase_survey.md` に転記し、埋まっていない欄だけ自分で埋めること。

| # | 調査項目 | 実際の状況 |
|---|---|---|
| 1 | A の列挙コード | `ControlSketch/semantic_part_enumerator.py`。プロンプトは `_build_prompt`（`:182`）。呼び出しは `semantic_pipeline.prepare_auto_semantic_data`。`--init_placement semantic --semantic_parts auto` のときのみ。結果は `ReferenceCache` に JSON 保存され、hit 時は VLM も SAM もスキップ |
| 2 | A → SAM3 名詞句 | `SemanticComponent.phrase`（VLM が出す `"trunk of the elephant"` → `_clean_phrase` で `"trunk of elephant"`）。`semantic_segmenter.py:371-377` で `object_name` が含まれなければ前置する |
| 3 | B / `reference_visibility` | 0.6 節参照。本リポジトリには**存在しない** |
| 4 | `w(p)` の構成 | `losses/geo_loss.py:build_reference`（`:157`）。層は `object_sketching.py:451-476` で組む。現在は**部位マスク境界のみ**（重み `3.0 × importance[part]`, `:459`）。部位が 0 個なら前景マスクのみ重み 3.0。重なりは既に `np.maximum`（加算ではない、`:163`） |
| 5 | 参照エッジ地図（TEED） | 本リポジトリには**ない**。`~/sketch/eval/generate_teed_inputs.py` に完成品がある（TEED 推論 + 閾値 + `cv2.ximgproc.thinning` + 最小連結成分長）。距離場 `D_E` との接続点は `build_reference` の `layers` 引数 |
| 6 | 初期ストローク配置 | `painter_params.py:set_attention_threshold_map`（`:490`）→ `semantic_init.build_semantic_initial_points`（`:361`）。**部位輪郭ベース**（3 段配分: outline vs 部位群 → 部位間 → インスタンス間、最大剰余法 + 下限）。K-Means は `--init_placement kmeans` のときだけ |
| 7 | 最適化ループ | `object_sketching.py:main`（`:409`）。`PainterOptimizer`（`painter_params.py:1290`）= `torch.optim.Adam(betas=(0.9, 0.9), eps=1e-6)`, `lr=0.8`（`--lr`）。`--lr_scheduler` は定義されているが未使用 |
| 8 | 評価パイプライン入口 | `~/sketch/eval/element_evaluator/scripts/evaluate_directory.py` ほか。judge は Qwen2.5-VL-7B-Instruct、recognition は `openai/clip-vit-large-patch14`（`configs/default.yaml`） |
| 9 | 設定ファイル形式 | **argparse のみ**（`ControlSketch/config.py`）。yaml も dataclass もない。`configs/` ディレクトリは存在しない。実験条件はシェルスクリプト（`ControlSketch/run_geo_sdxl_shard.sh` など）でフラグを並べる方式 |
| 10 | 乱数シード | `config.set_seed(args.seed)`（`--seed`, 既定 0）が `random` / `numpy` / `torch` / `PYTHONHASHSEED` / `cudnn.benchmark=False` を設定。`cudnn.deterministic` は**未設定**。VLM 用に別途 `--vlm_seed` |

**不変条件 2 の確認結果（報告のみ、削除しない）**: 損失は SDS（`ControlSDSLoss`）+ GeoLoss のみ。
CLIPasso 由来の CLIP 損失は**混入していない**。CLIP が現れるのは (a) `painter_params.py:219 clip_attn`
—`--attn_model clip` のとき、および **`--object_name` が空文字のときも自動でこの経路に入る**
（`:289`）—と、(b) `--annotate_clip_score` による事後注記（`:214`）のみ。どちらも勾配には入らない。
なお init 側 CLIP は `ViT-B/32`、評価側 recognition は `clip-vit-large-patch14` で別モデル。

**より本質的な循環リスク（元プランに無い指摘）**: 評価の `reference_visibility` /
`sketch_representation` を判定するのは **Qwen2.5-VL-7B-Instruct** であり、生成側の部位列挙と
**同一モデル**である。したがって「TEED を損失に使い、評価はマスク境界」という元プラン 5.2 の
分離は的を外している（評価はエッジ地図を一切使わない）。実際に注意すべきは
**Qwen の部位語彙が生成と評価の両側に効いている**点で、これは Task 2 の E1/E2 の解釈に直結する
（4.5 節参照）。

---

## 1. 不変条件

1. **`~/sketch/eval` と `~/sketch/sea` を変更しない。** coverage / recognition_score /
   `reference_visibility` の計算ロジックには一切触れない。
2. **損失に CLIP 由来の項を追加しない。** 現状混入なし（0.7 節）。
3. **既定値を変えない。** 新機能はすべてフラグで無効化でき、無効時は現行と同一の出力を出す。
   これを Task 0-c の回帰テストで保証する。`ControlSketch/config.py` の既存 `add_argument` の
   `default=` を書き換えてはならない（新しい引数の追加のみ可）。
4. **A を実行ごとに呼び直さない。** `ReferenceCache` として既に実装済み。壊さないこと。
   特に Task 3 で `--rebuild_reference` を流用してはいけない（1.5 節）。
5. **既存 CLI と辞書キーを壊さない。** `image` / `mask` / `attn_map` / `caption`、
   `meta.json` の既存キー、`grad_log.csv` / `loss_history.csv` の既存列は保持し、追加のみ行う。

### 1.5 見つかっているキャッシュ整合性バグ（Task 3 の前提として先に直す）

`reference.npz` は `ReferenceCache` の同じエントリに置かれるが、キャッシュキー
（`semantic_reference_cache.compute_cache_hash`, `:79`）は
**画像バイト + VLM プロンプト + model_id + max_parts + vlm_seed + vlm_temperature** だけを含む。
`--geo_min_component_len` / `--geo_blur` / `--geo_structure_rho` / 層の重み構成は含まれない。
`object_sketching.py:434-447` は `reference["size"]` が一致するかだけを見て再利用する。

⇒ **層 2 の重みを変えても古い `reference.npz` が黙って再利用される。** Task 3 の実験が全て無効になる。

修正方針（Task 3 の最初のコミットで実施）:
- `ReferenceCache` に `reference_key` の概念を追加する。`reference.npz` を
  `reference_<geo_hash>.npz` に改名し、`geo_hash` は
  `{min_len, blur, rho, layer 構成（各層の種別と重み）, canvas size}` の sha256 短縮形とする。
- 併せて `--rebuild_geo_reference` を新設する。`--rebuild_reference`（VLM/SAM ごと再実行 = 不変条件 4
  違反）を参照場の作り直しに流用しないこと。
- 既存の `reference.npz` が見つかった場合は「レガシー参照場を無視して再構築する」旨を stdout に
  出して再構築する（削除はしない）。

---

## 2. Task 0：測定基盤

**これ単体で最適化の挙動は変わらない。**

### 0-a. 群ごとの制御点変位と勾配ログ

▲元プランとの差分: `outputs/{run_id}/optim_log.csv` を**新設しない**。既存の
`grad_log.csv`（`object_sketching.py:GRAD_LOG_FIELDS` `:45`, `save_grad_history` `:396`）に**列を追加**する。
既存 18 列（`step,g_sds,g_geo,ratio,cos,g_sds_ema,g_geo_ema,tau,w_geo,w_anc,pos,cov,tan,anc,total,precision,recall,f`）
の順序と名前は保持し、末尾に追加すること。

追加する列（毎 100 反復のみ値を入れ、それ以外の行は空文字にする）:

| 列 | 内容 |
|---|---|
| `disp_all` | 全ストロークの制御点変位の平均（前回記録時点との差、px、canvas 512 基準） |
| `disp_surface` | 輪郭群の平均変位（Task 4 までは `disp_all` と同値） |
| `disp_interior` | 内部群の平均変位（Task 4 まで空） |
| `g_pos`,`g_cov`,`g_tan`,`g_anc`,`g_tpl` | 損失項別の勾配ノルム |
| `g_pos_surface`,`g_cov_surface`,`g_tpl_interior` | 群別の勾配ノルム（Task 4 まで群 1 つ） |
| `edge_w_sum`,`edge_nnz` | `reference["edge_w"].sum()` と `edge_pts.shape[0]`（run 中一定なので step 0 行のみ） |

**Adam に関する元プランの指摘は正しい。** `Adam(betas=(0.9,0.9), eps=1e-6, lr=0.8)` なので勾配ノルム
だけでは動きの大きさを判断できない。変位が主たる観測量。両方出す。

実装上の必須注意:

- 項別勾配ノルムは既存の `losses/geo_loss.grad_norm_ratio`（`:388`, tensor でも tensor 列でも受ける）
  を使い回す。項ごとに `w_pos * pos` などを個別に組み直して `torch.autograd.grad(..., retain_graph=True)`
  を呼ぶ形にする。`GeoLoss.forward` に `return_terms=True` を追加して重みなしの `pos`/`cov`/`tan`/`anc`
  テンソルを返せるようにするのが最小変更。
- **RNG 状態の退避を壊さないこと。** `object_sketching.py:720-776` は勾配プローブの前後で
  CPU/CUDA/numpy/python の RNG 状態を保存・復元している（`GeoLoss.cov` が `torch.randperm` を使うため）。
  新しいプローブは**必ずこの同じブロックの内側**に置く。外に置くと `--grad_log false` と `true` で
  結果が変わり、不変条件 3 が壊れる。
- 変位は `renderer.shapes[i].points` を `detach().clone()` して前回値と比較する。
  `disp` の計算自体は `torch.no_grad()` 下で行う。
- 本番シャードスクリプト `run_geo_sdxl_shard.sh` は `--grad_log false` を渡している。
  新しいスイープスクリプトでは `--grad_log true --grad_log_every 100` にする。

出力先: 既存どおり `<output_dir>/<test_name>/<wandb_name>/grad_log.csv`。

### 0-b. 参照エッジ被覆率の測定（GPU 不要）

新規 `tools/measure_edge_coverage.py`。`tools/measure_vlm_stability.py` の作り（`ROOT` を
`parents[1]`、`ControlSketch` を `sys.path` に追加）に倣うこと。

入力:
- `--cache-dir`（既定 `ControlSketch/output_sketches/outputs_cov/cache`）
- `--runs-root`（既定 `ControlSketch/output_sketches/outputs_cov`）— `meta.json` から hash → 画像パスを解決
- `--edge-source {precomputed,teed}`
  - `precomputed`（**既定・推奨**）: `~/sketch/eval/teed_images/<class>/` の既存 TEED 画像を読む
  - `teed`: `~/sketch/eval/generate_teed_inputs.py` の推論部を import して自前生成（GPU 必要）

処理:
1. 層 1 を**損失と同一の定義で**作る。`<cache>/<hash>/reference.npz` の `edge_mask` をそのまま使う
   （`build_reference` が実際に使っている集合そのもの。自前に `findContours` し直さないこと）。
2. 層 1 を σ = 4 px 膨張（`--sigma`、既定 4）。
3. TEED エッジ地図を二値化（既定 threshold 0.25、`generate_teed_inputs.py` と同じ）し、
   前景マスク（`masks.npz` から復元できない場合は run ディレクトリの `mask.png`）で AND を取る。
4. 被覆率 = 膨張領域の内側にあるエッジ画素数 / 全エッジ画素数。

出力: `scores/edge_coverage.csv`。列 = `class_name,sample_id,cache_hash,sigma,threshold,
n_edge_px,n_covered_px,coverage,n_layer1_px,layer1_source`。加えてクラス別平均を
`scores/edge_coverage_summary.csv` に出す。

▲元プランとの差分: 出力先を `outputs/analysis/` ではなく `scores/`（AGENTS.md が「チェックイン
される評価サマリの置き場」と定めている）にする。また層 1 は「要素マスク境界を作り直す」のではなく
キャッシュ済み `edge_mask` を使う。損失が実際に見ている集合と 1 px もずれないことが重要。

**判定に使う値**: この被覆率が 40% 程度なら層 2 の欠落が症状の主因。90% 以上なら原因は別の場所。
クラス別に見て、bicycle / guitar / house（線的要素が多いクラス）と elephant / rabbit（塊のクラス）で
分けて報告すること。

### 0-c. 回帰テスト

▲元プランとの差分: 元プランの「デフォルト設定で 3 画像 × n=16 を走らせ最終制御点をゴールデン化」は
本環境では実行不能に近い。1 run が ControlNet SD1.5 + Qwen2.5-VL + SAM 3 + 2000 iter で GPU 数十分、
かつ diffvg / cuDNN 由来の非決定性があり bit 一致は保証できない。3 層に分ける。

**(1) CPU ユニットテスト（必須・これが bit 一致を守る本体）**
`tests/` に `unittest` で追加する。**テストフレームワークは pytest ではなく `unittest`**（AGENTS.md）。
実行コマンド:

```bash
cd /home/takei/sketch/swiftsketch
/mnt/cggfs01disk/takei/miniconda3/envs/mysketch_env/bin/python -m unittest discover -s tests -p 'test_*.py'
```

追加するテスト:
- `tests/test_reference_layers.py`
  - 固定の合成マスク 2 枚 + 固定の重みで `build_reference` を呼び、`edge_w` の一意値集合・
    `edge_pts.shape` を固定値と照合する（現行 = 層 1 のみの挙動をロックする）。
  - 層が重なる画素で **max** が取られることを直接検証する（`build_reference` は既に
    `np.maximum` 実装。テストで固定する）。
  - `layer2_weight=0.0` を渡したとき、層 2 を渡さない場合と `edge_w` が完全一致すること（Task 3 で追加）。
- `tests/test_geo_loss_terms.py`
  - `GeoLoss.forward(..., return_terms=True)` を追加したあと、既存の返り値
    `(total, logs)` と `logs` の全キー・値が従来と一致すること。
  - `surface_mask=None`（既定）で全ストローク扱いになり、Task 4 の追加前と `total` が一致すること。
- `tests/test_config_defaults.py`
  - `config.parse_arguments` を `--target <tmp png>` だけで呼び、**全引数の既定値のスナップショット**
    を辞書で照合する。新しい引数の追加は許すが、既存引数の default 変更を検出して落ちるようにする
    （不変条件 3 の自動チェック）。`parse_arguments` は `pydiffvg` と `wandb` を import するので、
    それが CPU で通らない場合は `argparse` 構築部だけを関数に切り出して（`build_parser()`）テストする。

**(2) GPU スモークテスト（opt-in）**
`tests/test_optimization_smoke.py`。環境変数 `SWIFTSKETCH_GPU_TESTS=1` が無ければ
`unittest.SkipTest`。`--num_iter 20 --num_strokes 16 --grad_log true` で 1 画像
（`SDXL_samples/elephant/elephant_2.npz`、キャッシュ hit するので VLM/SAM は走らない）を回し、
最終制御点を `tests/golden/elephant_2_16_iter20.npy` と `atol=1e-3, rtol=1e-4` で比較する。
ゴールデンは Codex が生成してコミットする（16×4×2 float32 = 512 B、小さいので可）。
併せて `grad_log.csv` に新列が埋まっていることを確認する。

**(3) 手動確認（Codex が報告に書く）**
Task ごとに「新機能を無効化した既定設定」で 1 画像 × n=16 を回し、
`grad_log.csv` の `pos`/`cov`/`total` 列と `meta.json` の `Q` が、その Task の変更前と一致することを
確認して差分（あれば）を報告する。

**受け入れ基準:** `unittest` の全テストが通る。`grad_log.csv` に変位列と項別勾配ノルム列が埋まって
いる。`scores/edge_coverage.csv` が 50 枚すべてについて出力される。`docs/codebase_survey.md` が
0.7 節の表を検証済みの形で含む。

---

## 3. Task 1：B_vis \ A の実測（go / no-go 判定）

**コード変更なし・GPU 不要・最優先。**

新規 `tools/compare_element_sets.py`。

### 3.1 入力の解決

1. `--runs-root ControlSketch/output_sketches/outputs_cov` を走査して `*/*/*/meta.json` を集め、
   `input_image_path` から `(class_name, sample_id)` を、`cache_hash` からキャッシュエントリを引く。
   `input_image_path` は `.../SDXL_samples/<class>/<class>_<id>.npz` 形式。
2. A の 2 種を両方読む:
   - `A_raw` = `parts.json` の `vlm_parts[].name`（SAM 前）
   - `A_kept` = `parts.json` の `parts[].name`（SAM 後）、落ちたものは `sam_dropped_parts`
   「A」の主集合は **`A_raw`**（列挙の問題と分節の問題を分離するため）。両方を集計に出す。
3. B = `commonsense_elements.json` の `<class>.elements[].name`（`optional` フラグも保持）。
4. B_vis = 評価 detail JSON の `reference_visibility` が **> 0** の要素
   （0.5 は「部分的に見える」なので含める。`--visibility-threshold` で 1.0 に変えられるようにする）。
   0.6 節のとおり **(class, sample_id) で dedupe** する。

### 3.2 表記の正規化

▲元プランとの差分: 元プランは「A は自然言語（"the rabbit's whiskers"）」としているが、**実際の A の
`name` は既に正規化済みの短い小文字語**（`trunk` / `ears` / `legs` / `tusks`）である
（`semantic_part_enumerator._clean_phrase` `:534` と `_normalize_components` `:417` が冠詞除去・
小文字化・記号除去・重複排除を済ませている）。自然言語なのは `phrase`（`"trunk of elephant"`）の方。
したがって正規化の負担は元プランの想定よりずっと軽い。実際に必要なのは:

- 小文字化、`_` と空白と `-` の統一
- 単複の統一（`ear`↔`ears`, `wheel`↔`wheels`。A は複数形、B は混在）
- クラス名の前置除去（`house attic window` → `attic window`）
- 複合語の部分一致は**しない**（`window` と `attic_window` を勝手に同一視すると Task 1 の判定が
  自明に潰れる）。同義語は必ず辞書に明記する。

同義語辞書を `configs/element_synonyms.json` に新規作成する（`configs/` ディレクトリも新規）。
形式:

```json
{
  "_meta": {"version": 1, "note": "generation-side A name -> CommonSketch B element id"},
  "guitar": {"strings": ["string"], "tuning_pegs": ["tuners", "machine_heads", "pegs"]},
  "bicycle": {"wheels": ["wheel", "tires", "tyres"], "saddle": ["seat"]}
}
```

正規化規則そのもの（単複の不規則形など）も `configs/element_normalization.json` に外出しする。
**コード中にハードコードしない**（元プランの指示どおり）。10 クラス分なので手作業で足りる。
辞書は Codex が A と B の実データを突き合わせて起草し、埋めた根拠をコメント（`_meta.note`）に残す。

### 3.3 出力

`scores/element_set_diff.csv`（要素レベル・1 行 1 要素）:

```
class_name,sample_id,element,in_A_raw,in_A_kept,in_B,in_B_vis,visibility_score,
sam_dropped,bucket,matched_via
```

`bucket` ∈ {`A_and_Bvis`, `Bvis_not_A`, `A_not_Bvis`, `B_not_visible`}。
`matched_via` ∈ {`exact`, `plural`, `class_prefix`, `synonym`, `unmatched`}。

`scores/element_set_diff_summary.csv`（クラスレベル）: 各 bucket のサイズ、|B_vis \ A| / |B_vis| の比、
`sam_dropped` 件数。

さらに `bucket == Bvis_not_A` の各要素について、0.4 節で再集計した**表現率**
（`sketch_representation > 0` の割合、全手法横断・母数を列に明記）を結合する。

### 3.4 判定

- **|B_vis \ A| / |B_vis| ≥ 10%、かつその中に表現率の低い要素が含まれる** → Task 2 に進む
- **B_vis \ A がほぼ空** → Task 2 は不要。原因はマスク取得側（`sam_dropped_parts`）か、
  領域として存在しない要素群。Task 3 に直行する

**`attic_window`（house）と `saddle`（bicycle）がどちらの bucket に入るかを個別に報告すること。**
この 2 つは表現率が極端に低い既知の失敗例であり、原因の切り分け（語彙の問題か / SAM の問題か /
領域が無い問題か）に直結する。`sam_dropped` 列も併せて見ること。

**受け入れ基準:** `scores/element_set_diff.csv` と `_summary.csv` が出力される。正規化辞書と同義語
辞書が `configs/` の外部ファイルになっている。`(class, sample_id)` dedupe が実装され、
`reference_visibility` の method 間不一致件数が報告されている。判定結果を文章で報告している。

---

## 4. Task 2：要素リストの和集合

**Task 1 で |B_vis \ A| / |B_vis| ≥ 10% だった場合のみ実施。**

### 4.1 新規フラグ

`ControlSketch/config.py` に追加（既存 default は変更しない）:

```
--element_source {vlm,union,commonsketch}     既定 vlm（= 現行と同一）
--commonsketch_json PATH                      既定 ~/sketch/sea/data/CommonSketch/metadata/commonsense_elements.json
--commonsketch_class NAME                     既定 ""（空なら --object_name を使う）
--element_synonyms_json PATH                  既定 configs/element_synonyms.json
--noun_phrase_rules_json PATH                 既定 configs/noun_phrase_rules.json
--commonsketch_visibility_source PATH         既定 ""（4.5 節。空なら B 全体を使う）
--element_weight_fill FLOAT                   既定 0.0（B 由来要素に与える初期 importance、4.4 節）
```

`element_source != "vlm"` のとき、`semantic_pipeline.prepare_auto_semantic_data` の中で
`enumeration` を作った直後に B 由来のコンポーネントをマージする。**マージ後に SAM に投げる**ので、
`prepare_auto_semantic_data` の SAM 呼び出しより前に差し込む。

`element_source` は `compute_cache_hash` の入力に**必ず含める**（含めないと `vlm` のキャッシュが
`union` に流用される）。`configs/*.json` の内容ハッシュも含めること。

### 4.2 名詞句への変換

`configs/noun_phrase_rules.json` を新規作成する。

```json
{
  "_meta": {"version": 1},
  "defaults": {"prefix_class": true, "number": "singular", "max_words": 4},
  "overrides": {
    "guitar": {"strings": {"prefix_class": false, "number": "plural"}}
  }
}
```

- `prefix_class`: `"house attic window"` にするか `"attic window"` にするか
- `number`: 単数形 / 複数形
- `max_words`: **SAM 3 は短い名詞句しか受け付けない。** 参照表現や長い条件付き指示はモデルカードで
  対象外。変換結果が 4 語を超えたら `ValueError` で落とす（黙って切らない）。

なお `semantic_segmenter.py:373-375` が `object_name` を自動前置する既存挙動があるので、
`prefix_class: true` と二重前置にならないよう、生成した `phrase` に既に class 名が含まれる形にして
から渡すこと（既存コードは `object_name.lower() not in prompt.lower()` で判定するので自然に無害）。

### 4.3 union モードの重複排除

正規化後に A と B_vis で同一とみなされた要素は **必ず 1 回だけ**投げる。同じ要素を `"ear"` と
`"rabbit ear"` で二重に投げると、マスクの OR で w(p) が二重に重み付けされる。**Task 1 で作った
`configs/element_synonyms.json` と正規化コードをそのまま共有する**（`tools/` からも
`ControlSketch/` からも import できるよう、正規化ロジックは新規モジュール
`ControlSketch/element_vocab.py` に置き、`tools/compare_element_sets.py` はそれを import する）。

`source` の決定: A のみ → `"vlm"`、B のみ → `"commonsketch"`、両方 → `"both"`。
名前は **A 側の表記を優先**する（既存キャッシュとの互換のため）。

### 4.4 メタデータの保存

▲元プランとの差分: 元プランのスキーマは `sam3_present: false` でも `sam3_score` を記録することを
求めているが、**現状の実装では不可能**。理由:

- SAM 3 の raw スコアは `sam3_segment_worker.py:66-92` で `{part}__scores` として npz に入っている。
- しかし `SAM3SubprocessSegmenter.segment_parts`（`semantic_segmenter.py:351`）は
  `{part}__masks` だけを読み、スコアを**捨てている**。
- さらに `confidence_threshold`（既定 0.5）は **SAM 3 の `Sam3Processor` 内部で適用**されるので、
  閾値未満の候補はそもそも返ってこない。`num_masks == 0` の部位にはスコアが存在しない。

したがって次の 2 段の改修が必要:

1. `sam3_segment_worker.py` に `--score_floor`（既定 = `--confidence_threshold`）を追加し、
   `Sam3Processor` には低い閾値（`--score_floor`）を渡す。`__meta__` には従来どおり全スコアを入れる。
2. `SAM3SubprocessSegmenter.segment_parts` を `(part_masks, part_scores)` を返す形に拡張する
   （**既存呼び出し側を壊さないため、既定は従来どおり dict のみを返し、
   `return_scores=True` のときだけ tuple を返す**）。`confidence_threshold` による絞り込みを
   親プロセス側に移す。スコアは `max(scores)` と全スコア列の両方を保持する。

保存先: run ディレクトリ直下に `element_metadata.json`（新規）。

```json
{
  "image_id": "elephant_2",
  "class": "elephant",
  "element_source": "union",
  "elements": [
    {
      "element_id": "whiskers",
      "source": "commonsketch",
      "noun_phrase": "rabbit whiskers",
      "sam3_present": false,
      "sam3_score": 0.13,
      "sam3_scores": [0.13, 0.08],
      "mask_index": null,
      "importance": 0.0,
      "reference_visibility": null,
      "matched_via": "unmatched"
    }
  ]
}
```

`mask_index` は `masks.npz` の `mask_%04d` を指す（`mask_path` はキャッシュ構造上存在しない）。
`reference_visibility` は `--commonsketch_visibility_source` を指定したときだけ埋め、
それ以外は `null`。`element_metadata.json` は `ReferenceCache` にも保存し、cache hit 時に復元する。

**`sam3_present: false` でもスコアを必ず記録する。** 後でしきい値を下げる実験をするときに
再実行せずに済む。

### 4.4b 予算への影響のログ

要素が増えると w(p) が非ゼロな面積が広がり、被覆項が予算内で達成不可能な量を要求する方向に進む。
Task 0-a で追加した `edge_w_sum` / `edge_nnz` 列と、`meta.json` の既存 `Q` を条件間で比較する。

**注意（元プランに無い指摘）**: `build_reference` は層の重なりで **max** を取るので、
部位輪郭が前景輪郭（outline, 重み 3.0）と重なる画素では `importance` に関係なく 3.0 になる。
importance の重み付けが効くのは outline から離れた部分だけ。n=16 で `importance` が効いているかを
見るときは、`edge_w` のヒストグラムを `outline` 由来と部位由来に分けて出すこと
（`reference.npz` の `edge_w` と `masks.npz` から算出できる）。B 由来要素の初期 importance は
`--element_weight_fill`（既定 0.0）で与える。0.0 だと Task 1 の分だけ w(p) が増えないので、
E1/E2 では `0.0` と「A の最小 weight」の 2 通りを試して報告する。

### 4.5 B_vis を生成側に渡すことの扱い（元プランへの重要な修正）

元プランは `element_source: union` を「A ∪ B_vis」と定義している。しかし `B_vis` は
**評価器（Qwen2.5-VL）の出力そのもの**であり、生成側で消費すると評価の独立性が完全に失われる
（かつ 50 枚分しか存在しないので新しい画像には適用できない）。

したがって **既定は「A ∪ B」（`reference_visibility` を使わない）とする。**
`B_vis` を使う版は `--commonsketch_visibility_source <detail_json_root>` を明示指定したときのみ
有効になる oracle 条件として分離し、条件 ID を別にする（E1o / E2o）。

- `union` / `commonsketch` = A ∪ B / B（クラス固定リストのみ。画像非依存。実運用可能）
- `union_oracle` / `commonsketch_oracle` = A ∪ B_vis / B_vis（評価器出力を使う上限測定）

報告には「CommonSketch のクラス固定要素リストを生成側の事前情報として使用」と明記する。
oracle 条件はさらに「評価器の可視判定を生成側に渡した上限値であり手法ではない」と明記する。

**受け入れ基準:** 5 条件（`vlm` / `union` / `commonsketch` / `union_oracle` / `commonsketch_oracle`）
が `--element_source` と `--commonsketch_visibility_source` の組で切り替わる。`vlm` で Task 0-c の
回帰テストが通る。`union` で要素の二重投入がないことをユニットテストで確認（`ControlSketch/element_vocab.py`
に対する `tests/test_element_vocab.py`）。`element_metadata.json` が上記スキーマで出力され、
`sam3_present == false` の要素にもスコアが入っている。`element_source` が `compute_cache_hash` に
入っていることをテストで確認。

---

## 5. Task 3：参照の層構成（層 2 の追加）

**Task 0-b の被覆率が低かった（目安 70% 未満）場合に実施。Task 2 とは別コミットにする。**

### 5.0 まず 1.5 節のキャッシュキー修正を入れる（前提）

これをやらないと以下の実験結果はすべて無意味になる。

### 5.1 現状と目標

現在 `w(p)` は**部位マスク境界のみ**（`object_sketching.py:451-476`、重み `3.0 × importance`）。
これを 3 層構成にする。

| 層 | 出所 | 新フラグ | 既定重み |
|---|---|---|---|
| 1a | 要素マスク境界（現行） | `--layer1_weight` | 3.0（現行と同値） |
| 1b | 深度不連続 | `--layer_depth_weight` | **0.0（既定は無効 = 現行と同一）** |
| 2 | TEED の内部エッジ | `--layer2_weight` | **0.0（既定は無効）** |
| 3 | テクスチャ性エッジ | `--layer3_weight` | **0.0（既定は無効）** |

▲元プランとの差分:
- 元プランの層 1 は「要素マスク境界 ∪ 深度不連続」だが、**深度不連続は未実装**。ただし
  `ControlSketch/conditions_controlnet.py:75 create_depth_condition`（MidasDetector）が既にあり、
  各 run は `<output_dir>/depth_condition.png`（前景マスク済み）を保存している
  （`control_sds_loss_file.py:38-45`）。これを流用すれば安く実装できる。既存挙動を変えないため
  **既定重み 0.0 で別層として追加**し、元プランの「層 1 に含める」は採らない（寄与を分離するため）。
- 元プランの「層が重なる画素は max を取る」は **`build_reference` で既に実装済み**（`geo_loss.py:163`
  `np.maximum`）。新規実装は不要。ユニットテストで固定するだけ。
- 元プランの「短連結成分の除去（L_min = 15 px）」も **既に実装済み**
  （`remove_short_components` `geo_loss.py:135`、`--geo_min_component_len` 既定 15、
  `width/224` でスケール）。新規実装は不要。
- 元プランの「非極大抑制と細線化」は `~/sketch/eval/generate_teed_inputs.py:123 thin_edges`
  （`cv2.ximgproc.thinning`, ZHANGSUEN）に完成品がある。**同等のコードを本リポジトリ側に
  `ControlSketch/edge_layers.py` として新規に置く**（eval リポジトリを import 依存にしない）。
  `opencv-contrib-python` が無い環境では明示的に例外を出す（既存実装と同じ方針）。
- `build_reference` の `_layer_edge`（`geo_loss.py:150`）は、**塗りマスクなら輪郭を取り、既に細い
  エッジ地図ならそのまま使う**（erosion で消えるかで判定）。したがって細線化済み TEED 二値地図は
  そのまま `layers` に渡せる。`build_reference` のシグネチャ変更は不要。

### 5.2 実装

- 層の重みを CLI から指定できるようにし、`object_sketching.py:451-476` の層構築を
  `ControlSketch/edge_layers.py:build_layer_stack(args, renderer) -> list[(mask, weight)]` に切り出す。
  `layer2_weight == 0.0 and layer_depth_weight == 0.0 and layer3_weight == 0.0` のときは
  **現行と同一のリストを返す**こと（`3.0 * importance[part]`、部位が無ければ前景マスクのみ 3.0、
  昇順ソート）。ユニットテストで固定する。
- TEED エッジ地図の入手経路:
  - `--layer2_source {file,teed}`（既定 `file`）
  - `file`: `--layer2_edge_dir`（既定 `~/sketch/eval/teed_images`）から `<class>/<sample>.png` を読む
  - `teed`: `--teed_repo`（既定 `~/sketch/TEED`）と `--teed_weights`
    （既定 `<repo>/checkpoints/BIPED/5/5_model.pth`）から自前推論。`ControlSketch/edge_layers.py` に置く
  - どちらでも前景マスクで AND を取り、`args.render_size` にリサイズし、reframe
    （`get_target` の `cut_and_resize` 経路、`object_sketching.py:130-151`）が起きた場合は
    **同じ変換を適用する**。ここを忘れると層 2 が層 1 とずれる。`args.obj_bb` / `args.new_width` /
    `args.new_height` が設定されているかで判定できる。
- 層 2 の後処理は必ず適用する: 二値化（`--layer2_threshold` 既定 0.25）→ 細線化
  （`cv2.ximgproc.thinning`）→ 短連結成分の除去。短成分除去は `build_reference` の
  `remove_short_components` が層合成後に一括でかけるので、**層 2 単独でも先にかける**
  （`--layer2_min_component_len` 既定 15）。孤立した数画素の斑点は距離場に偽の極小を作り、
  ストロークを捕らえて離さない。
- **閾値を n に連動させる。** 細線化後の総長がおよそ `κ · n · L̄` になるよう threshold を選ぶ
  （`L̄` = 想定ストローク長、`--layer2_target_len_per_stroke` 既定は canvas 幅 × 0.15 = 76.8 px、
  `--layer2_kappa` 既定 1.0）。実装は threshold を `[0.05, 0.6]` で二分探索し、細線化後の
  非ゼロ画素数が目標長に最も近いものを採る（`--layer2_adaptive_threshold` 既定 true、
  false なら固定 `--layer2_threshold`）。これをやらないと被覆項が達成不可能な量を要求し続ける。
- ログ: 後処理の**前後**で連結成分数・総画素数・平均成分長を stdout と `meta.json` に出す
  （`meta.json` に `layer2_stats` オブジェクトを追加）。`meta.json` に各層の重みと
  `layer2_threshold_selected` も追加する。

### 5.3 循環について

▲元プランとの差分: 元プランの 5.2「損失に使う参照エッジと評価指標に使う参照エッジを別の出所に」は
本環境では**前提が違う**。評価指標（coverage）はエッジ地図を一切使わず、Qwen2.5-VL の要素判定で
決まる（0.7 節）。TEED を損失に使っても coverage との循環は生じない。

実際に注意すべきは 0.7 節に書いたとおり **Qwen2.5-VL が生成側の部位列挙と評価側の judge の両方に
使われている**点で、これは Task 3 ではなく Task 2 の E1/E2 の解釈の問題（4.5 節で処理済み）。

なお `~/sketch/eval/outputs_eval_teed*` は「TEED 出力そのものをスケッチとみなした baseline」であり、
損失で TEED を使うこととは無関係。混同しないこと。

### 5.4 期待される効果

領域として存在しない要素（`whiskers`, `fur_lines`, ギターの弦、自転車のスポーク）は、
どんな語彙拡張でも SAM 3 からマスクが返らない（Task 1 の `sam_dropped` 列で確認できる）。
この群を救えるのは層 2 だけである。

**受け入れ基準:** 全層重み 0 の既定で Task 0-c の回帰テストが通り、`build_layer_stack` が現行と
同一のリストを返すことをユニットテストで確認。層の重なりが max で解決されていることをユニットテストで
確認。後処理前後の連結成分数と平均成分長が stdout と `meta.json` に出る。キャッシュキーに層構成が
入っており、`layer2_weight` を変えると参照場が作り直されることをテストで確認。

---

## 6. Task 4：初期点の半分割

**Task 2 と Task 3 の評価が終わってから着手する。** この 2 つで埋まらなかった不足に対する
ablation として位置づける。

### 6.1 変更内容

初期ストローク `n` 本を 2 群に分ける。

- **輪郭群** `n − round(n·ρ)` 本: 現行どおりの配置。`pos` + `cov` + SDS
- **内部群** `round(n·ρ)` 本: 物体内部に配置。**SDS + `L_tpl` のみ**（`pos` と `cov` を与えない）

新フラグ: `--interior_ratio`（ρ, 既定 **0.0** = 現行と同一）、
`--interior_placement {saliency,uniform,fps}`（既定 `saliency`）、
`--interior_band_sigma`（既定 4.0 px）、`--tpl_weight`（w0, 既定 0.0）、
`--tpl_hold`、`--tpl_decay`（6.3 節）。

`ρ ∈ {0, 0.25, 0.5, 0.75}` を掃く。`ρ = 0` が現行と同一。

### 6.2 内部群の配置

一様ランダムにしない。`ControlSketch/semantic_init.py` に
`build_interior_initial_points(foreground_mask, layer1_edge_mask, saliency, num_points, ...)` を追加し、
`build_semantic_initial_points` の結果に連結する。

1. 前景マスク内部から、層 1 境界（`reference["edge_mask"]` 相当、または
   `_make_outline_distance_map` `semantic_init.py:247` の距離場）を σ 膨張した帯を除いた領域
2. その領域内で顕著性マップによる重み付けサンプリング。**顕著性は新規に用意しない。**
   `painter_params.py` が既に持っている `self.attention_map`（`set_attention_map` `:280`、
   Diffusion attention。`--object_name` が空なら CLIP attention）を使う。
   `set_attention_threshold_map` `:491-492` と同じく `attn**2 * mask` を使うこと
3. 点同士が近すぎないよう最遠点サンプリング（FPS）で間引く

**群ラベルの扱い**: `renderer.semantic_stroke_parts` は 1 ストローク 1 部位名の並列リストで、
`save_semantic_part_svg`（`painter_params.py:151`）と `SemanticStrokeAnalyzer`
（`semantic_stroke_analysis.py`）が参照する。内部群には疑似部位名 `"interior"` を割り当てる。
ただし `SemanticStrokeAnalyzer` は `part_contours` に対応する輪郭を要求するので、
**`interior` を持つストロークは analyzer の入力から除外する**（`object_sketching.py:503-517` の
構築時にフィルタする）。`semantic_colors.py` にも `interior` 用の色を追加する
（`tests/test_semantic_colors.py` が既にあるので合わせて更新）。

### 6.3 template loss（必須）

**内部群には拘束が何もないため、SDS の勾配で輪郭側に移動して重複する可能性が高い。**
これを防ぐため、内部群にのみ template loss をかける。

▲元プランとの差分: **新しい損失項を足す必要はない。** `GeoLoss` の `anc` 項が既に
`(P - P_init).square().mean()` を計算しており（`geo_loss.py:307-309`）、重みは
`w_anchor * exp(-max(progress - t_hold, 0) / t_decay)`（`:320-323`）で減衰する。
必要なのは **これを群ごとに適用できるようにすること**。

元プランの `w_tpl(t) = w0 · exp(−max(t − t0, 0) / 500)`、`t0 = 1500`、`T = 2000` は、
本コードの正規化 progress 表現に直すと:

```
t_hold = t0 / T   = 1500 / 2000 = 0.75
t_decay = 500 / T =  500 / 2000 = 0.25
```

実装:
- `GeoLoss.__init__` の `t_hold=0.3` / `t_decay=0.1` は**現在 CLI に露出していない**
  （`geo_loss.py:226-227`、`object_sketching.py:481-495` は渡していない）。
  `--geo_anchor_hold` / `--geo_anchor_decay` を追加し、既定を現行値 0.3 / 0.1 にする（挙動不変）。
- `GeoLoss.forward` に `surface_mask: torch.BoolTensor[n]` を追加する（既定 `None` = 全ストローク）。
  - `pos` と `cov` は **surface 群のストロークだけ**で計算する。`pos` は総弧長で正規化しているので
    （`geo_loss.py:293-296`）、内部群を単に除くと正規化分母が変わる。**surface 群の総弧長で
    正規化する**こと。`cov` は `point_to_segments_dist(points, V)` の `V` を surface 群に限る。
  - `anc` は `--geo_anchor_weight` で全ストロークに、`tpl` は `--tpl_weight` で内部群のみに、
    別々のスケジュールでかける。`logs` に `tpl` と `w_tpl` を追加する
    （`GRAD_LOG_FIELDS` と `loss_history.csv` の `fieldnames` にも追加。既存列は保持）。
  - `surface_mask=None` かつ `--tpl_weight 0` のとき、`total` と `logs` が変更前と**完全一致**する
    ことをユニットテストで固定する。
- 既定値は `w0 = 10`（`w_surf = 1` に対する比）、`t0 = 1500` 相当。ただし**これは別タスク
  （グリフのベクトル化）での値なので、そのまま使えるとは限らない**。`w0 ∈ {0, 1, 10}` を掃くこと。
  `w0 = 0` が「SDS のみ」の素の提案。
- 本番の geo 重みは `--geo_pos_weight 0.1 --geo_cov_weight 0.1`（`run_geo_sdxl_shard.sh`）で
  1.0 ではない。`w0` は **`geo_pos_weight` に対する比**で解釈し、掃引値は `w0 × 0.1` = {0, 0.1, 1.0}
  を実際に渡す。この換算を `meta.json` に記録すること。

### 6.4 測定

Task 0-a の群別ログが必須になる。以下を必ず確認する。

- 内部群の平均変位が輪郭群と比べて何倍か（`disp_interior` / `disp_surface`）
- 最適化終了時点で、内部群のストロークのうち何本が層 1 境界から σ 以内に移動したか
  （= 内部に留まらなかった本数）。`meta.json` に `interior_escaped` / `interior_total` を追加し、
  終了時に stdout にも出す

**後者が半数を超えるなら、この設計は機能していない。** 報告に明記すること。

### 6.5 評価上の注意

**内部群を足すと Pσ は定義上必ず下がる。** Pσ は「描いた線のうち参照輪郭から σ 以内にある割合」
なので、輪郭を狙わない線を足せば下がる。`losses/geo_loss.contour_prf`（`:337`）が
precision / recall / f を返し、`grad_log.csv` に 100 反復ごとに入っている（`object_sketching.py:740-742`,
σ = 4.0 固定）。σ を可変にする必要があるので、`contour_prf` の呼び出しを σ ∈ {1, 2, 4, 8} の
ループにして列名を `precision_s1` … に拡張する（既存 `precision`/`recall`/`f` 列は σ=4 の別名として残す）。

coverage / recognition_score / Pσ / Rσ / Fσ を分けて報告し、**Fσ 単独で判定しない。**

ρ の最適値は n に依存するはずである（n=16 で ρ=0.5 なら輪郭群が 8 本になり閉輪郭が作れなくなる
可能性がある）。**ρ × n の 2 次元で報告する。**

**受け入れ基準:** `--interior_ratio 0 --tpl_weight 0` で Task 0-c の回帰テストが通る。
群別の変位と `interior_escaped` / `interior_total` がログに出る。`ρ × n × w0` の掃引が 1 コマンドで
走る（7.3 節）。`GeoLoss.forward` の後方互換をユニットテストで固定。

---

## 7. 実験条件と出力形式

### 7.1 条件表

| ID | element_source | visibility_source | layer2_weight | layer_depth_weight | ρ | w0 | 目的 |
|---|---|---|---|---|---|---|---|
| E0 | vlm | – | 0.0 | 0.0 | 0 | 0 | 現行ベースライン |
| E1 | union | – | 0.0 | 0.0 | 0 | 0 | 要素リスト和集合（クラス固定リスト） |
| E2 | commonsketch | – | 0.0 | 0.0 | 0 | 0 | Qwen 列挙が何を足しているか |
| E1o | union | detail JSON | 0.0 | 0.0 | 0 | 0 | oracle 上限（評価器出力を使用） |
| E2o | commonsketch | detail JSON | 0.0 | 0.0 | 0 | 0 | oracle 上限 |
| E3 | vlm | – | 1.0 | 0.0 | 0 | 0 | 層 2 単独の効果 |
| E3d | vlm | – | 0.0 | 1.0 | 0 | 0 | 深度層単独の効果 |
| E4 | union | – | 1.0 | 0.0 | 0 | 0 | Task 2 + Task 3 |
| E5 | union | – | 1.0 | 0.0 | 0.25/0.5/0.75 | 0/0.1/1.0 | 半分割の掃引 |

すべて `n ∈ {16, 24, 32}`。**seed は E0–E4 を `{0, 1, 2}` の 3 シード**、E5 は掃引が
3(ρ) × 3(w0) × 3(n) × 3(seed) × 50 枚 = 4,050 run になるので、
**まず seed 0 のみ・代表 10 枚（各クラス 1 枚）で掃引**し、有望な (ρ, w0) だけ全 50 枚 × 3 シードに
広げる。全数実行の前に必ず一度報告して指示を仰ぐこと。

▲元プランとの差分: 元プランは「すべて 3 シード」としているが、E5 の全数は GPU 予算に見合わない。
既存 150 run（E0 相当・seed 0）は再利用してよい（`element_source` をキャッシュキーに入れると
ハッシュが変わるので、E0 だけは `--element_source vlm` で既存キャッシュを引けるよう
**`element_source == "vlm"` のときはハッシュ入力に含めない**特例を入れる。これを
`tests/test_element_vocab.py` で固定する）。

### 7.2 報告する指標

**coverage 単独で比較しないこと。** E1 / E2 / E1o / E2o は評価側の要素リストを生成側に渡している
ので、coverage が上がるのは当然である。以下を必ず併記する。

- coverage、recognition_score、final_score、semantic_density（評価側 `scores.csv` の既存列）
- Pσ、Rσ、Fσ（σ ∈ {1, 2, 4, 8}）— `contour_prf`（6.5 節で σ 可変化）
- DreamSIM — `image_similarity_metrics.py` / `compute_controlsketch_perceptual_scores.py`（既存）
- 連結成分数、総ストローク長、閉輪郭の数 — `compute_bezier_discontinuity.py`（既存、
  `disconnected_stroke_ratio` を計算している）を再利用・必要なら列を追加

E1 / E2 については、報告に「CommonSketch のクラス固定要素リストを生成側の事前情報として使用」と
明記する。E1o / E2o には「評価器の可視判定を生成側に渡した上限測定であり手法ではない」と明記する。

### 7.3 出力レイアウト

▲元プランとの差分: 元プランの `outputs/{condition_id}/{image_id}/{seed}/` は既存レイアウトと合わない。
既存は `config.py:236-252` が決めており:

```
<--output_dir>/<target のファイル名>/<--wandb_name>/
    final_svg.svg  final_sketch.png  input.png  mask.png  depth_condition.png
    grad_log.csv  loss_history.csv  loss_curve.png  meta.json
    svg_logs/  jpg_logs/  svg_to_png/  semantic_debug/  semantic_sdt_debug/
```

**`--seed` はパスに入らない**ので、多シード実行は同じディレクトリを上書きする。
新しいスイープスクリプトでは `--wandb_name "${sample}_${strokes}_s${seed}_strokes"` の形で
seed を run 名に含めること（`--wandb_name` は自由文字列なので config 変更は不要）。

条件は `--output_dir` で分ける:

```
ControlSketch/output_sketches/outputs_elem/<condition_id>/<class>/<sample>/<sample>_<n>_s<seed>_strokes/
ControlSketch/output_sketches/outputs_elem/<condition_id>/cache/            # 条件ごとに独立
```

`element_metadata.json` は run ディレクトリ直下（4.4 節）。
条件横断の集計 CSV は `scores/` に出す（`scores/element_experiments.csv` など）。

**キャッシュディレクトリを条件間で共有しない。** `element_source` がハッシュに入るので理論上は
衝突しないが、E0 の既存キャッシュ再利用（7.1 節の特例）以外では条件ごとに分けるのが安全。

### 7.4 スイープスクリプト

`ControlSketch/run_element_sweep.sh` を新規作成する。`run_geo_sdxl_shard.sh` の作りに倣うこと:

- 引数 `SHARD_INDEX GPU_ID`、`shard_count` は環境変数で可変
- 環境変数: `CONDITION`（E0..E5）、`SEEDS`（既定 `0`）、`STROKES`（既定 `16 24 32`）、
  `RHOS`、`W0S`、`SAMPLES_DIR`、`OUTPUT_DIR`、`CONTROL_SKETCH_PYTHON`、`SAM3_PYTHON`、`DRY_RUN`
- `final_svg.svg` が既に存在する run は SKIP（既存スクリプトと同じ）
- `DRY_RUN=1` で実行予定の run 一覧だけ出す。**全数実行の前に必ず `DRY_RUN=1` の件数を報告する**
- 条件 ID → フラグの対応は 7.1 の表をスクリプト内の `case` で表現し、表とスクリプトの
  二重管理にならないよう表側をコメントで参照する

**元プランへの補足**: `run_geo_sdxl_shard.sh` が実際に使っている geo 設定は
`--geo_anchor_weight 0 --geo_hold 0.3 --geo_pos_weight 0.1 --geo_cov_weight 0.1 --geo_decay 0.3`
であり、`config.py` の既定（`anchor 10.0 / hold 0.5 / pos 1.0 / cov 1.0 / decay 0.2`）とは違う。
**ベースライン E0 は `run_geo_sdxl_shard.sh` と同じフラグにする**こと（既存 150 run と比較可能に
するため）。config.py の既定値は変更しない。

---

## 8. 進め方とコミット分割

```
1.5 キャッシュキー修正 ──┐
Task 0-a (ログ拡張) ─────┤
Task 0-c (回帰テスト) ───┼─→ Task 1 (B_vis\A 実測) ─→ [判定] ─→ Task 2 (和集合)
                          └─→ Task 0-b (被覆率)     ─→ [判定] ─→ Task 3 (層2/深度層)
                                                                      ↓
                                                          E1〜E4 の評価 → 報告
                                                                      ↓
                                                                Task 4 (半分割)
```

**Task 1 と Task 0-b の結果を報告した時点で一度止まること。** この 2 つの数字によって
Task 2 と Task 3 のどちらが主戦場かが決まる。両方とも不発なら、原因は別の場所にあるので設計を見直す。

コミット分割（各コミットで `unittest` を通す。履歴は日本語の短い単一目的の件名 — AGENTS.md）:

1. `参照場キャッシュキーに幾何パラメータを追加`（1.5 節）
2. `勾配ログに群別変位と項別勾配ノルムを追加`（Task 0-a）
3. `既定値と参照場構築の回帰テストを追加`（Task 0-c (1)(2)）
4. `参照エッジ被覆率の測定スクリプトを追加`（Task 0-b）
5. `要素集合の差分測定スクリプトを追加`（Task 1）
6. **← ここで停止・報告 →**
7. `要素リストの和集合を選択可能にする`（Task 2）
8. `参照場に TEED 層と深度層を追加`（Task 3）
9. `初期点を輪郭群と内部群に分割`（Task 4）

**Task 2 と Task 3 を同じコミットに混ぜないこと。** 同時に入れると寄与が分離できない。

### 8.1 各 Task の報告に必ず含めること

- 実行した検証コマンドと結果（`unittest` の出力、生成された CSV の行数、判定に使った数値）
- 既定設定での挙動が変わっていないことの根拠（回帰テストの結果、または `grad_log.csv` の差分）
- 元プランや本プランの前提と実際が食い違った点（**勝手に直さず報告する**）
- 新設したフラグの一覧と既定値

### 8.2 やらないこと

- `~/sketch/eval` / `~/sketch/sea` / `~/sketch/TEED` への書き込み
- `ControlSketch/config.py` の既存 `default=` の変更
- `losses/geo_loss.py` の既存関数シグネチャの破壊的変更（引数追加は既定値付きで可）
- CLIP 損失の追加、および既存 CLIP 経路（`clip_attn` / `annotate_clip_score`）の削除
- `.gitignore` されている生成物（`output_sketches/`, `output_geo/`, `*.pt`, `SDXL_samples`,
  `controlsketch_var_data`, `preview`）のコミット
- `--rebuild_reference` を参照場の作り直しに流用すること（VLM/SAM が再実行され不変条件 4 に反する）
