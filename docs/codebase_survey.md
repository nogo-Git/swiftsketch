# 要素取りこぼし調査：コードベース確認

確認日: 2026-09-08。実装前 `a50ca7d`、ブランチ `exp-controlsketch-cov`。
`implementation_plan_element_recovery.md` §0.7 の既知項目をコードと実データで検証した。

| # | 調査項目 | 検証結果・参照先 |
|---|---|---|
| 1 | A の列挙 | `ControlSketch/semantic_part_enumerator.py` の `_build_prompt` と `enumerate_semantic_parts`。`painter_params.py:set_attention_threshold_map` から、semantic/auto のとき `semantic_pipeline.prepare_auto_semantic_data` を呼ぶ。cache hit は列挙とSAMをスキップ。GPU実行でも hit を確認。 |
| 2 | A → SAM名詞句 | `SemanticComponent.phrase`、`_clean_phrase`。`semantic_segmenter.py` のSAM3経路は object_name が句に含まれなければ前置。raw scoresは現状親プロセスで保持しない。今回変更なし。 |
| 3 | B / 可視性 | `~/sketch/sea/data/CommonSketch/metadata/commonsense_elements.json` と `~/sketch/eval/outputs_eval_20260825` を読み取り。生成側には元データを複製せず、正規化規則と集計結果のみ保存。 |
| 4 | w(p) | ルートの `losses/geo_loss.py:build_reference` が層ごとに `np.maximum`。`object_sketching.py:main` は部位マスク × `3.0 * importance`、部位なしなら前景 × 3.0、重み昇順。renderer の部位辞書には通常 outline も含む。今回は層の意味を変更せず、構築をキャッシュ判定より前に移動。 |
| 5 | TEED | 生成側の既存損失にはなし。評価側 `generate_teed_inputs.py` に推論・正規化・細線化がある。既存画像は256×256の黒線・白背景、元画像はSDXL_normalの1024×1024 input.png。測定では反転・リサイズ・保存済みreframeを適用。Task 3 の損失層追加は未着手。 |
| 6 | 初期配置 | `painter_params.py:set_attention_threshold_map` → `semantic_init.build_semantic_initial_points`。輪郭ベース、outline/部位/インスタンスの階層配分。K-Meansはkmeansモード。内部群は未実装。 |
| 7 | 最適化 | `object_sketching.py:main`、`PainterOptimizer` は Adam、lr 0.8、betas (0.9, 0.9)、eps 1e-6。lr_scheduler は引数のみ。ループは `range(num_iter + 1)`。今回ループ回数・最適化パラメータは変更しない。 |
| 8 | 評価入口 | `~/sketch/eval/element_evaluator/scripts/evaluate_directory.py`、`configs/default.yaml`。judge は Qwen2.5-VL-7B-Instruct、recognition は openai/clip-vit-large-patch14。評価側には書き込んでいない。 |
| 9 | 設定形式 | argparseとシェル引数。今回 `build_parser()` を切り出し、従来95引数の既定値を固定。新規 `configs/` は生成CLI設定の置換ではなく語彙規則用JSON。 |
| 10 | 乱数 | `config.set_seed` はPython / NumPy / torch / CUDA / PYTHONHASHSEED / cudnn.benchmark=False。cudnn.deterministic は設定しない。新しい勾配プローブは既存CPU/CUDA/NumPy/Python RNG保存復元ブロック内。 |

損失は現行geo経路でSDS + GeoLoss。CLIP由来の損失を追加していない。
既存のCLIP attention（`attn_model=clip`、またはobject_name空文字）と
`annotate_clip_score` の事後注記は保持した。
生成側列挙と評価judgeが同じQwenモデルであるため、Task 2の解釈では語彙の循環を区別する必要がある。

参照場のキャッシュキーには元々幾何パラメータが含まれていなかった。
今回、VLM/SAMのハッシュを維持したまま、幾何設定・キャンバスサイズ・層種別/重み/
実マスク内容のハッシュから24桁の `reference_key` を作る。
`reference_<key>.npz` を使い、レガシー `reference.npz` は削除せず再構築する。
幾何場だけを更新する新規フラグは `--rebuild_geo_reference`（既定false）。

データ確認では50画像・150 run・50 semantic cacheが存在した。
可視性detailは444件を50画像に重複排除し、不一致は0件。
全35出力ルートの表現率を持つJSONは2,584件だった。
最初のディレクトリ名 `details` に限定した探索では1,894件しか見つからず、
実装は配置名によらずJSONスキーマで抽出するようにした。
プランの2,614件との差は報告し、既存データを補完・変更していない。

GPUのデバイス番号列挙に故障GPUの影響があったため、検証は使用可能GPUのUUIDで指定した。
ffmpegはmysketch_env/binに存在し、同ディレクトリをPATHに含めれば実行できる。
