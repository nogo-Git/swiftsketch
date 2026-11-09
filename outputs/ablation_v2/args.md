# 各条件の実行引数（V2 との差）

V2（main_v2、house/house_15、cwd = ControlSketch）：

```
/mnt/cggfs01disk/takei/miniconda3/envs/mysketch_env/bin/python object_sketching_table_v2.py --zero_order interior --target /home/takei/sketch/swiftsketch/SDXL_samples/house/house_15.npz --output_dir /home/takei/sketch/swiftsketch/outputs/main_v2/runs/V2_n16_s0/house --wandb_name house_15_16_strokes_V2_n16_s0 --num_strokes 16 --seed 0 --object_name house --save_svg_in_dict 0 --annotate_clip_score 0 --init_placement semantic --semantic_parts auto --semantic_segmenter sam3 --sam3_python /mnt/cggfs01disk/takei/miniconda3/envs/sam3_env/bin/python --sam3_confidence_threshold 0.3 --semantic_fallback error --geo_anchor_weight 0 --geo_hold 0.2 --element_candidates commonsketch --candidate_filter all --use_caption false --element_source all --weight_source table --instance_floor per_element --outline_budget_ratio 0.5 --union_area_check true --duplicate_mask_iou 0.9 --commonsketch_elements_path /home/takei/sketch/sea/data/CommonSketch/metadata/commonsense_elements.json --cache_dir /home/takei/sketch/swiftsketch/outputs/main_v2/runs/_semantic_cache
```

## 実験 1：InitOnlyV2_n16_s0

V2 との差（出力先の /home/takei/sketch/swiftsketch/outputs/main_v2/runs → /home/takei/sketch/swiftsketch/outputs/ablation_v2/runs と run 名の置き換えを戻した後）：末尾の `--geo_pos_weight 0 --geo_cov_weight 0 --geo_tan_weight 0` のみ — 50 枚すべてで 確認済み

```
/mnt/cggfs01disk/takei/miniconda3/envs/mysketch_env/bin/python object_sketching_table_v2.py --zero_order interior --target /home/takei/sketch/swiftsketch/SDXL_samples/house/house_15.npz --output_dir /home/takei/sketch/swiftsketch/outputs/ablation_v2/runs/InitOnlyV2_n16_s0/house --wandb_name house_15_16_strokes_InitOnlyV2_n16_s0 --num_strokes 16 --seed 0 --object_name house --save_svg_in_dict 0 --annotate_clip_score 0 --init_placement semantic --semantic_parts auto --semantic_segmenter sam3 --sam3_python /mnt/cggfs01disk/takei/miniconda3/envs/sam3_env/bin/python --sam3_confidence_threshold 0.3 --semantic_fallback error --geo_anchor_weight 0 --geo_hold 0.2 --element_candidates commonsketch --candidate_filter all --use_caption false --element_source all --weight_source table --instance_floor per_element --outline_budget_ratio 0.5 --union_area_check true --duplicate_mask_iou 0.9 --commonsketch_elements_path /home/takei/sketch/sea/data/CommonSketch/metadata/commonsense_elements.json --cache_dir /home/takei/sketch/swiftsketch/outputs/ablation_v2/runs/_semantic_cache --geo_pos_weight 0 --geo_cov_weight 0 --geo_tan_weight 0
```

## 実験 2：NoSDSV2_n16_s0

V2 との差（出力先の /home/takei/sketch/swiftsketch/outputs/main_v2/runs → /home/takei/sketch/swiftsketch/outputs/ablation_v2/runs と run 名の置き換えを戻した後）：末尾の `--sds_loss_weight 0` のみ — 50 枚すべてで 確認済み

```
/mnt/cggfs01disk/takei/miniconda3/envs/mysketch_env/bin/python object_sketching_table_v2.py --zero_order interior --target /home/takei/sketch/swiftsketch/SDXL_samples/house/house_15.npz --output_dir /home/takei/sketch/swiftsketch/outputs/ablation_v2/runs/NoSDSV2_n16_s0/house --wandb_name house_15_16_strokes_NoSDSV2_n16_s0 --num_strokes 16 --seed 0 --object_name house --save_svg_in_dict 0 --annotate_clip_score 0 --init_placement semantic --semantic_parts auto --semantic_segmenter sam3 --sam3_python /mnt/cggfs01disk/takei/miniconda3/envs/sam3_env/bin/python --sam3_confidence_threshold 0.3 --semantic_fallback error --geo_anchor_weight 0 --geo_hold 0.2 --element_candidates commonsketch --candidate_filter all --use_caption false --element_source all --weight_source table --instance_floor per_element --outline_budget_ratio 0.5 --union_area_check true --duplicate_mask_iou 0.9 --commonsketch_elements_path /home/takei/sketch/sea/data/CommonSketch/metadata/commonsense_elements.json --cache_dir /home/takei/sketch/swiftsketch/outputs/ablation_v2/runs/_semantic_cache --sds_loss_weight 0
```

## 実験 2：PosOnlyV2_n16_s0

V2 との差（出力先の /home/takei/sketch/swiftsketch/outputs/main_v2/runs → /home/takei/sketch/swiftsketch/outputs/ablation_v2/runs と run 名の置き換えを戻した後）：末尾の `--geo_cov_weight 0` のみ — 50 枚すべてで 確認済み

```
/mnt/cggfs01disk/takei/miniconda3/envs/mysketch_env/bin/python object_sketching_table_v2.py --zero_order interior --target /home/takei/sketch/swiftsketch/SDXL_samples/house/house_15.npz --output_dir /home/takei/sketch/swiftsketch/outputs/ablation_v2/runs/PosOnlyV2_n16_s0/house --wandb_name house_15_16_strokes_PosOnlyV2_n16_s0 --num_strokes 16 --seed 0 --object_name house --save_svg_in_dict 0 --annotate_clip_score 0 --init_placement semantic --semantic_parts auto --semantic_segmenter sam3 --sam3_python /mnt/cggfs01disk/takei/miniconda3/envs/sam3_env/bin/python --sam3_confidence_threshold 0.3 --semantic_fallback error --geo_anchor_weight 0 --geo_hold 0.2 --element_candidates commonsketch --candidate_filter all --use_caption false --element_source all --weight_source table --instance_floor per_element --outline_budget_ratio 0.5 --union_area_check true --duplicate_mask_iou 0.9 --commonsketch_elements_path /home/takei/sketch/sea/data/CommonSketch/metadata/commonsense_elements.json --cache_dir /home/takei/sketch/swiftsketch/outputs/ablation_v2/runs/_semantic_cache --geo_cov_weight 0
```

## 実験 2：CovOnlyV2_n16_s0

V2 との差（出力先の /home/takei/sketch/swiftsketch/outputs/main_v2/runs → /home/takei/sketch/swiftsketch/outputs/ablation_v2/runs と run 名の置き換えを戻した後）：末尾の `--geo_pos_weight 0` のみ — 50 枚すべてで 確認済み

```
/mnt/cggfs01disk/takei/miniconda3/envs/mysketch_env/bin/python object_sketching_table_v2.py --zero_order interior --target /home/takei/sketch/swiftsketch/SDXL_samples/house/house_15.npz --output_dir /home/takei/sketch/swiftsketch/outputs/ablation_v2/runs/CovOnlyV2_n16_s0/house --wandb_name house_15_16_strokes_CovOnlyV2_n16_s0 --num_strokes 16 --seed 0 --object_name house --save_svg_in_dict 0 --annotate_clip_score 0 --init_placement semantic --semantic_parts auto --semantic_segmenter sam3 --sam3_python /mnt/cggfs01disk/takei/miniconda3/envs/sam3_env/bin/python --sam3_confidence_threshold 0.3 --semantic_fallback error --geo_anchor_weight 0 --geo_hold 0.2 --element_candidates commonsketch --candidate_filter all --use_caption false --element_source all --weight_source table --instance_floor per_element --outline_budget_ratio 0.5 --union_area_check true --duplicate_mask_iou 0.9 --commonsketch_elements_path /home/takei/sketch/sea/data/CommonSketch/metadata/commonsense_elements.json --cache_dir /home/takei/sketch/swiftsketch/outputs/ablation_v2/runs/_semantic_cache --geo_pos_weight 0
```

コード：/home/takei/sketch/swiftsketch/outputs/ablation_v2/code（git HEAD 4416d64b53f2edfb9d174bdfc00b541978059455 の ControlSketch・losses・configs）。cwd はその ControlSketch。v2 のラッパーが既定で足す --element_weight_root と mask_verification.json はコピーの configs/element_weights_v2 を指す（2 反復の試し実行で config.npy を V2 と比べ、違いはこの 2 つのパス・出力先・キャッシュ・切った重みだけ）。
