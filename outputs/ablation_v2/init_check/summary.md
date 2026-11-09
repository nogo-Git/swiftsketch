# 初期配置の一致（最適化の前の制御点）

GPU：npalgpu02 GPU-83066028-775f-4110-fdfe-c205d9b6b955（NVIDIA RTX A6000）。--num_iter 2 で実行し、最初の更新の前の制御点を保存。

| 画像 | V2 と初期配置のみの制御点 | V2 の svg_iter0 と main_v2 の一致 | main_v2 の GPU |
|---|---|---|---|
| house/house_15 | 一致 | 不一致 | NVIDIA RTX 6000 Ada Generation |
| airplane/airplane_0 | 一致 | 不一致 | NVIDIA RTX A4000 |
| bicycle/bicycle_1 | 一致 | 一致 | NVIDIA RTX A6000 |
| elephant/elephant_0 | 一致 | 一致 | NVIDIA RTX A6000 |
| fish/fish_10 | 一致 | 一致 | NVIDIA RTX A6000 |
| flower/flower_0 | 一致 | 一致 | NVIDIA RTX A6000 |
| guitar/guitar_0 | 一致 | 不一致 | NVIDIA RTX A6000 |
| horse/horse_10 | 一致 | 一致 | NVIDIA RTX A6000 |
| rabbit/rabbit_0 | 一致 | 不一致 | NVIDIA RTX A4000 |
| teapot/teapot_0 | 一致 | 不一致 | NVIDIA RTX A6000 |
