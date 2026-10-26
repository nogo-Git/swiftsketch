# 0 本になる要素：表の順（table）・輪郭の長さ順（length、案 A）・比の順（interior、案 C）— eval_draft_ef

| class | n | 画像 | K の平均 | 0 本の要素（合計） | 変わる画像 length | 移る本数 length | 変わる画像 interior | 移る本数 interior |
|---|---|---|---|---|---|---|---|---|
| elephant | 16 | 5 | 9.20 | 6 | 4 | 6 | 4 | 6 |
| elephant | 32 | 5 | 9.20 | 0 | 0 | 0 | 0 | 0 |
| fish | 16 | 5 | 8.40 | 2 | 2 | 2 | 2 | 2 |
| fish | 32 | 5 | 8.40 | 0 | 0 | 0 | 0 | 0 |
| 全体 | 16 | 10 | 8.80 | 8 | 6 | 8 | 6 | 8 |
| 全体 | 32 | 10 | 8.80 | 0 | 0 | 0 | 0 | 0 |

## 0 本になった要素（要素：画像の数）

| class | n | table | length | interior |
|---|---|---|---|---|
| elephant | 16 | mouth: 3, belly: 3 | toes: 3, eye: 2, tusks: 1 | toes: 3, legs: 2, trunk: 1 |
| fish | 16 | mouth: 2 | tail_fin: 1, eyes: 1 | tail_fin: 2 |

## 比（外形から 4 px 以内を除いた後の輪郭 ÷ 除く前の輪郭）の平均、n = 16

K に残った画像だけの平均。括弧は K に残った画像の数。

| class | 要素（比の平均、画像の数） |
|---|---|
| elephant | eye 0.98（5）, tusks 0.76（5）, trunk 0.66（5）, belly 0.65（3）, mouth 0.60（3）, body 0.56（5）, ears 0.56（5）, legs 0.39（5）, head 0.39（5）, toes 0.32（5） |
| fish | eyes 0.94（5）, body 0.78（5）, mouth 0.61（5）, head 0.48（5）, anal_fin 0.41（3）, dorsal_fin 0.34（5）, pectoral_fins 0.27（4）, pelvic_fins 0.26（5）, tail_fin 0.13（5） |
