# 主表の測り直し（v2 の表、評価画像 50 枚）

## 主表（乱数 3 つの平均 ± 標本標準偏差（ddof=1）、丸めは最後に 1 回）

| n | 指標 | ControlSketch | D0b | 新しい手法（V2） | V2 − D0b（p） | V2 − ControlSketch（p） |
|---|---|---|---|---|---|---|
| 16 | F4 | 0.451 ± 0.002 | 0.596 ± 0.003 | 0.598 ± 0.002 | +0.002（0.33） | +0.147（1.8e-15） |
| 16 | P4 | 0.875 ± 0.004 | 0.926 ± 0.001 | 0.921 ± 0.001 | -0.005（0.021） | +0.046（5.7e-06） |
| 16 | R4 | 0.313 ± 0.002 | 0.450 ± 0.003 | 0.454 ± 0.002 | +0.003（0.13） | +0.140（1.8e-15） |
| 16 | Recognition | 0.740 ± 0.019 | 0.793 ± 0.027 | 0.779 ± 0.022 | -0.014（0.8） | +0.038（0.054） |
| 16 | DreamSIM | 0.607 ± 0.003 | 0.610 ± 0.003 | 0.613 ± 0.001 | +0.004（0.51） | +0.007（0.61） |
| 16 | MS-SSIM | 0.545 ± 0.008 | 0.616 ± 0.005 | 0.605 ± 0.004 | -0.012（0.0006） | +0.059（3.3e-07） |
| 16 | skel_px | 1942.3 ± 17.7 | 2653.1 ± 26.0 | 2707.9 ± 22.5 | +54.8（0.00051） | +765.6（5.9e-14） |
| 16 | R_out | 0.388 ± 0.008 | 0.795 ± 0.009 | 0.792 ± 0.009 | -0.003（0.55） | +0.404（1.8e-15） |
| 16 | R_elem | 0.419 ± 0.004 | 0.643 ± 0.022 | 0.650 ± 0.003 | +0.007（0.69） | +0.231（2.5e-14） |
| 24 | F4 | 0.533 ± 0.008 | 0.632 ± 0.003 | 0.640 ± 0.002 | +0.007（0.0013） | +0.107（5.3e-15） |
| 24 | P4 | 0.881 ± 0.006 | 0.935 ± 0.002 | 0.934 ± 0.001 | -0.001（0.48） | +0.053（1.5e-11） |
| 24 | R4 | 0.393 ± 0.008 | 0.490 ± 0.005 | 0.498 ± 0.004 | +0.008（0.0015） | +0.105（1.8e-14） |
| 24 | Recognition | 0.857 ± 0.005 | 0.868 ± 0.011 | 0.870 ± 0.006 | +0.003（0.98） | +0.014（0.0074） |
| 24 | DreamSIM | 0.556 ± 0.003 | 0.567 ± 0.004 | 0.566 ± 0.006 | -0.001（0.48） | +0.010（0.04） |
| 24 | MS-SSIM | 0.589 ± 0.005 | 0.634 ± 0.002 | 0.626 ± 0.004 | -0.007（0.0043） | +0.037（0.0026） |
| 24 | skel_px | 2521.6 ± 39.3 | 2881.7 ± 17.8 | 2933.2 ± 6.9 | +51.5（0.024） | +411.6（3e-06） |
| 24 | R_out | 0.493 ± 0.018 | 0.851 ± 0.006 | 0.851 ± 0.009 | +0.000（0.78） | +0.358（1.8e-15） |
| 24 | R_elem | 0.505 ± 0.006 | 0.712 ± 0.009 | 0.735 ± 0.013 | +0.023（0.0016） | +0.230（1.8e-15） |
| 32 | F4 | 0.584 ± 0.002 | 0.653 ± 0.003 | 0.658 ± 0.001 | +0.005（0.3） | +0.073（3.9e-10） |
| 32 | P4 | 0.873 ± 0.008 | 0.938 ± 0.003 | 0.933 ± 0.000 | -0.005（0.00067） | +0.060（3.7e-13） |
| 32 | R4 | 0.449 ± 0.001 | 0.513 ± 0.003 | 0.519 ± 0.001 | +0.007（0.093） | +0.070（6.9e-09） |
| 32 | Recognition | 0.873 ± 0.017 | 0.896 ± 0.006 | 0.882 ± 0.004 | -0.014（0.15） | +0.010（0.18） |
| 32 | DreamSIM | 0.533 ± 0.003 | 0.548 ± 0.003 | 0.549 ± 0.002 | +0.000（0.99） | +0.016（0.0004） |
| 32 | MS-SSIM | 0.607 ± 0.002 | 0.638 ± 0.001 | 0.637 ± 0.003 | -0.001（0.97） | +0.030（0.041） |
| 32 | skel_px | 3012.5 ± 41.6 | 3040.2 ± 5.1 | 3126.1 ± 21.3 | +85.9（0.00035） | +113.6（0.55） |
| 32 | R_out | 0.544 ± 0.010 | 0.866 ± 0.011 | 0.868 ± 0.008 | +0.002（0.72） | +0.324（1.8e-15） |
| 32 | R_elem | 0.577 ± 0.016 | 0.739 ± 0.003 | 0.771 ± 0.005 | +0.032（0.00063） | +0.194（1.2e-13） |

- ControlSketch と D0b は、A5000 / A4000 で実行したもの（新しい手法は合格した 16 台、RTX 6000 Ada・A6000・A5000・A4000）。
- 差は、画像ごとに乱数 3 つで平均した差の 50 枚の平均。p は Wilcoxon signed-rank（two-sided、画像ごとの対応）。
- R_out：外形の再現率。R_elem：構成要素の再現率（要素の重みなしの平均）。参照はどの手法も同じ（v2 の表の要素の SAM 3 のマスク、輪郭が 30 画素未満の要素は除く）。

## n=16・乱数 0：V2 と C2・D0b

| 指標 | V2 | C2 | D0b | V2 − C2（± SE、p） | V2 − D0b（± SE、p） |
|---|---|---|---|---|---|
| F4 | 0.599 | 0.597 | 0.594 | +0.002 ± 0.003（0.36） | +0.005 ± 0.004（0.076） |
| P4 | 0.920 | 0.918 | 0.925 | +0.001 ± 0.002（0.66） | -0.005 ± 0.003（0.22） |
| R4 | 0.456 | 0.454 | 0.449 | +0.001 ± 0.003（0.44） | +0.006 ± 0.004（0.041） |
| Recognition | 0.786 | 0.781 | 0.766 | +0.005 ± 0.027（0.51） | +0.020 ± 0.024（0.35） |
| DreamSIM | 0.612 | 0.615 | 0.611 | -0.002 ± 0.003（0.79） | +0.002 ± 0.005（0.86） |
| MS-SSIM | 0.600 | 0.612 | 0.614 | -0.012 ± 0.005（0.00023） | -0.013 ± 0.004（0.0011） |
| skel_px | 2703.1 | 2699.0 | 2638.4 | +4.1 ± 17.8（0.98） | +64.7 ± 21.5（0.0039） |
| R_out | 0.802 | 0.799 | 0.804 | +0.002 ± 0.006（0.65） | -0.003 ± 0.007（0.8） |
| R_elem | 0.652 | 0.657 | 0.620 | -0.006 ± 0.008（0.74） | +0.032 ± 0.014（0.019） |

## ＋幾何（乱数 0・n=16）：＋幾何 − V2

| 指標 | KMgeoV2 | V2 | KMgeoV2 − V2（± SE、p） |
|---|---|---|---|
| F4 | 0.603 | 0.599 | +0.004 ± 0.004（0.38） |
| P4 | 0.918 | 0.920 | -0.002 ± 0.005（0.4） |
| R4 | 0.459 | 0.456 | +0.004 ± 0.005（0.35） |
| Recognition | 0.730 | 0.786 | -0.056 ± 0.036（0.12） |
| DreamSIM | 0.625 | 0.612 | +0.013 ± 0.007（0.026） |
| MS-SSIM | 0.612 | 0.600 | +0.012 ± 0.005（0.0042） |
| skel_px | 2743.8 | 2703.1 | +40.7 ± 37.5（0.44） |
| R_out | 0.798 | 0.802 | -0.004 ± 0.009（0.54） |
| R_elem | 0.622 | 0.652 | -0.030 ± 0.015（0.042） |

## K と 0 本の要素（V2、乱数 0）

- n=16：K の平均 6.78、0 本の要素 53（bicycle/handlebars 5、horse/hooves 5、bicycle/seat 4、airplane/landing_gear 3、airplane/tail 3、bicycle/pedals 3、horse/ears 3、bicycle/fork 2、elephant/legs 2、elephant/tail 2、fish/tail_fin 2、horse/legs 2、horse/mouth 2、house/chimney 2、airplane/nose 1、airplane/fuselage 1、airplane/wings 1、airplane/engines 1、bicycle/frame 1、bicycle/spokes 1、bicycle/chainring 1、elephant/toes 1、flower/stem 1、guitar/headstock 1、horse/head 1、teapot/spout_tip 1、teapot/handle 1）
- n=24：K の平均 6.78、0 本の要素 39（bicycle/handlebars 5、bicycle/seat 4、airplane/landing_gear 3、airplane/tail 3、bicycle/pedals 3、bicycle/fork 2、elephant/tail 2、horse/mouth 2、house/chimney 2、airplane/nose 1、airplane/fuselage 1、airplane/wings 1、airplane/engines 1、bicycle/frame 1、bicycle/spokes 1、bicycle/chainring 1、flower/stem 1、guitar/headstock 1、horse/ears 1、horse/hooves 1、teapot/spout_tip 1、teapot/handle 1）
- n=32：K の平均 6.78、0 本の要素 39（bicycle/handlebars 5、bicycle/seat 4、airplane/landing_gear 3、airplane/tail 3、bicycle/pedals 3、bicycle/fork 2、elephant/tail 2、horse/mouth 2、house/chimney 2、airplane/nose 1、airplane/fuselage 1、airplane/wings 1、airplane/engines 1、bicycle/frame 1、bicycle/spokes 1、bicycle/chainring 1、flower/stem 1、guitar/headstock 1、horse/ears 1、horse/hooves 1、teapot/spout_tip 1、teapot/handle 1）

| house | n=16 | n=24 | n=32 |
|---|---|---|---|
| house_7（K=3） | 外形 8、roof:3 door:3 window:2 | 外形 12、roof:4 door:4 window:4 | 外形 16、roof:6 door:5 window:5 |
| house_15（K=5） | 外形 8、roof:2 walls:2 door:2 window:1 chimney:1 | 外形 12、roof:3 walls:3 door:2 window:2 chimney:2 | 外形 16、roof:4 walls:3 door:3 window:3 chimney:3 |
| house_21（K=5） | 外形 8、roof:2 walls:2 door:2 window:2 chimney:0 | 外形 12、roof:3 walls:3 door:3 window:3 chimney:0 | 外形 16、roof:4 walls:4 door:4 window:4 chimney:0 |
| house_24（K=5） | 外形 8、roof:2 walls:2 door:2 window:1 chimney:1 | 外形 12、roof:3 walls:3 door:2 window:2 chimney:2 | 外形 16、roof:4 walls:3 door:3 window:3 chimney:3 |
| house_27（K=6） | 外形 8、roof:2 walls:2 door:2 window:1 chimney:0 attic_window:1 | 外形 12、roof:3 walls:3 door:2 window:2 chimney:0 attic_window:2 | 外形 16、roof:4 walls:3 door:3 window:3 chimney:0 attic_window:3 |

## GPU（dist/claims、1 回あたり）

| 機種 | 回数 | 平均（分） | 中央値（分） |
|---|---|---|---|
| NVIDIA RTX 6000 Ada Generation | 103 | 9.4 | 9.3 |
| NVIDIA RTX A4000 | 52 | 19.7 | 19.6 |
| NVIDIA RTX A5000 | 92 | 15.5 | 15.2 |
| NVIDIA RTX A6000 | 253 | 13.2 | 13.1 |

zip：outputs/main_v2/figures_n16.zip（1.6 MB）
