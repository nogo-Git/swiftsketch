# 0 本になる要素：表の順（table）・輪郭の長さ順（length、案 A）・比の順（interior、案 C）— eval

| class | n | 画像 | K の平均 | 0 本の要素（合計） | 変わる画像 length | 移る本数 length | 変わる画像 interior | 移る本数 interior |
|---|---|---|---|---|---|---|---|---|
| airplane | 16 | 5 | 5.00 | 0 | 0 | 0 | 0 | 0 |
| airplane | 32 | 5 | 5.00 | 0 | 0 | 0 | 0 | 0 |
| bicycle | 16 | 5 | 3.80 | 0 | 0 | 0 | 0 | 0 |
| bicycle | 32 | 5 | 3.80 | 0 | 0 | 0 | 0 | 0 |
| elephant | 16 | 5 | 9.20 | 6 | 4 | 6 | 4 | 6 |
| elephant | 32 | 5 | 9.20 | 0 | 0 | 0 | 0 | 0 |
| fish | 16 | 5 | 8.40 | 2 | 2 | 2 | 2 | 2 |
| fish | 32 | 5 | 8.40 | 0 | 0 | 0 | 0 | 0 |
| flower | 16 | 5 | 2.60 | 0 | 0 | 0 | 0 | 0 |
| flower | 32 | 5 | 2.60 | 0 | 0 | 0 | 0 | 0 |
| guitar | 16 | 5 | 4.40 | 0 | 0 | 0 | 0 | 0 |
| guitar | 32 | 5 | 4.40 | 0 | 0 | 0 | 0 | 0 |
| horse | 16 | 5 | 9.80 | 9 | 4 | 6 | 4 | 8 |
| horse | 32 | 5 | 9.80 | 0 | 0 | 0 | 0 | 0 |
| house | 16 | 5 | 3.60 | 0 | 0 | 0 | 0 | 0 |
| house | 32 | 5 | 3.60 | 0 | 0 | 0 | 0 | 0 |
| rabbit | 16 | 5 | 7.80 | 0 | 0 | 0 | 0 | 0 |
| rabbit | 32 | 5 | 7.80 | 0 | 0 | 0 | 0 | 0 |
| teapot | 16 | 5 | 5.40 | 0 | 0 | 0 | 0 | 0 |
| teapot | 32 | 5 | 5.40 | 0 | 0 | 0 | 0 | 0 |
| 全体 | 16 | 50 | 6.00 | 17 | 10 | 14 | 10 | 16 |
| 全体 | 32 | 50 | 6.00 | 0 | 0 | 0 | 0 | 0 |

## 0 本になった要素（要素：画像の数）

| class | n | table | length | interior |
|---|---|---|---|---|
| elephant | 16 | mouth: 3, belly: 3 | toes: 3, eye: 2, tusks: 1 | toes: 3, legs: 2, trunk: 1 |
| fish | 16 | mouth: 2 | tail_fin: 1, eyes: 1 | tail_fin: 2 |
| horse | 16 | mane: 3, mouth: 3, tail: 2, hooves: 1 | ears: 3, eyes: 2, hooves: 1, mane: 1, mouth: 1, muzzle: 1 | hooves: 4, ears: 2, legs: 2, head: 1 |

## 比（外形から 4 px 以内を除いた後の輪郭 ÷ 除く前の輪郭）の平均、n = 16

K に残った画像だけの平均。括弧は K に残った画像の数。

| class | 要素（比の平均、画像の数） |
|---|---|
| airplane | nose 0.85（3）, windows 0.81（5）, cockpit 0.71（3）, fuselage 0.25（4）, engines 0.20（4）, wings 0.17（4）, landing_gear 0.15（2） |
| bicycle | chainring 0.22（3）, seat 0.20（1）, pedals 0.11（2）, fork 0.08（1）, frame 0.07（4）, wheel 0.05（5）, spokes 0.04（3） |
| elephant | eye 0.98（5）, tusks 0.76（5）, trunk 0.66（5）, belly 0.65（3）, mouth 0.60（3）, body 0.56（5）, ears 0.56（5）, legs 0.39（5）, head 0.39（5）, toes 0.32（5） |
| fish | eyes 0.94（5）, body 0.78（5）, mouth 0.61（5）, head 0.48（5）, anal_fin 0.41（3）, dorsal_fin 0.34（5）, pectoral_fins 0.27（4）, pelvic_fins 0.26（5）, tail_fin 0.13（5） |
| flower | center 1.00（5）, petal 0.65（4）, stem 0.09（3）, leaf 0.03（1） |
| guitar | bridge 0.99（5）, sound_hole 0.99（2）, strings 0.56（3）, fretboard 0.44（3）, headstock 0.39（1）, neck 0.30（3）, body 0.29（5） |
| horse | nostrils 0.77（2）, neck 0.66（5）, eyes 0.64（5）, body 0.58（5）, mouth 0.56（3）, mane 0.53（5）, muzzle 0.47（4）, tail 0.41（5）, legs 0.28（5）, head 0.27（2）, hooves 0.14（4）, ears 0.13（4） |
| house | window 0.99（5）, attic_window 0.98（1）, door 0.98（5）, roof 0.68（5）, chimney 0.21（2） |
| rabbit | nose 0.83（5）, eyes 0.77（5）, mouth 0.72（5）, body 0.47（4）, legs 0.44（5）, paws 0.37（5）, head 0.20（5）, ears 0.11（5） |
| teapot | body 0.52（5）, lid 0.36（5）, spout 0.22（5）, spout_tip 0.20（3）, lid_knob 0.20（5）, handle 0.08（4） |
