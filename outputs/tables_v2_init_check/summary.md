# v2 の表の初期配置（GPU なし）：評価画像 50 枚で C2 と比べる、確認用の画像 120 枚の K と 0 本の要素

v2 = `object_sketching_table_v2.py --zero_order interior`（configs/element_weights_v2、w_k = 1/K）。C2 = `object_sketching_uniform.py`（表と Qwen の要素、w_k = 1/K、表の順）。C2 の n = 16・32 は C2 の実行の meta.json と一致することを確かめた。n = 24 は同じ呼び出しを n = 24 でやり直した値。

**キャッシュにマスクがない要素（SAM 3 が要る）**：house_15: walls、house_21: walls、house_24: walls、house_27: walls、house_7: walls。これらの画像の数値は、その要素を除いた暫定の値。

## 評価画像 50 枚：C2 との比較

| n | K の平均 C2 → v2 | K が変わる画像 | 配分が変わる画像 | 移る本数（合計） | 移る本数（変わる画像の平均） | 0 本の要素 C2 → v2（合計） |
|---|---|---|---|---|---|---|
| 16 | 6.80 → 6.70 | 5 | 12/50 | 20 | 1.67 | 18 → 14 |
| 24 | 6.80 → 6.70 | 5 | 6/50 | 13 | 2.17 | 1 → 0 |
| 32 | 6.80 → 6.70 | 5 | 7/50 | 17 | 2.43 | 0 → 0 |

### クラスごと（K の平均 C2 → v2、配分が変わる画像 n=16/24/32、v2 で除かれた・加わった要素）

| class | K | 変わる画像 | C2 にあって v2 にない（画像の数） | v2 にあって C2 にない |
|---|---|---|---|---|
| airplane | 7.0 → 7.0 | 0/0/0 |  |  |
| bicycle | 7.2 → 7.2 | 0/0/0 |  |  |
| elephant | 9.6 → 9.0 | 3/3/3 | belly: 3 |  |
| fish | 8.4 → 8.4 | 2/0/0 |  |  |
| flower | 2.8 → 2.8 | 0/0/0 |  |  |
| guitar | 4.6 → 4.4 | 3/3/3 | fretboard: 3 | neck: 2 |
| horse | 10.8 → 10.6 | 4/0/1 | nose: 1 |  |
| house | 4.0 → 4.0 | 0/0/0 |  |  |
| rabbit | 7.8 → 7.8 | 0/0/0 |  |  |
| teapot | 5.8 → 5.8 | 0/0/0 |  |  |

### 0 本になる要素（要素：画像の数）

配分で 0 本になる要素だけ。外形から 4 px 以内を除くと輪郭が残らない要素（どの n でも 0 本）は別の表。

| class | n | C2 | v2 |
|---|---|---|---|
| elephant | 16 | mouth: 3, belly: 3 | legs: 2, toes: 1 |
| fish | 16 | mouth: 2 | tail_fin: 2 |
| horse | 16 | mane: 3, mouth: 3, tail: 2, hooves: 1, nose: 1 | hooves: 4, ears: 2, legs: 2, head: 1 |
| horse | 24 | nose: 1 |  |

### 輪郭が残らない要素（外形と重なる。どの n でも 0 本、要素：画像の数）

| class | C2 | v2 |
|---|---|---|
| airplane | landing_gear: 3, tail: 3, nose: 1, fuselage: 1, wings: 1, engines: 1 | landing_gear: 3, tail: 3, nose: 1, fuselage: 1, wings: 1, engines: 1 |
| bicycle | handlebars: 5, seat: 4, pedals: 3, fork: 2, frame: 1, spokes: 1, chainring: 1 | handlebars: 5, seat: 4, pedals: 3, fork: 2, frame: 1, spokes: 1, chainring: 1 |
| elephant | tail: 2 | tail: 2 |
| flower | stem: 1 | stem: 1 |
| guitar | headstock: 1 | headstock: 1 |
| horse | mouth: 2, ears: 1, hooves: 1 | mouth: 2, ears: 1, hooves: 1 |
| house | chimney: 2 | chimney: 2 |
| teapot | spout_tip: 1, handle: 1 | spout_tip: 1, handle: 1 |

## 確認用の画像（学習用の 6 クラス × 20 枚）：v2 の K と 0 本になる要素

配分で 0 本になる要素と、輪郭が残らない要素（どの n でも 0 本）を分けた。

| class | K の平均（最小〜最大） | 配分で 0 本の要素がある画像 n=16/24/32 | 配分で 0 本 n=16（画像の数） | n=24 | n=32 | 輪郭が残らない |
|---|---|---|---|---|---|---|
| bird | 7.5（6〜8） | 0/0/0 | なし | なし | なし | feet: 12, legs: 6, eyes: 1 |
| cat | 7.3（5〜9） | 2/0/0 | tail: 2 | なし | なし | なし |
| dog | 8.1（6〜10） | 6/0/0 | tail: 5, paws: 3 | なし | なし | tail: 1, tongue: 1 |
| lion | 10.3（9〜11） | 20/0/0 | legs: 17, tail: 11, paws: 10, mane: 2, body: 1 | なし | なし | tail: 6 |
| elephant | 8.7（7〜10） | 10/0/0 | toes: 8, head: 2, tail: 1, ears: 1 | なし | なし | tail: 4 |
| fish | 8.1（5〜9） | 10/0/0 | tail_fin: 9, anal_fin: 1 | なし | なし | なし |
