# クラスの表の見直し：確認用の画像での SAM 3（14 クラス × 20 枚、評価画像は使わない）

## 特に見てほしい要素（重ねた画像に黄色の帯）

| 要素 | 種類 | 検出 | マスク | 面積の上限で除かれた | 覆う割合の平均 | 画像 |
|---|---|---|---|---|---|---|
| bird/feet | mask_verification_todo | 20/20 | 20/20 | 0 | 0.029 | overlays/bird/bird_feet.jpg |
| bird/feathers | mask_verification_todo | 16/20 | 16/20 | 1 | 0.408 | overlays/bird/bird_feathers.jpg |
| bird/crest | mask_verification_todo | 0/20 | 0/20 | 0 |  | overlays/bird/bird_crest.jpg |
| bird/wing_feathers | mask_verification_todo | 20/20 | 20/20 | 0 | 0.318 | overlays/bird/bird_wing_feathers.jpg |
| bird/tail_feathers | mask_verification_todo | 20/20 | 20/20 | 0 | 0.094 | overlays/bird/bird_tail_feathers.jpg |
| cat/claws | mask_verification_todo | 5/20 | 5/20 | 0 | 0.032 | overlays/cat/cat_claws.jpg |
| cat/whisker_pads | mask_verification_todo | 0/20 | 0/20 | 0 |  | overlays/cat/cat_whisker_pads.jpg |
| cat/fur_markings | mask_verification_todo | 0/20 | 0/20 | 0 |  | overlays/cat/cat_fur_markings.jpg |
| dog/tongue | mask_verification_todo | 10/20 | 10/20 | 0 | 0.007 | overlays/dog/dog_tongue.jpg |
| dog/teeth | mask_verification_todo | 2/20 | 0/20 | 0 |  | overlays/dog/dog_teeth.jpg |
| dog/fur_markings | mask_verification_todo | 2/20 | 1/20 | 1 | 0.891 | overlays/dog/dog_fur_markings.jpg |
| lion/mane | mask_verification_todo | 20/20 | 20/20 | 14 | 0.421 | overlays/lion/lion_mane.jpg |
| lion/tail_tuft | mask_verification_todo | 17/20 | 17/20 | 0 | 0.024 | overlays/lion/lion_tail_tuft.jpg |
| lion/claws | mask_verification_todo | 18/20 | 18/20 | 0 | 0.038 | overlays/lion/lion_claws.jpg |
| lion/jaw | mask_verification_todo | 11/20 | 11/20 | 0 | 0.013 | overlays/lion/lion_jaw.jpg |
| fish/scales | 研究会で除外（評価画像で unreliable） | 20/20 | 20/20 | 19 | 0.292 | overlays/fish/fish_scales.jpg |
| guitar/tuning_pegs | 研究会で除外（評価画像で unreliable） | 8/20 | 5/20 | 0 | 0.005 | overlays/guitar/guitar_tuning_pegs.jpg |
| guitar/pickguard | 研究会で除外（評価画像で unreliable） | 11/20 | 11/20 | 0 | 0.182 | overlays/guitar/guitar_pickguard.jpg |
| house/walls | 研究会で除外（評価画像で unreliable） | 15/20 | 15/20 | 0 | 0.167 | overlays/house/house_walls.jpg |
| teapot/decorative_pattern | 研究会で除外（評価画像で unreliable） | 20/20 | 8/20 | 15 | 0.703 | overlays/teapot/teapot_decorative_pattern.jpg |

## bird（20 枚）

| 要素 | 原則 | 根拠の数値 |
|---|---|---|
| wings | 1 | feathers との IoU が 0.9 以上の画像 11/16（両方にマスクがある画像、全 20 枚）、IoU 平均 0.84 |
| wing_feathers | 1 | wings との IoU が 0.9 以上の画像 18/20（両方にマスクがある画像、全 20 枚）、IoU 平均 0.95 |
| tail_feathers | 1 | tail との IoU が 0.9 以上の画像 17/20（両方にマスクがある画像、全 20 枚）、IoU 平均 0.96 |
| wing_feathers | 1 | feathers との IoU が 0.9 以上の画像 11/16（両方にマスクがある画像、全 20 枚）、IoU 平均 0.85 |
| body | 1 | flying_pose との IoU が 0.9 以上の画像 4/4（両方にマスクがある画像、全 20 枚）、IoU 平均 0.98 |
| body | 1 | standing_pose との IoU が 0.9 以上の画像 4/4（両方にマスクがある画像、全 20 枚）、IoU 平均 0.98 |
| standing_pose | 1 | flying_pose との IoU が 0.9 以上の画像 4/4（両方にマスクがある画像、全 20 枚）、IoU 平均 1.00 |
| feathers | 2 | pattern（質感）。検出 16/20、マスク 16/20、物体を覆う割合 平均 0.41、面積の上限で除かれた 1/20 |
| branch | 3 | context（表で include false）。検出 1/20、マスク 1/20、物体を覆う割合 平均 0.32 |
| flying_pose | 3 | convention（表で include false）。検出 20/20、マスク 4/20、物体を覆う割合 平均 0.64、面積の上限で除かれた 16/20 |
| standing_pose | 3 | convention（表で include false）。検出 20/20、マスク 4/20、物体を覆う割合 平均 0.64、面積の上限で除かれた 16/20 |

前回の案との違い：今回だけ：wings（原則 1）、今回だけ：body（原則 1）、今回だけ：standing_pose（原則 1）

## cat（20 枚）

| 要素 | 原則 | 根拠の数値 |
|---|---|---|
| claws | 1 | paws との IoU が 0.9 以上の画像 3/5（両方にマスクがある画像、全 20 枚）、IoU 平均 0.73 |
| whiskers | 3 | convention（表で include false）。線状で SAM 3 の領域にならない。検出 16/20、マスク 16/20、物体を覆う割合 平均 0.02 |
| fur | 3 | convention（表で include false）。検出 0/20、マスク 0/20 |
| fur_markings | 2 | pattern（質感）。検出 0/20、マスク 0/20 |
| bowtie | 3 | context（表で include false）。検出 0/20、マスク 0/20 |

前回の案との違い：なし

## dog（20 枚）

| 要素 | 原則 | 根拠の数値 |
|---|---|---|
| body | 1 | fur との IoU が 0.9 以上の画像 1/1（両方にマスクがある画像、全 20 枚）、IoU 平均 0.98 |
| body | 1 | fur_markings との IoU が 0.9 以上の画像 1/1（両方にマスクがある画像、全 20 枚）、IoU 平均 0.98 |
| fur_markings | 1 | fur との IoU が 0.9 以上の画像 1/1（両方にマスクがある画像、全 20 枚）、IoU 平均 0.98 |
| fur | 3 | convention（表で include false）。検出 9/20、マスク 1/20、物体を覆う割合 平均 0.90、面積の上限で除かれた 8/20 |
| collar | 3 | context（表で include false）。検出 11/20、マスク 11/20、物体を覆う割合 平均 0.03 |
| whiskers | 3 | convention（表で include false）。線状で SAM 3 の領域にならない。検出 0/20、マスク 0/20 |
| fur_markings | 2 | pattern（質感）。検出 2/20、マスク 1/20、物体を覆う割合 平均 0.89、面積の上限で除かれた 1/20 |

前回の案との違い：今回だけ：body（原則 1）

## lion（20 枚）

| 要素 | 原則 | 根拠の数値 |
|---|---|---|
| claws | 1 | paws との IoU が 0.9 以上の画像 13/18（両方にマスクがある画像、全 20 枚）、IoU 平均 0.87 |
| tail_tuft | 1 | tail との IoU が 0.9 以上の画像 14/17（両方にマスクがある画像、全 20 枚）、IoU 平均 0.93 |
| mane | 2 | 体全体に近い。検出 20/20、マスク 20/20、物体を覆う割合 平均 0.42、面積の上限で除かれた 14/20 |
| whiskers | 3 | convention（表で include false）。線状で SAM 3 の領域にならない。検出 13/20、マスク 13/20、物体を覆う割合 平均 0.04 |
| ground | 3 | context（表で include false）。検出 0/20、マスク 0/20 |

前回の案との違い：今回だけ：mane（原則 2）

## elephant（20 枚）

| 要素 | 原則 | 根拠の数値 |
|---|---|---|
| wrinkles | 2 | pattern（質感）。検出 0/20、マスク 0/20 |

前回の案との違い：なし

## fish（20 枚）

| 要素 | 原則 | 根拠の数値 |
|---|---|---|
| pectoral_fins | 1 | gills との IoU が 0.9 以上の画像 1/1（両方にマスクがある画像、全 20 枚）、IoU 平均 0.99 |
| pelvic_fins | 1 | gills との IoU が 0.9 以上の画像 1/1（両方にマスクがある画像、全 20 枚）、IoU 平均 0.99 |
| scales | 2 | pattern（質感）。検出 20/20、マスク 20/20、物体を覆う割合 平均 0.29、面積の上限で除かれた 19/20 |
| water_environment | 3 | context（表で include false）。検出 0/20、マスク 0/20 |
| markings | 2 | pattern（質感）。検出 0/20、マスク 0/20 |

前回の案との違い：今回だけ：pectoral_fins（原則 1）、今回だけ：pelvic_fins（原則 1）

## airplane（20 枚）

| 要素 | 原則 | 根拠の数値 |
|---|---|---|
| vertical_stabilizer | 1 | tail との IoU が 0.9 以上の画像 8/15（両方にマスクがある画像、全 20 枚）、IoU 平均 0.73 |
| horizontal_stabilizers | 1 | tail との IoU が 0.9 以上の画像 11/16（両方にマスクがある画像、全 20 枚）、IoU 平均 0.87 |
| horizontal_stabilizers | 1 | vertical_stabilizer との IoU が 0.9 以上の画像 10/14（両方にマスクがある画像、全 20 枚）、IoU 平均 0.83 |

前回の案との違い：なし

## bicycle（20 枚）

| 要素 | 原則 | 根拠の数値 |
|---|---|---|
| saddle | 1 | seat との IoU が 0.9 以上の画像 19/19（両方にマスクがある画像、全 20 枚）、IoU 平均 0.99 |

前回の案との違い：なし

## flower（20 枚）

| 要素 | 原則 | 根拠の数値 |
|---|---|---|
| stamen | 1 | center との IoU が 0.9 以上の画像 15/15（両方にマスクがある画像、全 20 枚）、IoU 平均 0.99 |
| sepal | 1 | leaf との IoU が 0.9 以上の画像 3/5（両方にマスクがある画像、全 20 枚）、IoU 平均 0.72 |
| ground | 3 | context（表で include false）。検出 0/20、マスク 0/20 |

前回の案との違い：なし

## guitar（20 枚）

| 要素 | 原則 | 根拠の数値 |
|---|---|---|
| fretboard | 1 | neck との IoU が 0.9 以上の画像 18/20（両方にマスクがある画像、全 20 枚）、IoU 平均 0.95 |

前回の案との違い：なし

## horse（20 枚）

| 要素 | 原則 | 根拠の数値 |
|---|---|---|

前回の案との違い：なし

## house（20 枚）

| 要素 | 原則 | 根拠の数値 |
|---|---|---|

前回の案との違い：なし

## rabbit（20 枚）

| 要素 | 原則 | 根拠の数値 |
|---|---|---|
| body | 1 | fur との IoU が 0.9 以上の画像 1/1（両方にマスクがある画像、全 20 枚）、IoU 平均 0.99 |
| whiskers | 3 | convention（表で include false）。線状で SAM 3 の領域にならない。検出 1/20、マスク 1/20、物体を覆う割合 平均 0.02 |
| fur | 3 | convention（表で include false）。検出 18/20、マスク 1/20、物体を覆う割合 平均 0.49、面積の上限で除かれた 17/20 |
| hopping_motion | 3 | convention（表で include false）。検出 0/20、マスク 0/20 |
| carrot | 3 | context（表で include false）。検出 0/20、マスク 0/20 |

前回の案との違い：今回だけ：body（原則 1）

## teapot（20 枚）

| 要素 | 原則 | 根拠の数値 |
|---|---|---|
| body | 1 | decorative_pattern との IoU が 0.9 以上の画像 7/8（両方にマスクがある画像、全 20 枚）、IoU 平均 0.94 |
| decorative_pattern | 2 | pattern（質感）。検出 20/20、マスク 8/20、物体を覆う割合 平均 0.70、面積の上限で除かれた 15/20 |

前回の案との違い：今回だけ：body（原則 1）

## 重なりの組（IoU 平均 0.5 以上、または 0.9 以上の画像がある組）

| class | 組 | 両方あり | IoU 平均 | IoU ≥ 0.9 | 小さい方が入る割合 | 原則 1 |
|---|---|---|---|---|---|---|
| bird | wings / feathers | 16 | 0.84 | 11 | 0.99 | ○ |
| bird | wings / wing_feathers | 20 | 0.95 | 18 | 1.00 | ○ |
| bird | tail / tail_feathers | 20 | 0.96 | 17 | 1.00 | ○ |
| bird | legs / feet | 20 | 0.55 | 3 | 0.98 |  |
| bird | feathers / wing_feathers | 16 | 0.85 | 11 | 0.99 | ○ |
| bird | body / flying_pose | 4 | 0.98 | 4 | 1.00 | ○ |
| bird | body / standing_pose | 4 | 0.98 | 4 | 1.00 | ○ |
| bird | flying_pose / standing_pose | 4 | 1.00 | 4 | 1.00 | ○ |
| bird | body / feathers | 11 | 0.24 | 1 | 0.44 |  |
| bird | feathers / flying_pose | 3 | 0.59 | 1 | 1.00 |  |
| bird | feathers / standing_pose | 3 | 0.59 | 1 | 1.00 |  |
| cat | paws / claws | 5 | 0.73 | 3 | 0.89 | ○ |
| dog | body / fur | 1 | 0.98 | 1 | 0.99 | ○ |
| dog | body / fur_markings | 1 | 0.98 | 1 | 0.99 | ○ |
| dog | fur / fur_markings | 1 | 0.98 | 1 | 1.00 | ○ |
| lion | head / mane | 20 | 0.69 | 0 | 0.92 |  |
| lion | paws / claws | 18 | 0.87 | 13 | 0.99 | ○ |
| lion | tail / tail_tuft | 17 | 0.93 | 14 | 0.99 | ○ |
| lion | mouth / jaw | 11 | 0.57 | 0 | 0.78 |  |
| lion | whiskers / jaw | 9 | 0.39 | 2 | 0.53 |  |
| elephant | head / body | 18 | 0.06 | 1 | 0.09 |  |
| elephant | tusks / mouth | 20 | 0.38 | 5 | 0.99 |  |
| elephant | body / legs | 18 | 0.61 | 5 | 0.86 |  |
| fish | body / scales | 19 | 0.87 | 8 | 1.00 |  |
| fish | tail_fin / pelvic_fins | 19 | 0.57 | 3 | 0.97 |  |
| fish | dorsal_fin / pectoral_fins | 20 | 0.46 | 1 | 0.67 |  |
| fish | dorsal_fin / anal_fin | 20 | 0.51 | 3 | 0.69 |  |
| fish | pectoral_fins / pelvic_fins | 20 | 0.49 | 3 | 0.70 |  |
| fish | pectoral_fins / anal_fin | 20 | 0.65 | 7 | 0.80 |  |
| fish | pelvic_fins / anal_fin | 20 | 0.51 | 1 | 0.79 |  |
| fish | tail_fin / gills | 1 | 0.59 | 0 | 0.85 |  |
| fish | pectoral_fins / gills | 1 | 0.99 | 1 | 1.00 | ○ |
| fish | pelvic_fins / gills | 1 | 0.99 | 1 | 1.00 | ○ |
| airplane | tail / vertical_stabilizer | 15 | 0.73 | 8 | 1.00 | ○ |
| airplane | tail / horizontal_stabilizers | 16 | 0.87 | 11 | 1.00 | ○ |
| airplane | vertical_stabilizer / horizontal_stabilizers | 14 | 0.83 | 10 | 1.00 | ○ |
| airplane | cockpit / windows | 10 | 0.56 | 1 | 0.95 |  |
| bicycle | seat / saddle | 19 | 0.99 | 19 | 1.00 | ○ |
| flower | center / stamen | 15 | 0.99 | 15 | 1.00 | ○ |
| flower | leaf / sepal | 5 | 0.72 | 3 | 0.80 | ○ |
| guitar | neck / fretboard | 20 | 0.95 | 18 | 1.00 | ○ |
| horse | muzzle / nostrils | 16 | 0.67 | 7 | 1.00 |  |
| horse | muzzle / mouth | 17 | 0.53 | 3 | 0.96 |  |
| horse | nostrils / mouth | 14 | 0.38 | 3 | 0.74 |  |
| rabbit | legs / paws | 17 | 0.46 | 1 | 0.95 |  |
| rabbit | tail / paws | 1 | 0.59 | 0 | 0.93 |  |
| rabbit | body / fur | 1 | 0.99 | 1 | 1.00 | ○ |
| teapot | spout / spout_tip | 19 | 0.26 | 4 | 0.90 |  |
| teapot | lid / lid_knob | 19 | 0.23 | 2 | 0.93 |  |
| teapot | body / decorative_pattern | 8 | 0.94 | 7 | 1.00 | ○ |

## 要素ごとの数値

| class | element | category | include | 検出 | マスク | 面積の上限 | 平均 score | 覆う割合 |
|---|---|---|---|---|---|---|---|---|
| bird | head | region | True | 20/20 | 20/20 | 0 | 0.781 | 0.118 |
| bird | beak | part | True | 20/20 | 20/20 | 0 | 0.867 | 0.016 |
| bird | eyes | part | True | 20/20 | 20/20 | 0 | 0.778 | 0.005 |
| bird | body | region | True | 20/20 | 14/20 | 16 | 0.777 | 0.469 |
| bird | wings | part | True | 20/20 | 20/20 | 0 | 0.772 | 0.311 |
| bird | tail | part | True | 20/20 | 20/20 | 0 | 0.876 | 0.098 |
| bird | legs | part | True | 20/20 | 20/20 | 0 | 0.838 | 0.057 |
| bird | feet | part | True | 20/20 | 20/20 | 0 | 0.781 | 0.029 |
| bird | feathers | pattern | False | 16/20 | 16/20 | 1 | 0.317 | 0.408 |
| bird | branch | context | False | 1/20 | 1/20 | 0 | 0.042 | 0.317 |
| bird | crest | part | True | 0/20 | 0/20 | 0 | 0.0 |  |
| bird | wing_feathers | part | False | 20/20 | 20/20 | 0 | 0.752 | 0.318 |
| bird | tail_feathers | part | False | 20/20 | 20/20 | 0 | 0.501 | 0.094 |
| bird | flying_pose | convention | False | 20/20 | 4/20 | 16 | 0.858 | 0.639 |
| bird | standing_pose | convention | False | 20/20 | 4/20 | 16 | 0.864 | 0.638 |
| cat | head | region | True | 20/20 | 20/20 | 0 | 0.858 | 0.271 |
| cat | ears | part | True | 20/20 | 20/20 | 0 | 0.808 | 0.048 |
| cat | eyes | part | True | 20/20 | 20/20 | 0 | 0.852 | 0.01 |
| cat | nose | part | True | 20/20 | 19/20 | 0 | 0.824 | 0.003 |
| cat | mouth | part | True | 20/20 | 18/20 | 0 | 0.461 | 0.007 |
| cat | whiskers | convention | False | 16/20 | 16/20 | 0 | 0.322 | 0.024 |
| cat | body | region | True | 20/20 | 1/20 | 20 | 0.764 | 0.416 |
| cat | legs | part | True | 16/20 | 16/20 | 0 | 0.477 | 0.176 |
| cat | paws | part | True | 17/20 | 17/20 | 0 | 0.726 | 0.045 |
| cat | tail | part | True | 14/20 | 14/20 | 0 | 0.64 | 0.072 |
| cat | fur | convention | False | 0/20 | 0/20 | 0 | 0.0 |  |
| cat | claws | part | False | 5/20 | 5/20 | 0 | 0.106 | 0.032 |
| cat | whisker_pads | part | True | 0/20 | 0/20 | 0 | 0.0 |  |
| cat | fur_markings | pattern | False | 0/20 | 0/20 | 0 | 0.0 |  |
| cat | bowtie | context | False | 0/20 | 0/20 | 0 | 0.0 |  |
| dog | head | region | True | 20/20 | 20/20 | 0 | 0.784 | 0.256 |
| dog | ears | part | True | 20/20 | 20/20 | 0 | 0.919 | 0.073 |
| dog | eyes | part | True | 20/20 | 20/20 | 0 | 0.71 | 0.006 |
| dog | nose | part | True | 20/20 | 20/20 | 0 | 0.859 | 0.01 |
| dog | mouth | part | True | 20/20 | 20/20 | 0 | 0.676 | 0.022 |
| dog | body | region | True | 20/20 | 6/20 | 19 | 0.873 | 0.437 |
| dog | legs | part | True | 18/20 | 18/20 | 0 | 0.571 | 0.228 |
| dog | tail | part | True | 10/20 | 10/20 | 0 | 0.398 | 0.025 |
| dog | paws | part | True | 17/20 | 17/20 | 0 | 0.636 | 0.041 |
| dog | tongue | part | True | 10/20 | 10/20 | 0 | 0.288 | 0.007 |
| dog | fur | convention | False | 9/20 | 1/20 | 8 | 0.248 | 0.899 |
| dog | collar | context | False | 11/20 | 11/20 | 0 | 0.458 | 0.031 |
| dog | whiskers | convention | False | 0/20 | 0/20 | 0 | 0.0 |  |
| dog | teeth | part | True | 2/20 | 0/20 | 0 | 0.034 |  |
| dog | fur_markings | pattern | False | 2/20 | 1/20 | 1 | 0.033 | 0.891 |
| lion | head | region | True | 20/20 | 20/20 | 5 | 0.804 | 0.523 |
| lion | mane | part | True | 20/20 | 20/20 | 14 | 0.758 | 0.421 |
| lion | eyes | part | True | 20/20 | 20/20 | 0 | 0.712 | 0.004 |
| lion | nose | part | True | 20/20 | 20/20 | 0 | 0.826 | 0.004 |
| lion | mouth | part | True | 20/20 | 20/20 | 0 | 0.674 | 0.009 |
| lion | ears | part | True | 20/20 | 20/20 | 0 | 0.803 | 0.035 |
| lion | body | region | True | 20/20 | 18/20 | 19 | 0.761 | 0.315 |
| lion | legs | part | True | 20/20 | 20/20 | 0 | 0.755 | 0.21 |
| lion | paws | part | True | 20/20 | 20/20 | 0 | 0.822 | 0.043 |
| lion | tail | part | True | 18/20 | 18/20 | 0 | 0.751 | 0.025 |
| lion | tail_tuft | part | False | 17/20 | 17/20 | 0 | 0.545 | 0.024 |
| lion | claws | part | False | 18/20 | 18/20 | 0 | 0.396 | 0.038 |
| lion | whiskers | convention | False | 13/20 | 13/20 | 0 | 0.244 | 0.039 |
| lion | jaw | part | True | 11/20 | 11/20 | 0 | 0.231 | 0.013 |
| lion | ground | context | False | 0/20 | 0/20 | 0 | 0.0 |  |
| elephant | head | region | True | 20/20 | 20/20 | 0 | 0.913 | 0.628 |
| elephant | trunk | part | True | 20/20 | 20/20 | 0 | 0.67 | 0.138 |
| elephant | ears | part | True | 20/20 | 20/20 | 0 | 0.921 | 0.316 |
| elephant | tusks | part | True | 20/20 | 20/20 | 0 | 0.932 | 0.019 |
| elephant | body | region | True | 20/20 | 18/20 | 18 | 0.78 | 0.33 |
| elephant | legs | part | True | 20/20 | 20/20 | 0 | 0.753 | 0.206 |
| elephant | tail | part | True | 7/20 | 7/20 | 0 | 0.256 | 0.008 |
| elephant | toes | part | True | 19/20 | 19/20 | 0 | 0.719 | 0.03 |
| elephant | eye | part | True | 20/20 | 20/20 | 0 | 0.683 | 0.005 |
| elephant | mouth | part | True | 20/20 | 20/20 | 0 | 0.587 | 0.103 |
| elephant | wrinkles | pattern | False | 0/20 | 0/20 | 0 | 0.0 |  |
| elephant | belly | region | True | 9/20 | 9/20 | 0 | 0.231 | 0.132 |
| fish | body | region | True | 20/20 | 19/20 | 19 | 0.808 | 0.32 |
| fish | head | region | True | 20/20 | 20/20 | 0 | 0.804 | 0.187 |
| fish | tail_fin | part | True | 19/20 | 19/20 | 0 | 0.835 | 0.215 |
| fish | dorsal_fin | part | True | 20/20 | 20/20 | 0 | 0.941 | 0.216 |
| fish | pectoral_fins | part | True | 20/20 | 20/20 | 0 | 0.931 | 0.242 |
| fish | pelvic_fins | part | True | 20/20 | 20/20 | 0 | 0.908 | 0.292 |
| fish | anal_fin | part | True | 20/20 | 20/20 | 0 | 0.642 | 0.216 |
| fish | gills | part | True | 1/20 | 1/20 | 0 | 0.018 | 0.253 |
| fish | eyes | part | True | 20/20 | 20/20 | 0 | 0.853 | 0.012 |
| fish | mouth | part | True | 20/20 | 20/20 | 0 | 0.775 | 0.037 |
| fish | scales | pattern | False | 20/20 | 20/20 | 19 | 0.534 | 0.292 |
| fish | water_environment | context | False | 0/20 | 0/20 | 0 | 0.0 |  |
| fish | markings | pattern | False | 0/20 | 0/20 | 0 | 0.0 |  |
| airplane | fuselage | region | True | 20/20 | 20/20 | 15 | 0.596 | 0.525 |
| airplane | wings | part | True | 20/20 | 20/20 | 0 | 0.707 | 0.223 |
| airplane | tail | part | True | 17/20 | 17/20 | 0 | 0.604 | 0.05 |
| airplane | vertical_stabilizer | part | True | 15/20 | 15/20 | 0 | 0.371 | 0.033 |
| airplane | horizontal_stabilizers | part | True | 16/20 | 16/20 | 0 | 0.406 | 0.047 |
| airplane | engines | part | True | 20/20 | 20/20 | 0 | 0.826 | 0.138 |
| airplane | cockpit | part | True | 12/20 | 12/20 | 1 | 0.278 | 0.09 |
| airplane | landing_gear | part | True | 19/20 | 19/20 | 0 | 0.678 | 0.046 |
| airplane | windows | part | True | 20/20 | 17/20 | 0 | 0.692 | 0.02 |
| airplane | nose | part | True | 20/20 | 20/20 | 0 | 0.644 | 0.066 |
| bicycle | frame | part | True | 20/20 | 20/20 | 10 | 0.71 | 0.256 |
| bicycle | wheel | part | True | 20/20 | 20/20 | 0 | 0.942 | 0.486 |
| bicycle | handlebars | part | True | 19/20 | 19/20 | 0 | 0.606 | 0.033 |
| bicycle | seat | part | True | 20/20 | 20/20 | 0 | 0.838 | 0.03 |
| bicycle | pedals | part | True | 20/20 | 20/20 | 0 | 0.584 | 0.031 |
| bicycle | chain | part | True | 4/20 | 4/20 | 0 | 0.103 | 0.014 |
| bicycle | saddle | part | True | 19/20 | 19/20 | 0 | 0.725 | 0.03 |
| bicycle | spokes | part | True | 12/20 | 12/20 | 0 | 0.232 | 0.239 |
| bicycle | chainring | part | True | 8/20 | 8/20 | 0 | 0.178 | 0.045 |
| bicycle | fork | part | True | 15/20 | 15/20 | 0 | 0.363 | 0.059 |
| flower | petal | part | True | 18/20 | 18/20 | 0 | 0.623 | 0.165 |
| flower | stem | part | True | 15/20 | 15/20 | 0 | 0.66 | 0.022 |
| flower | center | part | True | 20/20 | 20/20 | 0 | 0.833 | 0.096 |
| flower | leaf | part | True | 5/20 | 5/20 | 0 | 0.184 | 0.153 |
| flower | sepal | part | True | 5/20 | 5/20 | 0 | 0.124 | 0.121 |
| flower | bud | part | True | 2/20 | 2/20 | 0 | 0.053 | 0.026 |
| flower | stamen | part | True | 15/20 | 15/20 | 0 | 0.328 | 0.095 |
| flower | ground | context | False | 0/20 | 0/20 | 0 | 0.0 |  |
| guitar | body | region | True | 20/20 | 20/20 | 10 | 0.86 | 0.723 |
| guitar | neck | part | True | 20/20 | 20/20 | 0 | 0.674 | 0.107 |
| guitar | headstock | part | True | 10/20 | 10/20 | 0 | 0.447 | 0.045 |
| guitar | strings | part | True | 8/20 | 8/20 | 0 | 0.141 | 0.107 |
| guitar | fretboard | part | True | 20/20 | 20/20 | 0 | 0.646 | 0.101 |
| guitar | frets | part | True | 0/20 | 0/20 | 0 | 0.0 |  |
| guitar | sound_hole | part | True | 15/20 | 15/20 | 0 | 0.627 | 0.046 |
| guitar | bridge | part | True | 18/20 | 18/20 | 0 | 0.516 | 0.038 |
| guitar | tuning_pegs | part | True | 8/20 | 5/20 | 0 | 0.264 | 0.005 |
| guitar | pickguard | part | True | 11/20 | 11/20 | 0 | 0.272 | 0.182 |
| horse | head | region | True | 7/20 | 7/20 | 0 | 0.134 | 0.109 |
| horse | ears | part | True | 20/20 | 20/20 | 0 | 0.879 | 0.009 |
| horse | eyes | part | True | 20/20 | 17/20 | 0 | 0.662 | 0.002 |
| horse | muzzle | part | True | 19/20 | 19/20 | 0 | 0.497 | 0.013 |
| horse | nostrils | part | True | 16/20 | 16/20 | 0 | 0.349 | 0.009 |
| horse | neck | part | True | 20/20 | 20/20 | 0 | 0.666 | 0.095 |
| horse | body | region | True | 20/20 | 20/20 | 20 | 0.735 | 0.426 |
| horse | legs | part | True | 20/20 | 20/20 | 0 | 0.878 | 0.203 |
| horse | hooves | part | True | 19/20 | 19/20 | 0 | 0.63 | 0.02 |
| horse | tail | part | True | 19/20 | 19/20 | 0 | 0.8 | 0.071 |
| horse | mane | part | True | 20/20 | 20/20 | 0 | 0.821 | 0.101 |
| horse | mouth | part | True | 18/20 | 18/20 | 0 | 0.466 | 0.008 |
| house | roof | part | True | 20/20 | 20/20 | 0 | 0.777 | 0.132 |
| house | walls | region | True | 15/20 | 15/20 | 0 | 0.345 | 0.167 |
| house | door | part | True | 20/20 | 20/20 | 0 | 0.762 | 0.032 |
| house | window | part | True | 20/20 | 20/20 | 0 | 0.837 | 0.041 |
| house | chimney | part | True | 10/20 | 10/20 | 0 | 0.405 | 0.01 |
| house | garage | part | True | 0/20 | 0/20 | 0 | 0.0 |  |
| house | door_knob | part | True | 0/20 | 0/20 | 0 | 0.0 |  |
| house | attic_window | part | True | 3/20 | 3/20 | 0 | 0.061 | 0.016 |
| rabbit | head | region | True | 20/20 | 20/20 | 0 | 0.716 | 0.34 |
| rabbit | ears | part | True | 20/20 | 20/20 | 0 | 0.89 | 0.151 |
| rabbit | eyes | part | True | 20/20 | 20/20 | 0 | 0.84 | 0.005 |
| rabbit | nose | part | True | 20/20 | 20/20 | 0 | 0.728 | 0.009 |
| rabbit | mouth | part | True | 20/20 | 20/20 | 0 | 0.443 | 0.025 |
| rabbit | body | region | True | 20/20 | 20/20 | 18 | 0.625 | 0.534 |
| rabbit | legs | part | True | 20/20 | 20/20 | 0 | 0.601 | 0.12 |
| rabbit | tail | part | True | 1/20 | 1/20 | 0 | 0.019 | 0.037 |
| rabbit | whiskers | convention | False | 1/20 | 1/20 | 0 | 0.026 | 0.018 |
| rabbit | paws | part | True | 17/20 | 17/20 | 0 | 0.431 | 0.048 |
| rabbit | fur | convention | False | 18/20 | 1/20 | 17 | 0.503 | 0.489 |
| rabbit | hopping_motion | convention | False | 0/20 | 0/20 | 0 | 0.0 |  |
| rabbit | carrot | context | False | 0/20 | 0/20 | 0 | 0.0 |  |
| teapot | body | region | True | 20/20 | 20/20 | 15 | 0.757 | 0.651 |
| teapot | spout | part | True | 20/20 | 20/20 | 0 | 0.888 | 0.089 |
| teapot | handle | part | True | 20/20 | 20/20 | 0 | 0.94 | 0.082 |
| teapot | lid | part | True | 20/20 | 20/20 | 0 | 0.838 | 0.119 |
| teapot | lid_knob | part | True | 19/20 | 19/20 | 0 | 0.773 | 0.025 |
| teapot | spout_tip | part | True | 19/20 | 19/20 | 0 | 0.536 | 0.02 |
| teapot | decorative_pattern | pattern | True | 20/20 | 8/20 | 15 | 0.546 | 0.703 |
