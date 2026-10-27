# クラスの表の見直し（集計し直し）：確認用の画像での SAM 3（14 クラス × 20 枚、評価画像は使わない）

- 原則 1：category part の要素どうし。IoU ≥ 0.9 の画像が 11/20 枚以上なら、両方にマスクがある画像で平均の面積が小さい方を除く。region の要素は比べない。
- 原則 2：category pattern の要素だけ。
- 原則 3：category convention・context の要素。

## bird（20 枚）

| 要素 | 原則 | 根拠の数値 |
|---|---|---|
| wings | 1 | wing_feathers との IoU が 0.9 以上の画像 18/20（両方にマスク 20 枚、IoU 平均 0.95、平均の面積 wings 15101 < wing_feathers 15383 px） |
| tail_feathers | 1 | tail との IoU が 0.9 以上の画像 17/20（両方にマスク 20 枚、IoU 平均 0.96、平均の面積 tail_feathers 4247 < tail 4507 px） |
| feathers | 2 | category pattern（質感） |
| branch | 3 | category context |
| flying_pose | 3 | category convention |
| standing_pose | 3 | category convention |

4 クラスの下書き（include false）との違い：今回だけ除く：wings（原則 1）、下書きだけ除く：wing_feathers

## cat（20 枚）

| 要素 | 原則 | 根拠の数値 |
|---|---|---|
| fur_markings | 2 | category pattern（質感） |
| whiskers | 3 | category convention。線状で SAM 3 の領域にならない |
| fur | 3 | category convention |
| bowtie | 3 | category context |

4 クラスの下書き（include false）との違い：下書きだけ除く：claws

## dog（20 枚）

| 要素 | 原則 | 根拠の数値 |
|---|---|---|
| fur_markings | 2 | category pattern（質感） |
| fur | 3 | category convention |
| collar | 3 | category context |
| whiskers | 3 | category convention。線状で SAM 3 の領域にならない |

4 クラスの下書き（include false）との違い：なし

## lion（20 枚）

| 要素 | 原則 | 根拠の数値 |
|---|---|---|
| claws | 1 | paws との IoU が 0.9 以上の画像 13/20（両方にマスク 18 枚、IoU 平均 0.87、平均の面積 claws 2824 < paws 3149 px） |
| tail_tuft | 1 | tail との IoU が 0.9 以上の画像 14/20（両方にマスク 17 枚、IoU 平均 0.93、平均の面積 tail_tuft 1790 < tail 1899 px） |
| whiskers | 3 | category convention。線状で SAM 3 の領域にならない |
| ground | 3 | category context |

4 クラスの下書き（include false）との違い：なし

## elephant（20 枚）

| 要素 | 原則 | 根拠の数値 |
|---|---|---|
| wrinkles | 2 | category pattern（質感） |

前回の案（原則 1・2）との違い：なし

## fish（20 枚）

| 要素 | 原則 | 根拠の数値 |
|---|---|---|
| scales | 2 | category pattern（質感） |
| markings | 2 | category pattern（質感） |
| water_environment | 3 | category context |

前回の案（原則 1・2）との違い：なし

## airplane（20 枚）

| 要素 | 原則 | 根拠の数値 |
|---|---|---|
| horizontal_stabilizers | 1 | tail との IoU が 0.9 以上の画像 11/20（両方にマスク 16 枚、IoU 平均 0.87、平均の面積 horizontal_stabilizers 1588 < tail 1807 px） |

前回の評価画像での案（原則 1・2）との違い：前回だけ：vertical_stabilizer（原則 1）

## bicycle（20 枚）

| 要素 | 原則 | 根拠の数値 |
|---|---|---|
| saddle | 1 | seat との IoU が 0.9 以上の画像 19/20（両方にマスク 19 枚、IoU 平均 0.99、平均の面積 saddle 1256 < seat 1264 px） |

前回の評価画像での案（原則 1・2）との違い：なし

## flower（20 枚）

| 要素 | 原則 | 根拠の数値 |
|---|---|---|
| center | 1 | stamen との IoU が 0.9 以上の画像 15/20（両方にマスク 15 枚、IoU 平均 0.99、平均の面積 center 8309 < stamen 8318 px） |
| ground | 3 | category context |

前回の評価画像での案（原則 1・2）との違い：今回だけ：center（原則 1）、前回だけ：stamen（原則 1）、前回だけ：sepal（原則 1）

## guitar（20 枚）

| 要素 | 原則 | 根拠の数値 |
|---|---|---|
| fretboard | 1 | neck との IoU が 0.9 以上の画像 18/20（両方にマスク 20 枚、IoU 平均 0.95、平均の面積 fretboard 5763 < neck 6018 px） |

前回の評価画像での案（原則 1・2）との違い：なし

## horse（20 枚）

| 要素 | 原則 | 根拠の数値 |
|---|---|---|

前回の評価画像での案（原則 1・2）との違い：なし

## house（20 枚）

| 要素 | 原則 | 根拠の数値 |
|---|---|---|

前回の評価画像での案（原則 1・2）との違い：なし

## rabbit（20 枚）

| 要素 | 原則 | 根拠の数値 |
|---|---|---|
| whiskers | 3 | category convention。線状で SAM 3 の領域にならない |
| fur | 3 | category convention |
| hopping_motion | 3 | category convention |
| carrot | 3 | category context |

前回の評価画像での案（原則 1・2）との違い：なし

## teapot（20 枚）

| 要素 | 原則 | 根拠の数値 |
|---|---|---|
| decorative_pattern | 2 | category pattern（質感） |

前回の評価画像での案（原則 1・2）との違い：なし

## 原則 1 の組（IoU ≥ 0.9 の画像がある組）

| class | 組 | IoU ≥ 0.9（/20） | 両方あり | IoU 平均（両方あり） | 細かい方 | 原則 1 |
|---|---|---|---|---|---|---|
| bird | wings / wing_feathers | 18 | 20 | 0.95 | wings | ○ |
| bird | tail / tail_feathers | 17 | 20 | 0.96 | tail_feathers | ○ |
| bird | legs / feet | 3 | 20 | 0.55 | feet |  |
| cat | paws / claws | 3 | 5 | 0.73 | claws |  |
| lion | paws / claws | 13 | 18 | 0.87 | claws | ○ |
| lion | tail / tail_tuft | 14 | 17 | 0.93 | tail_tuft | ○ |
| elephant | tusks / mouth | 5 | 20 | 0.38 | tusks |  |
| fish | tail_fin / pelvic_fins | 3 | 19 | 0.57 | tail_fin |  |
| fish | dorsal_fin / pectoral_fins | 1 | 20 | 0.46 | dorsal_fin |  |
| fish | dorsal_fin / anal_fin | 3 | 20 | 0.51 | anal_fin |  |
| fish | pectoral_fins / pelvic_fins | 3 | 20 | 0.49 | pectoral_fins |  |
| fish | pectoral_fins / anal_fin | 7 | 20 | 0.65 | anal_fin |  |
| fish | pelvic_fins / anal_fin | 1 | 20 | 0.51 | anal_fin |  |
| fish | pectoral_fins / gills | 1 | 1 | 0.99 | gills |  |
| fish | pelvic_fins / gills | 1 | 1 | 0.99 | gills |  |
| airplane | tail / vertical_stabilizer | 8 | 15 | 0.73 | vertical_stabilizer |  |
| airplane | tail / horizontal_stabilizers | 11 | 16 | 0.87 | horizontal_stabilizers | ○ |
| airplane | vertical_stabilizer / horizontal_stabilizers | 10 | 14 | 0.83 | vertical_stabilizer |  |
| airplane | cockpit / windows | 1 | 10 | 0.56 | windows |  |
| bicycle | seat / saddle | 19 | 19 | 0.99 | saddle | ○ |
| flower | center / stamen | 15 | 15 | 0.99 | center | ○ |
| flower | leaf / sepal | 3 | 5 | 0.72 | sepal |  |
| guitar | neck / fretboard | 18 | 20 | 0.95 | fretboard | ○ |
| horse | muzzle / nostrils | 7 | 16 | 0.67 | nostrils |  |
| horse | muzzle / mouth | 3 | 17 | 0.53 | mouth |  |
| horse | nostrils / mouth | 3 | 14 | 0.38 | mouth |  |
| rabbit | legs / paws | 1 | 17 | 0.46 | paws |  |
| teapot | spout / spout_tip | 4 | 19 | 0.26 | spout_tip |  |
| teapot | lid / lid_knob | 2 | 19 | 0.23 | lid_knob |  |

## 目視確認用（outputs/confirm_tables_sam3/visual_check_v2.zip、35 枚）

| ファイル | 理由 |
|---|---|
| bird_wings.png | 原則 1 で除く案（相手 wing_feathers） |
| bird_tail.png | 原則 1 の相手（tail_feathers を除く案） |
| bird_feet.png | mask_verification_todo |
| bird_feathers.png | mask_verification_todo |
| bird_crest.png | mask_verification_todo / 確認用の画像でほとんど検出されない |
| bird_wing_feathers.png | mask_verification_todo / 原則 1 の相手（wings を除く案） |
| bird_tail_feathers.png | mask_verification_todo / 原則 1 で除く案（相手 tail） |
| cat_claws.png | mask_verification_todo |
| cat_whisker_pads.png | mask_verification_todo / 確認用の画像でほとんど検出されない |
| cat_fur_markings.png | mask_verification_todo |
| dog_tongue.png | mask_verification_todo |
| dog_teeth.png | mask_verification_todo / 確認用の画像でほとんど検出されない |
| dog_fur_markings.png | mask_verification_todo |
| lion_mane.png | mask_verification_todo / lion の mane |
| lion_paws.png | 原則 1 の相手（claws を除く案） |
| lion_tail.png | 原則 1 の相手（tail_tuft を除く案） |
| lion_tail_tuft.png | mask_verification_todo / 原則 1 で除く案（相手 tail） |
| lion_claws.png | mask_verification_todo / 原則 1 で除く案（相手 paws） |
| lion_jaw.png | mask_verification_todo |
| elephant_belly.png | 研究会の目視確認（uncertain） |
| fish_scales.png | 研究会の目視確認（unreliable） |
| airplane_tail.png | 原則 1 の相手（horizontal_stabilizers を除く案） |
| airplane_horizontal_stabilizers.png | 研究会の目視確認（duplicate_of） / 原則 1 で除く案（相手 tail） |
| bicycle_seat.png | 原則 1 の相手（saddle を除く案） |
| bicycle_saddle.png | 原則 1 で除く案（相手 seat） |
| flower_center.png | 原則 1 で除く案（相手 stamen） |
| flower_stamen.png | 研究会の目視確認（duplicate_of） / 原則 1 の相手（center を除く案） |
| guitar_neck.png | 原則 1 の相手（fretboard を除く案） |
| guitar_fretboard.png | 原則 1 で除く案（相手 neck） |
| guitar_tuning_pegs.png | 研究会の目視確認（unreliable） |
| guitar_pickguard.png | 研究会の目視確認（unreliable） |
| house_walls.png | 研究会の目視確認（unreliable） |
| house_garage.png | 確認用の画像でほとんど検出されない |
| house_door_knob.png | 確認用の画像でほとんど検出されない |
| teapot_decorative_pattern.png | 研究会の目視確認（unreliable） |
