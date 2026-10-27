# クラスの表 v2（確定版、14 クラス）

`tools/build_tables_v2.py` で作った。元の表は bird・cat・dog・lion・elephant・fish が `configs/element_weights_draft/`、ほかの 8 クラスが `configs/element_weights/`（どちらも変えていない）。変えたのは include・reviewed・review_notes と、手で書いた 4 クラスの仮の weight（含める要素で 100 を均等に分けた）だけ。ほかの 10 クラスの weight は元の値のまま。表・一様の実行は weight を使わない。

見直しには評価画像を使っていない。各クラス 20 枚の確認用の画像（`outputs/data_split_20261027/split.json`、`confirm_data/`）での SAM 3（`outputs/confirm_tables_sam3/`）と、その重ねた画像の目視確認だけで決めた。

## 除外の原則

1. **同じ領域の要素の重複**：category part の要素どうしで、確認用の画像 20 枚のうち 11 枚以上でマスクの IoU が 0.9 以上なら、一方を除く。region の要素（body・head など）は比べない。包含の関係（cockpit / windows、muzzle / nostrils など）は、IoU が低いので対象にならない。
   - 残す方：(1) 確認用の画像でマスクが取れた枚数の多い方。(2) 同じ枚数なら、名前のより一般的な方（wing_feathers より wings、tail_feathers より tail、fretboard より neck）。
2. **質感**：category pattern の要素は除く（fur_markings・feathers・scales・markings・wrinkles・decorative_pattern）。
3. **描き方の約束・背景**：category convention・context の要素は除く（既存の 10 クラスと同じ）。whiskers は線状で SAM 3 の領域にならない。

## 目視確認の基準

原則とは別に、確認用の画像の重ねた画像で、名前の部位と違う領域を返す要素を除く。ほぼ検出されない要素は、マスクがなければ配分に影響しないので含めたままにする。

- 除く：guitar/pickguard（ボディ全体を返す画像が多い）、guitar/tuning_pegs（ヘッドが画面の外か小さく、正しいか確かめられない）、elephant/belly（腹ではなく胴の側面を返す）
- 含める：house/walls（確認用の画像では壁面を正しく返す。研究会のときの unreliable から変更）、lion/mane（部位。マスクが体全体になる画像は実行時に面積の上限で除かれる）、bird/feet、lion/jaw、dog/tongue
- 含めたまま（ほぼ検出されない）：bird/crest、cat/whisker_pads、dog/teeth、house/garage、house/door_knob
- lion/tail_tuft と airplane/horizontal_stabilizers は、目視でもそれぞれ尾全体・垂直尾翼を返していた（原則 1 で除く）。

house/walls を実際に使うには、`configs/mask_verification.json`（walls が unreliable）ではなく、このディレクトリの `mask_verification.json`（walls だけ correct に変えた写し）を読む必要がある。`ControlSketch/object_sketching_table_v2.py` がそれを読む。

## 原則 1 の組

| class | 組 | IoU ≥ 0.9（/20） | マスクの枚数 | 残す | 除く | 決め方 |
|---|---|---|---|---|---|---|
| bird | wings / wing_feathers | 18 | 20 / 20 | wings | wing_feathers | 同じ枚数で、名前のより一般的な方 |
| bird | tail / tail_feathers | 17 | 20 / 20 | tail | tail_feathers | 同じ枚数で、名前のより一般的な方 |
| lion | paws / claws | 13 | 20 / 18 | paws | claws | マスクが取れた枚数が多い方 |
| lion | tail / tail_tuft | 14 | 18 / 17 | tail | tail_tuft | マスクが取れた枚数が多い方 |
| airplane | tail / horizontal_stabilizers | 11 | 17 / 16 | tail | horizontal_stabilizers | マスクが取れた枚数が多い方 |
| bicycle | seat / saddle | 19 | 20 / 19 | seat | saddle | マスクが取れた枚数が多い方（別名どうし。枚数の差だけで決めた） |
| flower | center / stamen | 15 | 20 / 15 | center | stamen | マスクが取れた枚数が多い方 |
| guitar | neck / fretboard | 18 | 20 / 20 | neck | fretboard | 同じ枚数で、名前のより一般的な方 |

## クラスごとの除いた要素

| class | 要素 | 理由 |
|---|---|---|
| bird | feathers | 原則 2：category pattern（質感）（検出 16/20、マスク 16/20、面積の上限で除かれた 1/20） |
| bird | branch | 原則 3：category context（検出 1/20、マスク 1/20） |
| bird | wing_feathers | 原則 1：wings とのマスクの IoU が 0.9 以上の画像が 18/20。マスクが取れた枚数 wing_feathers 20、wings 20。同じ枚数で、名前のより一般的な方として wings を残す |
| bird | tail_feathers | 原則 1：tail とのマスクの IoU が 0.9 以上の画像が 17/20。マスクが取れた枚数 tail_feathers 20、tail 20。同じ枚数で、名前のより一般的な方として tail を残す |
| bird | flying_pose | 原則 3：category convention（検出 20/20、マスク 4/20、面積の上限で除かれた 16/20） |
| bird | standing_pose | 原則 3：category convention（検出 20/20、マスク 4/20、面積の上限で除かれた 16/20） |
| cat | whiskers | 原則 3：category convention。線状で SAM 3 の領域にならない（検出 16/20、マスク 16/20） |
| cat | fur | 原則 3：category convention（検出 0/20、マスク 0/20） |
| cat | fur_markings | 原則 2：category pattern（質感）（検出 0/20、マスク 0/20） |
| cat | bowtie | 原則 3：category context（検出 0/20、マスク 0/20） |
| dog | fur | 原則 3：category convention（検出 9/20、マスク 1/20、面積の上限で除かれた 8/20） |
| dog | collar | 原則 3：category context（検出 11/20、マスク 11/20） |
| dog | whiskers | 原則 3：category convention。線状で SAM 3 の領域にならない（検出 0/20、マスク 0/20） |
| dog | fur_markings | 原則 2：category pattern（質感）（検出 2/20、マスク 1/20、面積の上限で除かれた 1/20） |
| lion | tail_tuft | 原則 1：tail とのマスクの IoU が 0.9 以上の画像が 14/20。マスクが取れた枚数 tail_tuft 17、tail 18。マスクが取れた枚数が多い方として tail を残す。目視でも尾全体を返していた |
| lion | claws | 原則 1：paws とのマスクの IoU が 0.9 以上の画像が 13/20。マスクが取れた枚数 claws 18、paws 20。マスクが取れた枚数が多い方として paws を残す |
| lion | whiskers | 原則 3：category convention。線状で SAM 3 の領域にならない（検出 13/20、マスク 13/20） |
| lion | ground | 原則 3：category context（検出 0/20、マスク 0/20） |
| elephant | wrinkles | 原則 2：category pattern（質感）（検出 0/20、マスク 0/20） |
| elephant | belly | 目視確認：腹ではなく胴の側面を返す（検出 9/20、マスク 9/20） |
| fish | scales | 原則 2：category pattern（質感）（検出 20/20、マスク 20/20、面積の上限で除かれた 19/20） |
| fish | water_environment | 原則 3：category context（検出 0/20、マスク 0/20） |
| fish | markings | 原則 2：category pattern（質感）（検出 0/20、マスク 0/20） |
| airplane | horizontal_stabilizers | 原則 1：tail とのマスクの IoU が 0.9 以上の画像が 11/20。マスクが取れた枚数 horizontal_stabilizers 16、tail 17。マスクが取れた枚数が多い方として tail を残す。目視でも垂直尾翼を返していた |
| bicycle | saddle | 原則 1：seat とのマスクの IoU が 0.9 以上の画像が 19/20。マスクが取れた枚数 saddle 19、seat 20。マスクが取れた枚数が多い方（別名どうし。枚数の差だけで決めた）として seat を残す |
| flower | stamen | 原則 1：center とのマスクの IoU が 0.9 以上の画像が 15/20。マスクが取れた枚数 stamen 15、center 20。マスクが取れた枚数が多い方として center を残す |
| flower | ground | 原則 3：category context（検出 0/20、マスク 0/20） |
| guitar | fretboard | 原則 1：neck とのマスクの IoU が 0.9 以上の画像が 18/20。マスクが取れた枚数 fretboard 20、neck 20。同じ枚数で、名前のより一般的な方として neck を残す |
| guitar | tuning_pegs | 目視確認：ヘッドが画面の外か小さく、正しいマスクか確かめられない（検出 8/20、マスク 5/20） |
| guitar | pickguard | 目視確認：ボディ全体を返す画像が多い（検出 11/20、マスク 11/20） |
| rabbit | whiskers | 原則 3：category convention。線状で SAM 3 の領域にならない（検出 1/20、マスク 1/20） |
| rabbit | fur | 原則 3：category convention（検出 18/20、マスク 1/20、面積の上限で除かれた 17/20） |
| rabbit | hopping_motion | 原則 3：category convention（検出 0/20、マスク 0/20） |
| rabbit | carrot | 原則 3：category context（検出 0/20、マスク 0/20） |
| teapot | decorative_pattern | 原則 2：category pattern（質感）（検出 20/20、マスク 8/20、面積の上限で除かれた 15/20） |

要素ごとの全部の理由は各表の review_notes と `decisions.csv`。
