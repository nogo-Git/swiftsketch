# 下書きの表の SAM3（学習画像、各クラスの最初の 20 枚）

## 要素ごとの検出

| class | element | category | include（下書き） | score > 0.3 | マスクが残った | 平均 score |
|---|---|---|---|---|---|---|
| bird | head | region | True | 20/20 | 20/20 | 0.781 |
| bird | beak | part | True | 20/20 | 20/20 | 0.867 |
| bird | eyes | part | True | 20/20 | 20/20 | 0.778 |
| bird | body | region | True | 20/20 | 14/20 | 0.778 |
| bird | wings | part | True | 20/20 | 20/20 | 0.772 |
| bird | tail | part | True | 20/20 | 20/20 | 0.875 |
| bird | legs | part | True | 20/20 | 20/20 | 0.838 |
| bird | feet | part | True | 20/20 | 20/20 | 0.782 |
| bird | feathers | pattern | False | 16/20 | 16/20 | 0.317 |
| bird | branch | context | False | 1/20 | 1/20 | 0.042 |
| bird | crest | part | True | 0/20 | 0/20 | 0.000 |
| bird | wing_feathers | part | False | 20/20 | 20/20 | 0.751 |
| bird | tail_feathers | part | False | 20/20 | 20/20 | 0.500 |
| bird | flying_pose | convention | False | 20/20 | 4/20 | 0.859 |
| bird | standing_pose | convention | False | 20/20 | 4/20 | 0.863 |
| cat | head | region | True | 20/20 | 20/20 | 0.858 |
| cat | ears | part | True | 20/20 | 20/20 | 0.809 |
| cat | eyes | part | True | 20/20 | 20/20 | 0.853 |
| cat | nose | part | True | 20/20 | 19/20 | 0.824 |
| cat | mouth | part | True | 20/20 | 18/20 | 0.462 |
| cat | whiskers | convention | False | 16/20 | 16/20 | 0.322 |
| cat | body | region | True | 20/20 | 1/20 | 0.763 |
| cat | legs | part | True | 16/20 | 16/20 | 0.477 |
| cat | paws | part | True | 17/20 | 17/20 | 0.726 |
| cat | tail | part | True | 14/20 | 14/20 | 0.640 |
| cat | fur | convention | False | 0/20 | 0/20 | 0.000 |
| cat | claws | part | False | 5/20 | 5/20 | 0.107 |
| cat | whisker_pads | part | True | 0/20 | 0/20 | 0.000 |
| cat | fur_markings | pattern | False | 0/20 | 0/20 | 0.000 |
| cat | bowtie | context | False | 0/20 | 0/20 | 0.000 |
| dog | head | region | True | 20/20 | 20/20 | 0.784 |
| dog | ears | part | True | 20/20 | 20/20 | 0.919 |
| dog | eyes | part | True | 20/20 | 20/20 | 0.710 |
| dog | nose | part | True | 20/20 | 20/20 | 0.859 |
| dog | mouth | part | True | 20/20 | 20/20 | 0.676 |
| dog | body | region | True | 20/20 | 6/20 | 0.873 |
| dog | legs | part | True | 18/20 | 18/20 | 0.570 |
| dog | tail | part | True | 10/20 | 10/20 | 0.397 |
| dog | paws | part | True | 17/20 | 17/20 | 0.635 |
| dog | tongue | part | True | 10/20 | 10/20 | 0.288 |
| dog | fur | convention | False | 9/20 | 1/20 | 0.247 |
| dog | collar | context | False | 10/20 | 10/20 | 0.442 |
| dog | whiskers | convention | False | 0/20 | 0/20 | 0.000 |
| dog | teeth | part | True | 2/20 | 0/20 | 0.034 |
| dog | fur_markings | pattern | False | 2/20 | 1/20 | 0.033 |
| lion | head | region | True | 20/20 | 20/20 | 0.802 |
| lion | mane | part | True | 20/20 | 20/20 | 0.757 |
| lion | eyes | part | True | 20/20 | 20/20 | 0.712 |
| lion | nose | part | True | 20/20 | 20/20 | 0.826 |
| lion | mouth | part | True | 20/20 | 20/20 | 0.674 |
| lion | ears | part | True | 20/20 | 20/20 | 0.802 |
| lion | body | region | True | 20/20 | 18/20 | 0.761 |
| lion | legs | part | True | 20/20 | 20/20 | 0.755 |
| lion | paws | part | True | 20/20 | 20/20 | 0.822 |
| lion | tail | part | True | 18/20 | 18/20 | 0.751 |
| lion | tail_tuft | part | False | 17/20 | 17/20 | 0.546 |
| lion | claws | part | False | 16/20 | 16/20 | 0.363 |
| lion | whiskers | convention | False | 13/20 | 13/20 | 0.245 |
| lion | jaw | part | True | 11/20 | 11/20 | 0.230 |
| lion | ground | context | False | 0/20 | 0/20 | 0.000 |

## 重なりそうな組の IoU（両方にマスクがある画像の平均）

| class | pair | 両方あり | 平均 IoU | IoU ≥ 0.9（重複として除かれる） |
|---|---|---|---|---|
| bird | tail/tail_feathers | 20/20 | 0.958 | 17 |
| bird | wings/wing_feathers | 20/20 | 0.951 | 18 |
| lion | tail/tail_tuft | 17/20 | 0.955 | 15 |

## 物体のマスクを覆う割合

| class | element | マスクあり | 平均（マスクありの画像） | 平均（なしを 0） |
|---|---|---|---|---|
| bird | feathers | 16/20 | 0.408 | 0.326 |
| cat | fur_markings | 0/20 | nan | 0.000 |
| dog | fur_markings | 1/20 | 0.891 | 0.045 |

## 配分（外形から 4 px 以内を除いた後の要素数 K と、K のうち 0 本の要素数、画像の平均）

| class | n | K の平均（最小〜最大） | 0 本の平均 | 0 本が 1 つ以上の画像 |
|---|---|---|---|---|
| bird | 16 | 7.05（5〜9） | 0.10 | 2/20 |
| bird | 24 | 7.05（5〜9） | 0.00 | 0/20 |
| bird | 32 | 7.05（5〜9） | 0.00 | 0/20 |
| cat | 16 | 7.35（5〜9） | 0.10 | 2/20 |
| cat | 24 | 7.35（5〜9） | 0.00 | 0/20 |
| cat | 32 | 7.35（5〜9） | 0.00 | 0/20 |
| dog | 16 | 7.95（6〜10） | 0.40 | 6/20 |
| dog | 24 | 7.95（6〜10） | 0.00 | 0/20 |
| dog | 32 | 7.95（6〜10） | 0.00 | 0/20 |
| lion | 16 | 10.20（9〜11） | 2.20 | 20/20 |
| lion | 24 | 10.20（9〜11） | 0.00 | 0/20 |
| lion | 32 | 10.20（9〜11） | 0.00 | 0/20 |
