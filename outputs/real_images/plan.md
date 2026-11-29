# 実画像での評価：計画（2026-11-29 16:15）

研究会の意見を受けて、評価画像（SDXL、背景が単純で対象が中央）ではなく実写の画像で、提案手法（V2）と ControlSketch（CS）がどうなるかを確かめる．

## 0. 調べて分かったこと

- サーバーに実写の画像のデータセット（COCO・ImageNet・Open Images・VOC）はない → **COCO 2017 val** を使う．
- 評価画像の 10 クラスは airplane・bicycle・elephant・fish・flower・guitar・horse・house・rabbit・teapot．
  - **COCO にあるのは airplane・bicycle・elephant・horse の 4 つだけ**（fish・flower・guitar・house・rabbit・teapot は COCO の 80 カテゴリにない）．
  - 依頼文の cat・dog・bird は評価画像の 10 クラスには入っていない．ただし V2 の要素の表（configs/element_weights_v2/{cat,dog,bird}.json）があり V2 を回せる．SDXL での比べる相手は取り分けの画像（outputs/opt_compare の V2・CS）になる．
  - → **主：airplane・bicycle・elephant・horse（評価画像と同じクラス、SDXL の評価画像と直接比べる）**．**副：cat・dog・bird**（時間があれば．主が終わってから）．

## 1. 画像の選び方（絵を見る前に決める）

COCO 2017 val の instances 注釈（CC BY 4.0）から、クラスごとに次をすべて満たす画像を候補にする．

1. 画像のライセンスが **CC BY 2.0（license id 4）**．足りなければ「No known copyright restrictions（7）」「United States Government Work（8）」を足し、その旨を記録する（NC・ND・SA は使わない）．
2. そのクラスのインスタンスが **ちょうど 1 つ**（iscrowd 0）．
3. そのインスタンスのマスクの面積が **画像の 15% 以上**．
4. 外接矩形が **画像の端から 2% 以上離れている**（端で切れていない）．
5. 外接矩形の中心付近で、ほかのカテゴリのインスタンスが対象の外接矩形の 30% 以上を覆っていない（対象が 1 つだけ大きく写っている）．
6. §2 の正方形の切り抜きが画像の中に収まる．

候補から `random.Random("real-images-20261129-<class>").sample(sorted(候補), 7)` で 7 枚を選び、前から順に使う．§2 の前景マスクで物体が 1 つにならない画像（SDXL のデータ作りと同じ判定）は飛ばし、5 枚に達したら止める．飛ばした画像と理由も記録する．

ライセンスと出典：画像ごとに COCO の image id・file_name・coco_url・flickr_url・license（名前と URL）を `outputs/real_images/sources.csv` に書く．

## 2. 前処理（評価画像と同じ形にそろえる）

評価画像（SDXL_samples/*.npz）は 512 px の正方形で、物体の外接矩形の長い辺が画像の 0.87（中央値、50 枚）、中心はほぼ画像の中央．

1. **切り抜き**：COCO のマスクの外接矩形を中心にした正方形．一辺＝外接矩形の長い辺 / 0.87．画像からはみ出す場合は、外接矩形を含んだまま中心をずらし、それでも収まらなければ一辺を長い辺 / 0.95 まで縮める．収まらない画像は候補から外す（§1 の 6）．
2. **解像度**：1024 px に拡大・縮小（SDXL の生成と同じ大きさ）し、マスク・アテンションマップはここで作る．npz の保存は make_sdxl_data.py の save_compressed_npz と同じ（image は 512 の JPEG、mask・attn_map は 512 に補間）．
3. **前景マスク**：make_sdxl_data.py と同じ briaai/RMBG-1.4（1024 入力、0.5 で二値化）．物体の数の判定（cv2 の外側の輪郭が 1 つ）も同じ．
4. **キャプション**：make_sdxl_data.py と同じ BLIP-2（Salesforce/blip2-opt-2.7b）を、マスクを掛けて背景を白にした画像に．
5. **アテンションマップ**：SDXL の評価画像は、生成したときの cross-attention（プロンプト中の物体名の語、0〜1 に正規化）．実画像には生成の過程がないので、ControlSketch に元からある実画像向けの経路（painter_params.py の diffusion_attn）を使う：SDXL での **DDIM inversion**（50 ステップ）→ 反転した潜在から作り直すときの物体名の語の cross-attention．
   - 違いが 2 つある：プロンプト（SDXL の評価画像は "A highly detailed wide shot image of one {obj}, ..." / diffusion_attn は "a portrait of a {obj}"）と、diffusion_attn は最後に 2 乗する．
   - **先に確かめてから決める**：評価画像 10 枚（各クラス 1 枚）に DDIM inversion をかけ、保存済みのアテンションマップ（生成時のもの）との相関を、プロンプト 2 通り × 2 乗の有無で比べる．最も近い組み合わせを実画像に使い、記録する．
6. **COCO のマスク**は参考として npz とは別に保存する（coco_mask.png）．

## 3. 生成

- V2：outputs/main_v2 と同じコマンド（ControlSketch/object_sketching_table_v2.py、d0b、beta 0.5、--zero_order interior、SAM 3 は実行中に取って cache に置く、--save_svg_in_dict 0）．
- CS：outputs/main_v2 の比べる相手と同じ（object_sketching.py、--init_placement kmeans、geo の重み 0）．
- n = 16・24・32、乱数 0．時間があれば乱数 1・2．
- 参考：SwiftSketch の (iii) 500 と final_report の F1（CLIP の特徴を足して、生成は数秒）．
- 既存のスクリプトは変えず、新しいファイル（tools/real_images.py、ジョブは今のスケジューラ）で回す．作業ツリーには ControlSketch/object_sketching.py などの未コミットの変更があるが、既定値では従来と同じ動きになる（記録する）．

## 4. 評価

- F4・P4・R4（measure_edge_prf.py、TEED は新しく作る）、Recognition（element_evaluator）、DreamSim・MS-SSIM、外形の再現率・構成要素の再現率（summarize_main_v2.py と同じ定義を新しいファイルで．構成要素の輪郭は V2 n16 の SAM 3 のマスク）．
- SAM 3 で取れた要素の数（K、meta.json）を SDXL の評価画像（同じクラス）と比べる．

## 5. 報告

SDXL の評価画像（同じクラス）との差、V2 と CS の差が実画像でも保たれるか、SAM 3 が取れなかった要素の例、比較図（各クラス 2 枚：入力・SAM 3 のマスク・CS・V2）→ outputs/real_images/report.md．

## 6. 見込みの時間

- 画像の選定・ダウンロード・前処理：約 1.5 時間（注釈 241 MB、inversion は 1 枚 1〜2 分、GPU 1 枚）．
- 生成（主の 4 クラス、20 枚 × n 3 つ × 2 手法 = 120 本、1 本 約 10〜15 分）：GPU 4 枚で約 6 時間．副の 3 クラスを足すと +4.5 時間．乱数 1・2 はさらに倍．
- 評価：約 1〜2 時間．
- GPU が空いていれば、主の結果は 11/30 の朝〜昼．

## 7. コメント（comments.md、16:25 受領）を受けた変更

- **7 クラス（各 5 枚）を主にする**：airplane・bicycle・elephant・horse・cat・dog・bird．選定はすでに §1 の規則で 7 クラスとも行った（candidates.json．val2017 だけでは足りず train2017 も使った、§8）．
- SwiftSketch の結果は **学習クラス（SwiftSketch の学習 6 クラスに入る elephant・cat・dog・bird）** と **評価だけのクラス（airplane・bicycle・horse）** に分けて集計する．
  - 注：elephant も SwiftSketch の学習クラス（bird・cat・dog・elephant・fish・lion）に入る．
- SAM 3 は、実画像の元の解像度（COCO の切り抜きの画素のまま）でかけた場合と、512 px（今の V2 の入力）の場合を比べる．取れた要素の数とマスクを比べる．スケッチの生成は 512 px のまま．

## 8. 選定の結果と規則の変更（16:20）

- val2017 だけでは、規則を満たす画像がクラスごとに 0〜2 枚しかなかった．同じ注釈の train2017 にも広げた．val の候補を先に、次に train の候補を、それぞれ決まった乱数で並べて先頭から使う．
- airplane・bicycle は横に長く、正方形がはみ出す．はみ出した部分は白で埋める（最適化と SAM 3 の前に背景は白くなるため）．白で埋めた画像は candidates.json の pad に記録した．
- bicycle は候補が 6 枚だけ（ライセンス 4・7・8 を合わせて）．ほかは 7 枚．すべて CC BY 2.0（sources.csv）．

## 9. アテンションマップの作り方の決定（16:35）

評価画像 10 枚（各クラス 1 枚）に DDIM inversion をかけ、保存済みの生成時のアテンションマップとの相関（512 px、画素ごと）を比べた（attncheck/variant_*.json、図は attncheck/*.png）．

| 作り方 | 相関の平均 | 最小 | 1 枚の時間 |
|---|---|---|---|
| A：make_sdxl_data.py と同じ取り方（attn_utils のフック＝最後のステップ・層の平均、同じプロンプト、物体名の語）を、DDIM inversion からの作り直しに | **0.986** | 0.98 | 21 秒 |
| B：ControlSketch の実画像向けの経路（diffusion_attn、"a portrait of a {obj}"、全ステップ、2 乗なし） | 0.946 | 0.87 | 24 秒 |
| B：同、2 乗あり（ControlSketch そのまま） | 0.935 | 0.86 | 24 秒 |

→ **A を使う**（生成時のマップをほぼ再現する）．

## 10. 前処理の結果と追加の決まり（17:05）

- 最初の候補 43 枚のうち 21 枚が、RMBG のマスクが 1 つの塊にならず（SDXL のデータ作りと同じ判定）飛ばされた．実写の背景では RMBG のマスクが小さな塊に分かれやすい．
- 足りないクラスのために、候補を最後まで順に使い、それでも足りないクラスだけ条件を段階的にゆるめる：段階 0（面積 15%・端から 2%）→ 段階 1（面積 10%）→ 段階 2（端から 1%）．段階 0 の順番は最初の選定と同じ（candidates_first.json と一致を確認）．画像は前処理のときに必要な分だけ落とす．
- 目で見ると、RMBG のマスクには人（飛行機・象に乗っている人）が入ることや、猫ではなく背景の床を覆うこと（cat_239323）がある．作り方は評価画像と同じまま変えず、COCO のマスクとの IoU を画像ごとに記録する．集計は「全部」と「IoU 0.5 未満を前景マスクの失敗として除いたもの」の 2 通りを出す．
