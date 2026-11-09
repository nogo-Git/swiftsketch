# 作業 8：人の確認（120 本）を反映した結果

- **判定**：`judge_check_filled.csv`（120 本、f001〜f120、T 59・L 61・A 0）。`for_judge/judge_check.csv` は変えていません。
- **集計**：次の 2 つのスクリプトの出力です。
  - `python tools/tangle_fix_random20_check.py summarize_check outputs/tangle_fix/analysis/blind_random20/judge_d640_filled.csv outputs/tangle_fix/analysis/blind_random20/human_check2/judge_check_filled.csv` → `summary_check.md`
  - `python tools/tangle_fix_random20_check2_extra.py`（引数は同じ）→ `summary_check_extra.md`（クラス別の値と、note の内訳）

## Claude の判定のうち、人が T とした割合
| 手法 | Claude の T → 人も T | Claude の A → 人が T | Claude の L → 人が T |
|---|---|---|---|
| V2 | 18/30（60%） | 7/15（47%） | 1/15（7%） |
| ControlSketch | 25/30（83%） | 8/15（53%） | 0/15（0%） |

Claude は、V2 の線を T と判定しすぎていました（V2 の T の 40% は、人の判定では L）。ControlSketch の T は、全 32 本のうち 30 本を確認しています。

## 補正した本物の絡まり（本/画像、20 枚）
| 手法 | Claude の T | 補正後 C（T と A を補正） | C+L（L から漏れた分も加える） |
|---|---|---|---|
| V2 | 3.80 | 3.05 | 3.75 |
| ControlSketch | 1.60 | 3.01 | 3.01 |

V2 − ControlSketch の差（画像と確認の標本の二段のブートストラップ、10,000 回）：
- C：+0.04（95% 区間 −1.30〜+1.43）
- C+L：+0.74（95% 区間 −1.01〜+2.77）

## クラス別（参考）
割合は、手法全体のものを当てはめています。クラスごとの確認の本数が少ないため、クラス別の割合は推定していません。

| クラス | V2（補正後） | ControlSketch（補正後） | 差 |
|---|---|---|---|
| cat | 2.15 | 2.34 | −0.19 |
| dog | 2.92 | 3.86 | −0.94 |
| elephant | 2.17 | 3.01 | −0.84 |
| lion | 4.96 | 2.84 | +2.12 |

## 人の note
- 「別の足」の 4 本は、すべて V2 でした（Claude の判定は A 1、L 3）。
- 「不自然な線」の 3 本は、V2 2 本（Claude の判定は A 1、T 1）と ControlSketch 1 本（Claude の判定は A）でした。
- 人はどちらも L と判定しています。

## 分かったこと
- Claude の判定だけで見えていた差（V2 3.80 対 ControlSketch 1.60）は、補正するとほぼ消えます（3.05 対 3.01）。理由は 2 つです。
  - Claude は、V2 の線を T と判定しすぎていた（V2 の T の 40% が L）。
  - ControlSketch では、本物の絡まりの一部が A に入っていた（ControlSketch の A 63 本の約半分が T）。
- 本物の絡まりは、V2 にも ControlSketch にも 1 枚あたり約 3 本（16 本中、約 19%）あります。この 20 枚では、V2（幾何損失）に固有とは言えません。
  - ただし lion では、V2 の方が多い傾向があります（+2.1 本/画像。手法全体の割合を当てはめた参考値です）。
- 「別の足」（輪郭に沿うが別の脚に移った線）は、確認した範囲では V2 だけに出ました（4 本）。絡まりとは別の、V2 の初期配置から最適化で起きる問題の可能性があります。
- 限界
  - 20 枚、各手法 320 本です。人の確認は、手法ごとに T 30・A 15・L 15 本の標本です。
  - 補正は、Claude の判定ごとの割合を、手法全体で一定とみなしています。
  - Claude の L から漏れた T（V2 1/15）は、15 本からの推定で幅が大きいです。
