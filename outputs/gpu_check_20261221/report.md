# 12/21 の GPU 入れ替え後の構成と合格リスト（2026-12-21 Claude Code）

調査 12:30（`survey/survey_npalgpu*.txt`、比較 `survey/compare.txt`）。元は 10/26 の調査（`~/gpu_survey_20261026/`）。

## 結論

- npalgpu01：A6000（5f6db825）が抜け、**新しい RTX PRO 6000 Blackwell（0da3606f）が GPU 0 に入った**。Ada は GPU 0 → 1 に番号だけ変わった
- npalgpu06：2080 Ti 1 枚（ea830016）が抜け、**01 にあった A6000（5f6db825）が GPU 1 に入った**
- ほかの変化：npalgpu02 のドライバが 570.211.01 / CUDA 12.8 → 580.178.04 / 13.0（02 は 12 日前に再起動）。GPU は同じ
- 確認：npalgpu01 の Ada は合格（hostcheck・SwiftSketch とも）。新しい Blackwell は今の環境で動かない（sm_120）
- **npalgpu06 は 12:43 ごろから到達できない**（ping も ssh も No route to host）。06 の 3 枚の hostcheck は途中（2001 回中 504〜703 回）で止まり、未判定
- 新しい合格リスト：`ControlSketch/output_v2_logs/dist/hostcheck_pass_20261221.txt`（15 枚）と `gpu_pool_20261221.txt`（host uuid の 2 列）

## 構成（12/21 12:30）

| ホスト | GPU | 型番 | メモリ | UUID（先頭） | 使用中 |
|---|---|---|---|---|---|
| 01 | 0 | RTX PRO 6000 Blackwell Max-Q（新） | 96 GB | 0da3606f | - |
| 01 | 1 | RTX 6000 Ada | 48 GB | 1962d456 | - |
| 01 | 2 | RTX PRO 6000 Blackwell Max-Q | 96 GB | 3d873382 | hakam |
| 01 | 3 | RTX PRO 6000 Blackwell Max-Q | 96 GB | 182ed67e | hakam |
| 06 | 0 | GeForce RTX 2080 Ti | 11 GB | bd3b4f18 | - |
| 06 | 1 | RTX A6000（01 から移動） | 48 GB | 5f6db825 | - |
| 06 | 2 | Quadro RTX 8000 | 48 GB | 08055e96 | uwe |
| 06 | 3 | Quadro RTX 8000 | 48 GB | f921110d | - |

| ホスト | ドライバ / CUDA | 変化 |
|---|---|---|
| 01 | 580.178.04 / 13.0 | GPU の入れ替え（上） |
| 02 | 580.178.04 / 13.0 | ドライバのみ（10/26 は 570.211.01 / 12.8） |
| 03・08・09 | 580.178.04 / 13.0 | なし |
| 05・07 | 570.211.01 / 12.8 | なし |
| 06 | 570.195.03 / 12.8 | GPU の入れ替え（上）。12:43 から停止 |
| 04 | - | 撤去のまま（No route to host） |

ほかのホストの使用状況（12:30）：uwe が 02/2・02/3・03/1・03/2・08/0・08/2・09/1・09/2 を使用。

## 変わった GPU（UUID で照合）

| UUID（先頭） | 型番 | 10/26 | 12/21 |
|---|---|---|---|
| 0da3606f | RTX PRO 6000 Blackwell | なし | 01 / GPU 0 |
| 1962d456 | RTX 6000 Ada | 01 / GPU 0 | 01 / GPU 1 |
| 5f6db825 | RTX A6000 | 01 / GPU 1 | 06 / GPU 1 |
| ea830016 | GeForce RTX 2080 Ti | 06 / GPU 1 | なし |

## 確認の結果

hostcheck：10/26 と同じ `run_v2_dist.sh check`（PosOnly n16 airplane_3）。作業ツリーに 11/6 からの未コミットの変更があり、`run_v2_dist.sh` はコミットが一致しないと動かないので、10/26 と同じコミット 0115e1d の worktree（`~/sketch/swiftsketch_hostcheck_20261221`）から動かした。判定は 10/27 の v3 の基準そのまま（`hostcheck/judge.py`、`hostcheck/judge.txt`）。

| GPU | hostcheck | pos / geo / sds（基準 0.238 / 0.240 / 0.532） | 1 段目 | 秒 |
|---|---|---|---|---|
| 01/1 Ada 1962d456 | 合格 | 0.080 / 0.079 / 0.134 | 一致 | 647 |
| 06/1 A6000 5f6db825 | 未判定（06 停止） | - | - | - |
| 06/0 2080 Ti bd3b4f18 | 未判定（06 停止） | - | - | - |
| 06/3 RTX 8000 f921110d | 未判定（06 停止） | - | - | - |
| 01/0 Blackwell 0da3606f | 除外（torch：no kernel image、sm_120） | - | - | - |

SwiftSketch（`swift/swift_check.py`）：(iii) 500、n 16・32、4 枚、guidance 2.5。CLIP の特徴は GPU の fp16。学習は (iii) 500 から 20 ステップ（batch 8）。差は基準 07/1 A5000（e01a743a）との比較（`swift/compare_ref_npalgpu07_A5000_e01a743a_r1.md`）。

| GPU | 生成の差 max / mean (px, 512) | 精製後 max / mean | 特徴の差 | 学習 損失の差 max | 重みの差 max |
|---|---|---|---|---|---|
| 07/1 A5000（同じ GPU の 2 回目） | 0 / 0 | 0 / 0 | 0 | 0.0030 | 4.6e-4 |
| 02/0 A4000（合格済み、新ドライバ） | 0.014 / 1.1e-4 | 0.009 / 1.4e-4 | 0 | 0.0044 | 4.0e-4 |
| 01/1 Ada | 0.028 / 2.0e-4 | 0.016 / 2.3e-4 | 0 | 0.0051 | 4.2e-4 |

- Ada の差は合格済みの機種どうしの差と同じ大きさ（座標で最大 0.03 px）。学習の差は同じ GPU の繰り返しと同程度（学習は同じ GPU でも決定的でない）
- 1 回の所要：hostcheck 約 11 分（Ada）、SwiftSketch の確認 約 3 分

## 新しい合格リスト

`ControlSketch/output_v2_logs/dist/hostcheck_pass_20261221.txt`（host uuid model）、`gpu_pool_20261221.txt`（host uuid）。v3（10/27）から npalgpu01 の A6000 を除いた 15 枚。古いリストは変更していない。

- 01：Ada 1962d456（12/21 に再確認、合格）
- 02：A4000 ×2・A6000 ×2（ドライバが変わった。02/0 A4000 で SwiftSketch は一致。hostcheck は未実施）
- 03：A6000 ×2（11/15 以降、ほかの人に渡したもの）、07：A5000・A4000、08：A6000 ×2、09：A4000・Ada ×2・A5000（変化なし）
- 入れていない：06 の A6000・2080 Ti・RTX 8000（06 の復旧後に hostcheck が要る）、01 の Blackwell ×3（環境が非対応）

## 道具がどのリストを読むか（切り替えの提案）

| 道具 | 読むリスト | 切り替え |
|---|---|---|
| `ControlSketch/run_*_sched.sh`・`tools/run_opt_compare_sched.sh` | `gpu_pool_20261026_v2.txt`（2 列） | `POOL=…/gpu_pool_20261221.txt` |
| `tools/seen_unseen_sched*.sh` | `hostcheck_pass_20261026_v3.txt` | `POOL=…/hostcheck_pass_20261221.txt` |
| `tools/seen_unseen_gen_sched*.sh`・`seen_unseen_nfs_watch.sh` | v3（固定） | 不可 |
| `tools/memorize50.py` | `hostcheck_pass_20261026_v2.txt`（固定） | 不可 |
| `tools/tangle_*`・`cs_f1_cond.py`・`seen_unseen_swift.py` | v3（固定） | 不可 |
| `tools/auto_improve/sched.py` | `SCHED_POOL`（既定 `outputs/swiftsketch_data/pool_train.txt`） | `SCHED_POOL=…` |

- 注意：**v3 のリスト（`hostcheck_pass_20261026_v3.txt`・`gpu_pool_20261026_v3.txt`）には npalgpu01 の 2 行が残っている**（12/19 に外したのは v2 だけ）。v3 を読む道具は「npalgpu01 の A6000 5f6db825」を探すが、この GPU はもう 06 にある
- 提案：これから書く道具は合格リストを環境変数（例：`GPU_PASS_LIST`、既定 `hostcheck_pass_20261221.txt`）で受け取る。固定の Python の道具は書き換えずに、`python -c "import sys; sys.path.insert(0, 'tools'); import memorize50 as m; m.PASS = …; sys.argv = […]; m.main()"` のように定数を差し替えて起動できる
