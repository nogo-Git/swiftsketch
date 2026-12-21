基準: ref_npalgpu07_A5000_e01a743a_r1（NVIDIA RTX A5000）
| 対象 | GPU | torch | 生成 max / mean (px) | 精製後 max / mean (px) | 特徴の差 (vs 保存値) | 学習 損失の差 max | 学習後の重みの差 max |
|---|---|---|---|---|---|---|---|
| ref_npalgpu07_A5000_e01a743a_r2 | RTX A5000 | ○ | 0 / 0 | 0 / 0 | 0 | 0.00303 | 0.000457 |
| ref_npalgpu02_A4000_86a93892 | RTX A4000 | ○ | 0.014 / 0.000112 | 0.00879 / 0.000144 | 0 | 0.00437 | 0.000402 |
| npalgpu01_gpu1_RTX6000Ada_1962d456 | RTX 6000 Ada Generation | ○ | 0.0276 / 0.000204 | 0.0156 / 0.000232 | 0 | 0.00505 | 0.000421 |
| npalgpu01_gpu0_Blackwell_0da3606f | NVIDIA RTX PRO 6000 Blackwell Max-Q Workstation Edition | × CUDA error: no kernel image is available for execution on the device | - | - | - | - | - |
