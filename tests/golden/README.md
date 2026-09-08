`elephant_2_16_iter20.npy` contains the 16 × 4 × 2 float32 control points
from `final_svg.svg` produced by prechange revision `a50ca7d` on 2026-09-08.
The array is 512 bytes; the NPY file including its header is 640 bytes.

Generation used Python 3.9.19 (`mysketch_env`), the existing elephant_2
semantic cache (hash `09205c4ce7f23c30dac1df7ea870a8b51ab42def9530a4467543567376271ad9`),
seed 0, 16 strokes, 20 iterations, and the geo flags in
`ControlSketch/run_geo_sdxl_shard.sh`. Logging was enabled with interval 1.
The optimization loop performs 21 updates because its end is inclusive.
Coordinates include the existing final stroke sorting and inverse reframe.
The first baseline run completed sketch generation but failed afterward
because ffmpeg was absent from PATH; the independent prechange repeat
completed with the conda bin directory on PATH.

**Known limitation:** the requested GPU tolerance (`atol=1e-3, rtol=1e-4`)
does not hold on this host even between two runs of the prechange code.
The opt-in test intentionally retains the specified tolerance and reports
a failure; do not regenerate the golden from the changed implementation to
make it pass. See `docs/element_recovery_results.md` for measurements.
