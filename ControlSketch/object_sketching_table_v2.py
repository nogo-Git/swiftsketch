"""object_sketching_table_uniform.py with the fixed v2 class tables (configs/element_weights_v2).

The same as the table-uniform wrapper (table elements only, w_k = 1/K, --zero_order),
except that the mask verification is read from configs/element_weights_v2/
mask_verification.json instead of configs/mask_verification.json. The only difference
between the two is house/walls (unreliable there, correct here, from the visual check
on the confirmation images of 10/27); every other unreliable element is include false
in the v2 tables as well.

--element_weight_root and --noun_phrase_rules default to the v2 directory when they
are not given.

Usage: python object_sketching_table_v2.py [--zero_order table|length|interior] <object_sketching.py arguments>
"""

import runpy
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
V2 = HERE.parent / "configs/element_weights_v2"
sys.path.insert(0, str(HERE))

import element_weight_table  # noqa: E402

element_weight_table.DEFAULT_VERIFICATION_PATH = V2 / "mask_verification.json"

import object_sketching_table_uniform as table_uniform  # noqa: E402


def default_arguments(argv):
    argv = list(argv)
    if "--element_weight_root" not in argv:
        argv += ["--element_weight_root", str(V2)]
    if "--noun_phrase_rules" not in argv:
        argv += ["--noun_phrase_rules", str(V2 / "noun_phrase_rules.json")]
    return argv


if __name__ == "__main__":
    if "--zero_order" in sys.argv:
        at = sys.argv.index("--zero_order")
        table_uniform.set_zero_order(sys.argv[at + 1])
        del sys.argv[at:at + 2]
    sys.argv = default_arguments(sys.argv)
    print(f"[table_v2] zero_order={table_uniform.zero_order} "
          f"verification={element_weight_table.DEFAULT_VERIFICATION_PATH}", flush=True)
    sys.argv[0] = str(HERE / "object_sketching.py")
    runpy.run_path(sys.argv[0], run_name="__main__")
