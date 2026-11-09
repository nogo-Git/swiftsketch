"""Is the initial placement of the init-only runs (exp1 of tools/ablation_v2.py) that of V2?

svg_logs/svg_iter0.svg is written after the first optimizer step, so it already holds
one step of the geometry gradient in V2 and none in the init-only condition. Here the
control points are taken before the first step: the frozen code (outputs/ablation_v2/code)
runs with --num_iter 2 and a hook on SemanticStrokeAnalyzer.capture(0, shapes), which
object_sketching.py calls once right before the optimization loop, saves the points.

For the first image of each class (main_v2 order), two runs on one GPU:
    V2        the main_v2 V2 command (outputs into OUT/init_check/V2)
    InitOnly  the exp1 command (outputs into OUT/init_check/InitOnly)
both with --num_iter 2 appended. Compared: the two saved point arrays (exactly), and
svg_iter0.svg of the V2 run with that of main_v2 (exactly; it also depends on the GPU
model, given in the table). Writes OUT/init_check/summary.md.

Usage (on the host of GPU UUID):
    python tools/ablation_v2_init_check.py run UUID
    python tools/ablation_v2_init_check.py hook DUMP.npy SCRIPT ARGS...   (internal)
"""

import json
import os
import runpy
import socket
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ablation_v2 as ab  # noqa: E402

DIR = ab.OUT / "init_check"


def hook(dump, script, args):
    import numpy as np
    sys.path.insert(0, os.getcwd())
    from semantic_stroke_analysis import SemanticStrokeAnalyzer
    original = SemanticStrokeAnalyzer.capture

    def capture(self, step, shapes):
        if step == 0 and not Path(dump).exists():
            np.save(dump, np.stack([p.points.detach().cpu().numpy() for p in shapes]))
        return original(self, step, shapes)

    SemanticStrokeAnalyzer.capture = capture
    sys.argv = [script] + args
    runpy.run_path(script, run_name="__main__")


def run(uuid):
    import numpy as np
    DIR.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=uuid, HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
               PATH=str(Path(ab.PY).parent) + ":" + os.environ["PATH"])
    model = subprocess.check_output(["nvidia-smi", f"--id={uuid}", "--query-gpu=name",
                                     "--format=csv,noheader"], text=True).strip()
    seen, picks = set(), []
    for cls, target in ab.images():
        if cls not in seen:
            seen.add(cls)
            picks.append((cls, target))
    rows = []
    for cls, target in picks:
        if not ab.local_free(uuid):
            ab.log("GPU not free; stopping the check")
            break
        result = {"class": cls, "sample": target.stem, "gpu_model": model}
        for name in ("V2", "InitOnly"):
            if name == "V2":
                cmd = ab.v2_command(cls, target)
                cmd = [t.replace(str(ab.MAIN / "runs/V2_n16_s0"), str(DIR / "V2"))
                        .replace(str(ab.MAIN / "runs/_semantic_cache"), str(ab.OUT / "runs/_semantic_cache"))
                       for t in cmd]
                run_dir = DIR / "V2" / cls / target.stem / f"{target.stem}_16_strokes_V2_n16_s0"
            else:
                cmd, _ = ab.command("InitOnlyV2_n16_s0", cls, target)
                cmd = [t.replace(str(ab.OUT / "runs/InitOnlyV2_n16_s0"), str(DIR / "InitOnly")) for t in cmd]
                run_dir = DIR / "InitOnly" / cls / target.stem / f"{target.stem}_16_strokes_InitOnlyV2_n16_s0"
            dump = DIR / f"{name}_{target.stem}_init.npy"
            if not dump.exists():
                argv = [ab.PY, str(Path(__file__).resolve()), "hook", str(dump), cmd[1]] + cmd[2:] + ["--num_iter", "2"]
                with (DIR / f"{name}_{target.stem}.log").open("w") as out:
                    code = subprocess.run(argv, cwd=ab.CODE / "ControlSketch", env=env,
                                          stdout=out, stderr=subprocess.STDOUT).returncode
                result[f"{name}_returncode"] = code
            result[f"{name}_run_dir"] = str(run_dir)
        a, b = DIR / f"V2_{target.stem}_init.npy", DIR / f"InitOnly_{target.stem}_init.npy"
        result["init_points_equal"] = bool(a.exists() and b.exists() and np.array_equal(np.load(a), np.load(b)))
        mine = Path(result["V2_run_dir"]) / "svg_logs/svg_iter0.svg"
        ref = ab.MAIN / f"runs/V2_n16_s0/{cls}/{target.stem}/{target.stem}_16_strokes_V2_n16_s0/svg_logs/svg_iter0.svg"
        result["v2_svg_iter0_equal_main_v2"] = mine.exists() and mine.read_bytes() == ref.read_bytes()
        claim = ab.MAIN / f"dist/claims/V2_n16_s0__{target.stem}/info"
        result["main_v2_gpu_model"] = (dict(x.split("=", 1) for x in claim.read_text().splitlines()).get("model")
                                       if claim.exists() else "?")
        rows.append(result)
        ab.log(json.dumps(result, ensure_ascii=False))
        (DIR / "results.json").write_text(json.dumps(rows, indent=2, ensure_ascii=False) + "\n")
    lines = ["# 初期配置の一致（最適化の前の制御点）", "",
             f"GPU：{socket.gethostname()} {uuid}（{model}）。--num_iter 2 で実行し、最初の更新の前の制御点を保存。", "",
             "| 画像 | V2 と初期配置のみの制御点 | V2 の svg_iter0 と main_v2 の一致 | main_v2 の GPU |", "|---|---|---|---|"]
    for r in rows:
        lines.append(f"| {r['class']}/{r['sample']} | {'一致' if r['init_points_equal'] else '不一致'} | "
                     f"{'一致' if r['v2_svg_iter0_equal_main_v2'] else '不一致'} | {r['main_v2_gpu_model']} |")
    (DIR / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    if sys.argv[1] == "hook":
        hook(sys.argv[2], sys.argv[3], sys.argv[4:])
    elif sys.argv[1] == "run":
        run(sys.argv[2])
    else:
        raise SystemExit(__doc__)
