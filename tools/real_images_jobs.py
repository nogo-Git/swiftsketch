"""Jobs of the V2 / ControlSketch sketches of the real photos (outputs/real_images/plan.md §3) for the auto_improve
scheduler: one job per (method, image, seed) running n = 16, 24, 32 in turn (V2's first run computes SAM 3 and caches
it; the later runs reuse it). The commands are those of outputs/main_v2 (ControlSketch/run_main_v2_dist.sh write_jobs
-> run_v2_chain.sh run_one: V2 = object_sketching_table_v2.py d0b, CS = object_sketching.py kmeans, no geometry).
A finished run (final_svg.svg present) is skipped, so a requeued job resumes.

    python tools/real_images_jobs.py queue CLASS[,CLASS...] SEED PRIO

Outputs: outputs/real_images/runs/<V2|KM>_n<n>_s<seed>/<class>/<name>/<name>_<n>_strokes_<tag>/
"""

import json
import shlex
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
OUT = REPO / "outputs/real_images"
Q = REPO / "outputs/auto_improve/jobs/queue"
ENV = "/mnt/cggfs01disk/takei/miniconda3/envs/mysketch_env"
SAM3_PY = "/mnt/cggfs01disk/takei/miniconda3/envs/sam3_env/bin/python"
COMMON = "--save_svg_in_dict 0 --annotate_clip_score 0"
V2 = ("object_sketching_table_v2.py --zero_order interior {common} --init_placement semantic --semantic_parts auto "
      "--semantic_segmenter sam3 --sam3_python {sam3} --sam3_confidence_threshold 0.3 --semantic_fallback error "
      "--geo_anchor_weight 0 --geo_hold 0.2 --element_candidates commonsketch --candidate_filter all "
      "--use_caption false --element_source all --weight_source table --instance_floor per_element "
      "--outline_budget_ratio 0.5 --union_area_check true --duplicate_mask_iou 0.9 "
      "--commonsketch_elements_path /home/takei/sketch/sea/data/CommonSketch/metadata/commonsense_elements.json "
      "--cache_dir {cache}")
KM = ("object_sketching.py {common} --init_placement kmeans --geo_pos_weight 0 --geo_cov_weight 0 "
      "--geo_tan_weight 0 --grad_log false")


def one(method, cls, npz, n, seed):
    tag = f"{method}_n{n}_s{seed}"
    name = f"{npz.stem}_{n}_strokes_{tag}"
    out = OUT / "runs" / tag / cls
    body = (V2 if method == "V2" else KM).format(common=COMMON, sam3=SAM3_PY, cache=OUT / "runs/_semantic_cache")
    cmd = (f"python {body.split(' ', 1)[0]} --target {npz} --output_dir {out} --wandb_name {name} --num_strokes {n} "
           f"--seed {seed} --object_name {cls} {body.split(' ', 1)[1]}")
    return f"{{ [ -s {out / npz.stem / name / 'final_svg.svg'} ] || {cmd}; }}"


def queue(classes, seed, prio):
    n_jobs = 0
    for cls in classes:
        for npz in sorted((OUT / "data" / cls).glob("*.npz")):
            for method in ("V2", "KM"):
                steps = " && ".join(one(method, cls, npz, n, seed) for n in (16, 24, 32))
                cmd = (f"cd {REPO}/ControlSketch && export PATH={ENV}/bin:$PATH HF_HUB_OFFLINE=1 "
                       f"TRANSFORMERS_OFFLINE=1 && {steps}")
                name = f"ri_{method}_{npz.stem}_s{seed}"
                (Q / f"{prio}_{name}.json").write_text(json.dumps({"name": name, "prio": prio, "cmd": cmd}, indent=1))
                n_jobs += 1
    print(n_jobs, "jobs")
    return 0


if __name__ == "__main__":
    sys.exit(queue(sys.argv[2].split(","), int(sys.argv[3]), int(sys.argv[4])))
