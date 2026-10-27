"""Confirmation images of the eight evaluation-only classes, made as the evaluation images.

The evaluation images (SDXL_samples/<class>/<class>_<seed>.npz) come from
make_sdxl_data.py: SDXL base 1.0 (fp16, 50 steps, generator seeded per image),
the prompt and negative prompt below, the cross-attention map of the class token,
the RMBG-1.4 mask, rejection of images whose mask has more than one object or
whose box is under 20 % or over 90 % of the frame, then a BLIP-2 caption of the
masked image, saved as a compressed npz. This runs the same functions of
make_sdxl_data.py (imported, unchanged) with two differences only:

  seeds   start at SEED_START (the evaluation images used seeds 0 to 27, and
          make_sdxl_data.py always starts at 0), so no seed is shared with them
  output  confirm_data/<class>/<class>_<seed>.npz, PER_CLASS images per class

A rejected seed is appended to OUT/<class>/rejected.txt and a kept one is its npz,
so a class resumes at the seed after the last one tried. Workers take whole
classes through claim directories (OUT/claims/<class>), because the seeds of a
class are tried in order.

  worker --gpu UUID --host H --label L
      before every seed: if a process of another user is on the GPU, exit 3 (the
      image in progress is finished first).

Usage (by outputs/confirm_data_sched/scheduler.sh):
  CUDA_VISIBLE_DEVICES=UUID HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
      python tools/make_confirm_data.py worker --gpu UUID --host H --label L
"""

import argparse
import os
import shutil
import socket
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "tools"))
from draft_tables_sam3 import other_users_on  # noqa: E402

OUT = REPO / "confirm_data"
CLASSES = ("airplane", "bicycle", "flower", "guitar", "horse", "house", "rabbit", "teapot")
PER_CLASS = 20
SEED_START = 100000


def tried(cls):
    """(kept seeds, rejected seeds) of a class so far."""
    kept = sorted(int(p.stem.rsplit("_", 1)[1]) for p in (OUT / cls).glob(f"{cls}_*.npz"))
    path = OUT / cls / "rejected.txt"
    rejected = sorted(int(line.split()[0]) for line in path.read_text().splitlines() if line.strip()) if path.is_file() else []
    return kept, rejected


def next_seed(cls):
    kept, rejected = tried(cls)
    return max(kept + rejected + [SEED_START - 1]) + 1, len(kept)


def generate_class(cls, models, opts):
    import torch
    import make_sdxl_data as m

    pipe, masking_model, processor, model = models
    out_dir = OUT / cls
    out_dir.mkdir(parents=True, exist_ok=True)
    seed, kept = next_seed(cls)
    while kept < PER_CLASS:
        others = other_users_on(opts.gpu)
        if others:
            print(f"YIELD other users on {opts.gpu}: {','.join(others)} ({cls} {kept}/{PER_CLASS})", flush=True)
            return 3
        start = time.time()
        generator = torch.Generator(device="cuda").manual_seed(seed)
        prompt = f"A highly detailed wide shot image of one {cls}, set against a plain mesmerizing background. center"
        negative_prompt = "close up, few, multiple"
        image, attn_map = m.inference_and_extract_attn(prompt, pipe, cls, generator, negative_prompt)
        mask = m.get_mask(masking_model, image)
        reason = None
        if m.count_objects_from_tensor(mask) != 1:
            reason = "objects"
        else:
            test_mask = mask.clone()
            test_mask[test_mask < 0.5] = 0
            test_mask[test_mask >= 0.5] = 1
            x0, x1, y0, y1 = m.get_obj_bb(test_mask)
            area = (x1 - x0) * (y1 - y0)
            if area < 0.2 * 1024 ** 2 or area > 0.9 * 1024 ** 2:
                reason = "size"
        if reason:
            with (out_dir / "rejected.txt").open("a") as f:
                f.write(f"{seed} {reason}\n")
            print(f"REJECT {cls} seed {seed} ({reason})", flush=True)
            seed += 1
            continue
        masked_image = m.create_masked_image(image, mask)
        inputs = processor(masked_image, return_tensors="pt").to(m.device)
        caption = processor.batch_decode(model.generate(**inputs), skip_special_tokens=True)[0].strip()
        path = out_dir / f"{cls}_{seed}.npz"
        tmp = out_dir / f".{cls}_{seed}.tmp.npz"
        m.save_compressed_npz(str(tmp), {"image": image, "mask": mask, "attn_map": attn_map, "caption": caption})
        tmp.rename(path)
        kept += 1
        print(f"DONE {cls} seed {seed} {kept}/{PER_CLASS} {time.time() - start:.0f}s {caption!r}", flush=True)
        seed += 1
    return 0


def load_models():
    """init_moedl and the __main__ model loading of make_sdxl_data.py."""
    import make_sdxl_data as m
    from transformers import AutoModelForImageSegmentation, Blip2ForConditionalGeneration, Blip2Processor

    pipe = m.init_moedl()
    masking_model = AutoModelForImageSegmentation.from_pretrained("briaai/RMBG-1.4", trust_remote_code=True)
    masking_model.to(m.device)
    processor = Blip2Processor.from_pretrained("Salesforce/blip2-opt-2.7b")
    model = Blip2ForConditionalGeneration.from_pretrained("Salesforce/blip2-opt-2.7b").to(m.device)
    model.eval()
    return pipe, masking_model, processor, model


def worker(opts):
    sys.path.insert(0, str(REPO))
    os.chdir(REPO)
    host = socket.gethostname()
    models = None
    for cls in CLASSES:
        if next_seed(cls)[1] >= PER_CLASS:
            continue
        others = other_users_on(opts.gpu)
        if others:
            print(f"YIELD other users on {opts.gpu}: {','.join(others)}", flush=True)
            return 3
        claim = OUT / "claims" / cls
        claim.parent.mkdir(parents=True, exist_ok=True)
        try:
            claim.mkdir()
        except FileExistsError:
            continue
        (claim / "owner").write_text(f"{host} {os.getpid()} {opts.gpu}\n")
        try:
            if models is None:
                models = load_models()
            code = generate_class(cls, models, opts)
        except Exception as error:
            print(f"FAIL {cls}: {type(error).__name__}: {error}", flush=True)
            shutil.rmtree(claim, ignore_errors=True)
            return 1
        shutil.rmtree(claim, ignore_errors=True)
        if code:
            return code
    print("NOTHING_LEFT", flush=True)
    return 0


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="cmd", required=True)
    w = sub.add_parser("worker")
    w.add_argument("--gpu", required=True)
    w.add_argument("--host", default="")
    w.add_argument("--label", default="")
    sub.add_parser("status")
    opts = parser.parse_args()
    if opts.cmd == "status":
        for cls in CLASSES:
            kept, rejected = tried(cls)
            print(cls, f"{len(kept)}/{PER_CLASS}", "rejected", len(rejected))
        return 0
    return worker(opts)


if __name__ == "__main__":
    sys.exit(main())
