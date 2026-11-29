"""GPU part of the real-photo evaluation (outputs/real_images/plan.md §2). Run through the auto_improve scheduler
(CUDA_VISIBLE_DEVICES set; jobs/stop/<AI_JOB> -> save and exit 3).

    attncheck VARIANT   DDIM-inversion attention of 10 evaluation images (SDXL_samples, the first of each class)
                        compared with their stored generation-time attention -> outputs/real_images/attncheck/
        A  the hooks of ControlSketch/attn_utils.py (as make_sdxl_data.py: the last denoising step, the mean over the
           cross-attention layers), the prompt of make_sdxl_data.py, the token found by the object name; the image is
           the reconstruction from the DDIM-inverted latents (inversion.ddim_inversion, callback offset 5)
        B  painter_params.Painter.diffusion_attn as is ("a portrait of a {obj}", every step stored, token 4, squared)
    prep VARIANT        the real photos: square crop (candidates.json), 1024 px, RMBG-1.4 mask (single object check),
                        BLIP-2 caption, attention VARIANT -> outputs/real_images/data/<class>/<class>_<image_id>.npz
                        (save_compressed_npz of make_sdxl_data.py) + crop.png, coco_mask.png

Usage (from the repo root): python tools/real_images_gpu.py attncheck A|B | prep A|B|Bsq
"""

import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "ControlSketch"))
OUT = REPO / "outputs/real_images"
STOP = REPO / "outputs/auto_improve/jobs/stop" / os.environ.get("AI_JOB", "none")
CHECK_IMAGES = ["airplane/airplane_0", "bicycle/bicycle_1", "elephant/elephant_0", "fish/fish_5", "flower/flower_0",
                "guitar/guitar_0", "horse/horse_3", "house/house_7", "rabbit/rabbit_0", "teapot/teapot_0"]
SDXL_PROMPT = "A highly detailed wide shot image of one {obj}, set against a plain mesmerizing background. center"
PORTRAIT = "a portrait of a {obj}"
STEPS = 50


def stop_requested():
    return STOP.exists()


def load_pipe():
    from diffusers import DDIMScheduler, StableDiffusionXLPipeline

    scheduler = DDIMScheduler(beta_start=0.00085, beta_end=0.012, beta_schedule="scaled_linear", clip_sample=False,
                              set_alpha_to_one=False)
    return StableDiffusionXLPipeline.from_pretrained("stabilityai/stable-diffusion-xl-base-1.0",
                                                     torch_dtype=torch.float16, variant="fp16", use_safetensors=True,
                                                     scheduler=scheduler).to("cuda")


def norm01(a):
    a = torch.as_tensor(np.asarray(a), dtype=torch.float32)
    return (a - a.min()) / (a.max() - a.min())


def attn_a(pipe, image1024, obj):
    """variant A: the extraction of make_sdxl_data.inference_and_extract_attn on the inversion reconstruction"""
    import inversion
    from ControlSketch import attn_utils as au

    prompt = SDXL_PROMPT.format(obj=obj)
    zts = inversion.ddim_inversion(pipe, np.array(image1024), prompt, STEPS, 2)
    zT, callback = inversion.make_inversion_callback(zts, offset=5)
    g = torch.Generator(device="cpu").manual_seed(10)
    latents = torch.randn(1, 4, 128, 128, device="cpu", generator=g, dtype=pipe.unet.dtype).to("cuda")
    latents[0] = zT
    au.attn_maps.clear()
    image = pipe(prompt, latents=latents, callback_on_step_end=callback, num_inference_steps=STEPS,
                 negative_prompt="close up, few, multiple").images[0]
    maps = au.get_net_attn_map(image.size)
    maps = au.resize_net_attn_map(maps, image.size)
    maps = au.return_net_attn_map(maps, pipe.tokenizer, prompt)
    maps = [m for m in maps if m[1].split("_")[-1] not in ("<<|startoftext|>>", "<<|endoftext|>>")]
    ind = next((i for i, m in enumerate(maps) if obj in m[-1]), 0)
    return norm01(maps[ind][0]), image


def attn_b(pipe, image1024, obj):
    """variant B: painter_params.Painter.diffusion_attn (without the pipeline reload); returns (squared, unsquared)"""
    import inversion
    import painter_params as pp

    caption = PORTRAIT.format(obj=obj)
    zts = inversion.ddim_inversion(pipe, np.array(image1024), caption, STEPS, 2)
    zT, callback = inversion.make_inversion_callback(zts, offset=5)
    unet_backup = {k: v for k, v in pipe.unet.attn_processors.items()}
    pipe.unet, maps = pp.register_attention_store(pipe.unet)
    g = torch.Generator(device="cpu").manual_seed(10)
    latents = torch.randn(1, 4, 128, 128, device="cpu", generator=g, dtype=pipe.unet.dtype).to("cuda")
    latents[0] = zT
    image = pipe(caption, latents=latents, callback_on_step_end=callback, num_inference_steps=STEPS,
                 guidance_scale=10.0).images[0]
    attn = pp.inference_and_extract_attn(maps, caption, pipe, image, obj)
    pipe.unet.set_attn_processor(unet_backup)
    return torch.pow(attn, 2), attn, image


def attncheck(variant):
    out = OUT / "attncheck"
    out.mkdir(parents=True, exist_ok=True)
    if variant == "A":
        from ControlSketch import attn_utils as au
        au.cross_attn_init()
    pipe = load_pipe()
    if variant == "A":
        pipe.unet = au.register_cross_attention_hook(pipe.unet)
    rows = []
    res_path = out / f"variant_{variant}.json"
    done = json.loads(res_path.read_text()) if res_path.exists() else {}
    for key in CHECK_IMAGES:
        if key in done:
            continue
        if stop_requested():
            return 3
        cls = key.split("/")[0]
        z = np.load(REPO / "SDXL_samples" / f"{key}.npz", allow_pickle=True)
        import io
        img = Image.open(io.BytesIO(z["image"].item())).convert("RGB").resize((1024, 1024))
        ref = torch.as_tensor(z["attn_map"], dtype=torch.float32)
        t0 = time.time()
        if variant == "A":
            a, recon = attn_a(pipe, img, cls)
            cands = {"A": a}
        else:
            sq, raw, recon = attn_b(pipe, img, cls)
            cands = {"B_sq": sq, "B_raw": raw}
        r = {}
        for name, a in cands.items():
            a512 = F.interpolate(a[None, None], (512, 512), mode="bilinear")[0, 0]
            r[name] = float(np.corrcoef(a512.flatten().numpy(), ref.flatten().numpy())[0, 1])
            Image.fromarray((a512.numpy() * 255).astype(np.uint8)).save(out / f"{key.replace('/', '_')}_{name}.png")
        Image.fromarray((ref.numpy() / ref.max().item() * 255).astype(np.uint8)).save(out / f"{key.replace('/', '_')}_ref.png")
        recon.resize((256, 256)).save(out / f"{key.replace('/', '_')}_{variant}_recon.png")
        done[key] = {"corr": r, "seconds": time.time() - t0}
        res_path.write_text(json.dumps(done, indent=1))
        print(key, done[key], flush=True)
    return 0


def prep(variant):
    import io

    import make_sdxl_data as msd
    from transformers import AutoModelForImageSegmentation, Blip2ForConditionalGeneration, Blip2Processor

    sel = json.loads((OUT / "candidates.json").read_text())["classes"]
    log_path = OUT / "prep_log.json"
    log = json.loads(log_path.read_text()) if log_path.exists() else {}
    masking = AutoModelForImageSegmentation.from_pretrained("briaai/RMBG-1.4", trust_remote_code=True).to("cuda")
    processor = Blip2Processor.from_pretrained("Salesforce/blip2-opt-2.7b")
    blip = Blip2ForConditionalGeneration.from_pretrained("Salesforce/blip2-opt-2.7b").to("cuda").eval()
    if variant == "A":
        from ControlSketch import attn_utils as au
        au.cross_attn_init()
    pipe = load_pipe()
    if variant == "A":
        pipe.unet = au.register_cross_attention_hook(pipe.unet)
    ann_cache = {}
    for cls, v in sel.items():
        kept = [k for k, e in log.items() if e.get("class") == cls and e.get("status") == "ok"]
        for c in v["order"]:
            key = f"{cls}_{c['image_id']}"
            if len(kept) >= 5:
                break
            if key in log:
                continue
            if stop_requested():
                return 3
            t0 = time.time()
            path = OUT / "coco/images" / c["file_name"]
            if not path.exists():           # downloaded only when needed (the candidate list is long)
                import urllib.request
                req = urllib.request.Request(c["coco_url"], headers={"User-Agent": "research-script"})
                path.write_bytes(urllib.request.urlopen(req, timeout=60).read())
            photo = Image.open(path).convert("RGB")
            x0, y0, side = c["crop"]
            canvas = Image.new("RGB", (int(round(side)), int(round(side))), "white")
            canvas.paste(photo, (int(round(-x0)), int(round(-y0))))
            image = canvas.resize((1024, 1024), Image.Resampling.LANCZOS)
            mask = msd.get_mask(masking, image)
            n_obj = msd.count_objects_from_tensor(mask)
            entry = {"class": cls, "image_id": c["image_id"], "split": c["split"], "pad": c["pad"], "n_objects": n_obj,
                     "level": c.get("level", 0), "license": c["license"], "coco_url": c["coco_url"],
                     "flickr_url": c["flickr_url"],
                     "native_side": int(round(side))}
            if n_obj != 1:
                entry["status"] = f"skipped: {n_obj} objects in the RMBG mask"
                log[key] = entry
                log_path.write_text(json.dumps(log, indent=1))
                print(key, entry["status"], flush=True)
                continue
            masked = msd.create_masked_image(image, mask)
            inputs = processor(masked, return_tensors="pt").to("cuda")
            caption = processor.batch_decode(blip.generate(**inputs), skip_special_tokens=True)[0].strip()
            if variant == "A":
                attn, _ = attn_a(pipe, image, cls)
            else:
                sq, raw, _ = attn_b(pipe, image, cls)
                attn = sq if variant == "Bsq" else raw
            attn1024 = F.interpolate(attn[None, None], (1024, 1024), mode="bilinear")[0, 0]
            d = OUT / "data" / cls
            d.mkdir(parents=True, exist_ok=True)
            msd.save_compressed_npz(str(d / f"{key}.npz"), {"image": image, "mask": mask, "attn_map": attn1024,
                                                            "caption": caption})
            ex = OUT / "data_extra" / cls / key
            ex.mkdir(parents=True, exist_ok=True)
            image.resize((512, 512)).save(ex / "crop.png")
            canvas.save(ex / "crop_native.png")          # the crop at the photo's own pixels (comments.md 2)
            np.save(ex / "mask1024.npy", mask.numpy().astype(np.float16))
            coco_mask(c, ann_cache).save(ex / "coco_mask.png")
            entry.update(status="ok", caption=caption, seconds=time.time() - t0)
            log[key] = entry
            kept.append(key)
            log_path.write_text(json.dumps(log, indent=1))
            print(key, entry, flush=True)
    return 0


def coco_mask(c, cache):
    """the COCO instance mask in the same square crop, 512 px (reference only)"""
    import cv2

    split = c["split"]
    if split not in cache:
        d = json.loads((OUT / f"coco/annotations/instances_{split}.json").read_text())
        cache[split] = {a["id"]: a for a in d["annotations"]}
    a = cache[split][c["ann_id"]]
    m = np.zeros((c["height"], c["width"]), np.uint8)
    for poly in a["segmentation"]:
        cv2.fillPoly(m, [np.array(poly, np.float32).reshape(-1, 2).round().astype(np.int32)], 1)
    x0, y0, side = c["crop"]
    canvas = Image.new("L", (int(round(side)), int(round(side))), 0)
    canvas.paste(Image.fromarray(m * 255), (int(round(-x0)), int(round(-y0))))
    return canvas.resize((512, 512), Image.Resampling.NEAREST)


if __name__ == "__main__":
    cmd, variant = sys.argv[1], sys.argv[2]
    sys.exit({"attncheck": attncheck, "prep": prep}[cmd](variant))
