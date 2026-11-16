"""CPU check of the weighted L_points (SwiftSketch/ncond/train_n_wpoints.py); no GPU.

Six images (the first of each class in lists/v2_3000_final.txt) with each teacher (V2:
v2_teacher_3000_final, ControlSketch: cs_teacher), n = 16, the public diffusion model and the
public loss settings (args.json). For one batch, the same t, noise and LPIPS augmentation
(torch seed set before every call), the loss terms of diffusion.training_losses with
    original   L1_points of diffusion/Loss_computation.py
    w None     WeightedL1 without weights (alpha 0 in the training)
    w = 1      WeightedL1 with all weights 1
    alpha 3    WeightedL1 with the weights of the contours (d 4 px)
must be: the first three equal (L1_points, LPIPS, loss), alpha 3: LPIPS equal, L1_points equal to
mean(w * |output - target|) computed here. The weights of the data set samples (after the
stroke sorting, back from the normalized points) must also give the same weighted points as
tools/points_weight.py on the raw SVG (the share per image).

Writes outputs/points_weight/loss_check.md.
Usage: python tools/points_weight_losscheck.py
"""

import os

os.environ["CUDA_VISIBLE_DEVICES"] = ""  # CPU only

import json  # noqa: E402
import sys  # noqa: E402
from pathlib import Path  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
SS = REPO / "SwiftSketch"
sys.path.insert(0, str(REPO / "tools"))
sys.path.insert(0, str(SS))
os.chdir(SS)

import numpy as np  # noqa: E402
import torch  # noqa: E402

import points_weight as pw  # noqa: E402

D, ALPHA, N = 4.0, 3.0, 16


def main():
    from ncond import train_n as base
    from ncond import train_n_wpoints as tw
    from ncond.data_n import create_data_set
    from ncond.model_n import create_model, load_pretrained
    from utils import dist_util
    from utils.model_util import create_gaussian_diffusion

    rows = pw.rows_of(pw.LISTS["v2"][0])
    picks = [next((c, f) for c, f in rows if c == cls) for cls in pw.CLASSES]
    tmp = pw.OUT / "_losscheck"  # the small data caches
    tmp.mkdir(parents=True, exist_ok=True)
    (tmp / "list.txt").write_text("".join(f"{c} {f}\n" for c, f in picks))
    md = ["# 重み付き L_points：損失の一致の確認（CPU）", "",
          f"各クラス 1 枚（v2_3000_final.txt の先頭）、n = {N}、公開の拡散モデルと損失の設定、同じ t・ノイズ・LPIPS の拡張。", ""]
    ok_all = True
    for teacher in ("v2", "cs"):
        sys.argv = ["x", "--save_dir", str(tmp / teacher), "--list", str(tmp / "list.txt"), "--data_root",
                    str(pw.LISTS[teacher][1]), "--keys", f"svg_{N}s", "--n_values", "16", "24", "32", "--device", "-1"]
        args = base.parse()
        args.device = "cpu"
        dist_util.setup_dist(-1)
        ds = create_data_set(args.list, args.data_root, args.keys, args.image_features_type, args.canvas_width,
                             args.canvas_height, dist_util.dev(), args.scaling_factor, args.sort_by,
                             str(tmp / teacher), args.data_name)
        if teacher == "v2":
            pw.check_manifest(picks)
        weights = tw.sample_weights(ds, args.list, "v2_3000_final", D, ALPHA, args.scaling_factor)
        # the same weighted points as on the raw SVG (sorting only reorders the strokes)
        contours = pw.load_contours("v2_3000_final")
        same = []
        for i, (c, f) in enumerate(picks):
            with np.load(pw.LISTS[teacher][1] / c / f, allow_pickle=True) as z:
                pts, _ = pw.svg_points(str(z[f"svg_{N}s"]))
            raw = int((pw.point_weights(pts, pw.distance_map(contours[f"{c}/{f}"]), D, ALPHA) > 1).sum())
            same.append((f, raw, int((weights[i] > 1).sum()) // 2))
        torch.manual_seed(0)
        model = create_model(args)
        load_pretrained(model, args.init_checkpoint or str(SS / "save/sketch-diffusion/model000450000.pt"))
        model.eval()
        diffusion = create_gaussian_diffusion(args)
        points = torch.stack(ds.points)
        images = torch.stack([im.float() for im in ds.images]).permute(0, 3, 1, 2)
        feats = torch.stack([ds.features[k] for k in ds.feature_index])
        t = torch.tensor([1, 10, 20, 30, 40, 49])[: len(picks)]  # the diffusion has 50 steps
        original = diffusion.loss_func.loss_mapper["L1_points"]
        l1w = tw.WeightedL1()
        w = torch.stack(weights)

        def terms(mapper, wv=None):
            diffusion.loss_func.loss_mapper["L1_points"] = mapper
            l1w.w = wv
            torch.manual_seed(1)
            with torch.no_grad():
                out = diffusion.training_losses(model, points, images, feats, t, 0, 0)
            return {k: float(v) for k, v in out.items()}

        res = {"original": terms(original), "w None": terms(l1w), "w = 1": terms(l1w, torch.ones_like(w)),
               f"alpha {ALPHA:g}": terms(l1w, w)}
        diffusion.loss_func.loss_mapper["L1_points"] = original
        # the expected weighted L1 from the model output of the same call
        captured = {}

        def grab(a, b):
            captured["a"], captured["b"] = a, b
            return (a - b).abs().mean()

        class Grab(torch.nn.Module):
            def forward(self, a, b):
                return grab(a, b)

        terms(Grab())
        expected = float((w * (captured["a"] - captured["b"]).abs()).mean()) * args.l1_points_weight
        eq = all(res[k] == res["original"] for k in ("w None", "w = 1"))
        alpha_ok = (res[f"alpha {ALPHA:g}"]["LPIPS"] == res["original"]["LPIPS"]
                    and abs(res[f"alpha {ALPHA:g}"]["L1_points"] - expected) < 1e-6)
        share_ok = all(a == b for _, a, b in same)
        ok_all &= eq and alpha_ok and share_ok
        md += [f"## {'V2 の教師（v2_teacher_3000_final）' if teacher == 'v2' else 'ControlSketch の教師（cs_teacher）'}", "",
               "| 損失 | L1_points | LPIPS | loss |", "|---|---|---|---|"]
        for k, v in res.items():
            md.append(f"| {k} | {v['L1_points']:.9f} | {v['LPIPS']:.9f} | {v['loss']:.9f} |")
        md += ["", f"- 従来・w なし・w = 1 が完全に一致：{'はい' if eq else 'いいえ'}",
               f"- α = {ALPHA:g}：LPIPS は従来と一致、L1_points は mean(w·|差|)（{expected:.9f}）と一致：{'はい' if alpha_ok else 'いいえ'}",
               f"- 重みの付く点の数（生の SVG / 学習データの並べ替え後）が全画像で一致：{'はい' if share_ok else 'いいえ'}（"
               + "、".join(f"{f} {a}/{b}" for f, a, b in same) + "）", ""]
    md.append(f"結果：{'すべて合格' if ok_all else '不合格あり'}")
    (pw.OUT / "loss_check.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))
    return 0 if ok_all else 1


if __name__ == "__main__":
    sys.exit(main())
