"""CPU check of the weighted L_points in the stroke mode with the normalization
(SwiftSketch/ncond/train_n_wpoints.py: --points_mode stroke --points_frac 0.5 --points_norm 1); no GPU.

60 images (the first 10 of each class in lists/v2_3000_final.txt), n = 16 / 24 / 32 (180 samples),
each teacher (V2: v2_teacher_3000_final, checked against its manifest.json; ControlSketch: cs_teacher),
the public diffusion model and loss settings. For each n one batch, the same t (drawn once per
sample over the 50 steps), noise and LPIPS augmentation (torch seed set before every call); the
loss terms of diffusion.training_losses with
    original           L1_points of diffusion/Loss_computation.py
    w None             WeightedL1 without weights (alpha 0 in the training: no weights)
    alpha 0 (norm)     the weights of alpha 0, d 4, stroke, frac 0.5, normalized (all 1)
    alpha 1 / 3 (norm) the weights of the training conditions
    alpha 3 (no norm)  for comparison
Must be: original = w None = alpha 0 (L1_points, LPIPS, loss, exactly); for every weighted
loss LPIPS as the original and L1_points = mean(w * |output - target|) of the same output; the
weights' mean 1 per sample; the normalized L_points close to the original (reported: the ratio of
the means over the 180 samples). The weighted strokes of the data set samples (after the stroke
sorting, back from the normalized points) must be those of tools/points_weight.py on the raw SVG
(the count per sample).

Writes outputs/points_weight/loss_check_stroke.md.
Usage: python tools/points_weight_losscheck_stroke.py
"""

import os

os.environ["CUDA_VISIBLE_DEVICES"] = ""  # CPU only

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

D, FRAC, PER_CLASS = 4.0, 0.5, 10


def main():
    from ncond import train_n as base
    from ncond import train_n_wpoints as tw
    from ncond.data_n import create_data_set
    from ncond.model_n import create_model, load_pretrained
    from utils import dist_util
    from utils.model_util import create_gaussian_diffusion

    torch.set_num_threads(16)
    rows = pw.rows_of(pw.LISTS["v2"][0])
    picks = [r for cls in pw.CLASSES for r in [x for x in rows if x[0] == cls][:PER_CLASS]]
    groups = pw.check_manifest(picks)
    tmp = pw.OUT / "_losscheck_stroke"
    tmp.mkdir(parents=True, exist_ok=True)
    (tmp / "list.txt").write_text("".join(f"{c} {f}\n" for c, f in picks))
    contours = pw.load_contours("v2_3000_final")
    md = ["# 重み付き L_points（線単位・割り直しあり）：損失の確認（CPU）", "",
          f"各クラス先頭 {PER_CLASS} 枚（v2_3000_final.txt）× n = 16 / 24 / 32 = {3 * len(picks)} サンプル、"
          "公開の拡散モデルと損失の設定。n ごとに 1 バッチ、t はサンプルごとに 0〜49 から 1 回だけ引いて固定、"
          f"ノイズと LPIPS の拡張も同じ。d = {D:g} px、frac = {FRAC}。V2 の教師は manifest.json と "
          f"{sum(groups.values())}/{len(picks)} 枚一致（" + "、".join(f"{k} {v}" for k, v in groups.items()) + "）。", ""]
    ok_all = True
    for teacher in ("v2", "cs"):
        sys.argv = ["x", "--save_dir", str(tmp / teacher), "--list", str(tmp / "list.txt"), "--data_root",
                    str(pw.LISTS[teacher][1]), "--keys", "svg_16s", "svg_24s", "svg_32s", "--n_values", "16", "24", "32",
                    "--sort_by", "contour_and_attn", "--device", "-1"]
        args = base.parse()
        args.device = "cpu"
        dist_util.setup_dist(-1)
        ds = create_data_set(args.list, args.data_root, args.keys, args.image_features_type, args.canvas_width,
                             args.canvas_height, dist_util.dev(), args.scaling_factor, args.sort_by,
                             str(tmp / teacher), args.data_name)
        settings = {"alpha 0 (norm)": (0.0, True), "alpha 1 (norm)": (1.0, True), "alpha 3 (norm)": (3.0, True),
                    "alpha 3 (no norm)": (3.0, False)}
        W = {k: tw.sample_weights(ds, args.list, "v2_3000_final", D, a, args.scaling_factor, "stroke", FRAC, nm)
             for k, (a, nm) in settings.items()}
        # the weighted strokes of the samples = those of the raw SVG
        same = True
        for i in range(len(ds.points)):
            c, f = picks[ds.feature_index[i]]
            n = ds.n[i]
            with np.load(pw.LISTS[teacher][1] / c / f, allow_pickle=True) as z:
                pts, _ = pw.svg_points(str(z[f"svg_{n}s"]))
            raw = int((pw.stroke_weights(pts, pw.distance_map(contours[f"{c}/{f}"]), D, 1.0, FRAC)[:, 0] > 1).sum())
            same &= raw == int((W["alpha 3 (no norm)"][i][:, 0] > 1).sum())
        means_ok = all(abs(float(w.mean()) - 1) < 1e-5 for k in W if "(norm)" in k for w in W[k])
        zero_ones = all(torch.equal(w, torch.ones_like(w)) for w in W["alpha 0 (norm)"])

        torch.manual_seed(0)
        model = create_model(args)
        load_pretrained(model, args.init_checkpoint or str(SS / "save/sketch-diffusion/model000450000.pt"))
        model.eval()
        diffusion = create_gaussian_diffusion(args)
        original = diffusion.loss_func.loss_mapper["L1_points"]
        l1w = tw.WeightedL1()
        g = torch.Generator().manual_seed(7)
        t_all = torch.randint(0, diffusion.num_timesteps, (len(ds.points),), generator=g)
        names = ["original", "w None", *settings]
        sums = {k: {"L1_points": 0.0, "LPIPS": 0.0, "loss": 0.0} for k in names}
        expected_sum = {k: 0.0 for k in settings}
        exact, lpips_same, expected_ok, total = True, True, True, 0
        for n in (16, 24, 32):
            idx = [i for i in range(len(ds.points)) if ds.n[i] == n]
            points = torch.stack([ds.points[i] for i in idx])
            images = torch.stack([ds.images[i].float() for i in idx]).permute(0, 3, 1, 2)
            feats = torch.stack([ds.features[ds.feature_index[i]] for i in idx])
            t = t_all[idx]
            captured = {}

            class Grab(torch.nn.Module):
                def forward(self, a, b):
                    captured["d"] = (a - b).abs()
                    return captured["d"].mean()

            def terms(mapper, wv=None):
                diffusion.loss_func.loss_mapper["L1_points"] = mapper
                l1w.w = wv
                torch.manual_seed(1)
                with torch.no_grad():
                    out = diffusion.training_losses(model, points, images, feats, t, 0, 0)
                return {k: float(v.mean()) for k, v in out.items()}

            res = {"original": terms(original), "w None": terms(l1w)}
            terms(Grab())
            for k in settings:
                w = torch.stack([W[k][i] for i in idx])
                res[k] = terms(l1w, w)
                e = float((w * captured["d"]).mean()) * args.l1_points_weight
                expected_ok &= abs(res[k]["L1_points"] - e) < 1e-6
                expected_sum[k] += e * len(idx)
                lpips_same &= res[k]["LPIPS"] == res["original"]["LPIPS"]
            diffusion.loss_func.loss_mapper["L1_points"] = original
            exact &= all(res[k] == res["original"] for k in ("w None", "alpha 0 (norm)"))
            for k in names:
                for m in sums[k]:
                    sums[k][m] += res[k][m] * len(idx)
            total += len(idx)
        mean = {k: {m: v / total for m, v in sums[k].items()} for k in names}
        ref = mean["original"]["L1_points"]
        close = all(abs(mean[k]["L1_points"] / ref - 1) < 0.10 for k in settings if "(norm)" in k)
        ok = exact and lpips_same and expected_ok and means_ok and zero_ones and same and close
        ok_all &= ok
        md += [f"## {'V2 の教師（v2_teacher_3000_final）' if teacher == 'v2' else 'ControlSketch の教師（cs_teacher）'}", "",
               f"{total} サンプルの平均。", "", "| 損失 | L1_points | 従来との比 | LPIPS | loss |", "|---|---|---|---|---|"]
        for k in names:
            md.append(f"| {k} | {mean[k]['L1_points']:.6f} | {mean[k]['L1_points'] / ref:.3f} | {mean[k]['LPIPS']:.6f} | "
                      f"{mean[k]['loss']:.6f} |")
        md += ["", f"- 従来・w なし・α = 0（割り直しあり）の L1_points・LPIPS・loss が n ごとに完全に一致：{'はい' if exact else 'いいえ'}",
               f"- α = 0 で割り直した重みはすべて 1：{'はい' if zero_ones else 'いいえ'}",
               f"- 割り直した重みの平均がどのサンプルも 1：{'はい' if means_ok else 'いいえ'}",
               f"- 重み付きの LPIPS は従来と一致、L1_points は同じ出力の mean(w·|差|) と一致：{'はい' if lpips_same and expected_ok else 'いいえ'}",
               f"- 割り直したときの L_points の平均が従来の ±10% 以内：{'はい' if close else 'いいえ'}",
               f"- 重みの付く線の本数（生の SVG / 学習データの並べ替え後）が全サンプルで一致：{'はい' if same else 'いいえ'}", ""]
    md.append(f"結果：{'すべて合格' if ok_all else '不合格あり'}")
    (pw.OUT / "loss_check_stroke.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))
    return 0 if ok_all else 1


if __name__ == "__main__":
    sys.exit(main())
