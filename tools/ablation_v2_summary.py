"""Tables and the qualitative sheet of tools/ablation_v2.py (n = 16, seed 0, the 50 evaluation images).

Metrics and their computation are those of the main_v2 summary (tools/summarize_main_v2.py:
F4 / P4 / R4 / skel_px from measure_edge_prf, Recognition from the element evaluator,
DreamSIM / MS-SSIM, and R_out / R_elem, the outline and element-contour recall of
tools/part_recall_c2.py on the main_v2 V2_n16_s0 reference).

    CS          ControlSketch, main_v2 summary's seed 0 (v2_kmeans_p4 KM_n16_s0)
    InitOnly    exp1 InitOnlyV2_n16_s0
    +geo        main_v2 KMgeoV2_n16_s0
    V2          main_v2 V2_n16_s0
    NoSDS / PosOnly / CovOnly   exp2

Table 1: every condition, and its difference to V2 (per image, mean ± SE, two-sided
Wilcoxon signed-rank p). Table 2 (reference): the same cuts in the workshop-draft
version (C3 of outputs/review_c2c3; NoSDS / PosOnly / CovOnly of v2_ablate phase 8,
base D0b v2_d0b_s0) against the V2 version, each next to its own base.
A condition whose evaluation is not complete is left out.

Qualitative: for each class at most one image, the one where InitOnly loses most
element-contour recall against V2 (R_elem V2 − InitOnly) among the images where its
precision P4 is also lower; a row per image with input, CS, InitOnly, +geo, V2.

Writes outputs/ablation_v2/summary/{summary.md, table.csv, draft_comparison.csv,
per_image.csv, qualitative.png, qualitative.html, timing.csv}.
Usage: python tools/ablation_v2_summary.py
"""

import base64
import csv
import io
import json
import statistics as st
import sys
from collections import defaultdict
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).resolve().parent))
import summarize_main_v2 as smv  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs/ablation_v2"
A = OUT / "analysis"
S = OUT / "summary"
ANALYSIS = ROOT / "outputs/analysis"
REVIEW = ROOT / "outputs/review_c2c3/analysis"
NEW = {"InitOnly": "InitOnlyV2_n16_s0", "NoSDS": "NoSDSV2_n16_s0",
       "PosOnly": "PosOnlyV2_n16_s0", "CovOnly": "CovOnlyV2_n16_s0"}
ORDER = ("CS", "InitOnly", "+geo", "V2", "NoSDS", "PosOnly", "CovOnly")
LABEL = {"CS": "ControlSketch", "InitOnly": "初期配置のみ", "+geo": "＋幾何", "V2": "V2",
         "NoSDS": "SDS なし", "PosOnly": "位置項のみ", "CovOnly": "被覆項のみ",
         "C3": "C3（原稿）", "NoSDS_draft": "SDS なし（原稿）", "PosOnly_draft": "位置項のみ（原稿）",
         "CovOnly_draft": "被覆項のみ（原稿）", "D0b": "D0b（原稿の提案手法）"}
FONT = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"

base_sources = smv.sources


def sources(method, n, seed):
    if method in NEW:
        tag = NEW[method]
        return (A / f"{tag}_eval/{tag}_scores.csv", A / f"{tag}_edge_prf.csv",
                A / f"perceptual/{tag}.json", A / f"{tag}_eval_inputs/{tag}.csv", tag)
    if method == "+geo":
        return base_sources("KMgeoV2", n, seed)
    if method == "C3":
        tag = "C3_n16_s0"
        return (REVIEW / f"C3_eval/{tag}_scores.csv", REVIEW / "C3_edge_prf.csv",
                REVIEW / f"perceptual/{tag}.json", REVIEW / f"C3_eval_inputs/{tag}.csv", tag)
    if method.endswith("_draft"):
        tag = f"{method[:-6]}_n16_s0"
        return (ANALYSIS / f"v2_ablate_p8_eval/{tag}_scores.csv", ANALYSIS / "v2_ablate_p8_edge_prf.csv",
                ANALYSIS / f"geo_ablation/perceptual/{tag}.json",
                ANALYSIS / f"v2_ablate_p8_eval_inputs/{tag}.csv", tag)
    return base_sources(method, n, seed)


smv.sources = sources


def available(method):
    return all(Path(p).exists() for p in sources(method, 16, 0)[:4])


def fmt(v, m):
    return f"{smv.half_up(v, smv.digits(m))}"


def diff_cell(a, b, m):
    d, se, p, k = smv.paired([a], [b], m)
    f = smv.digits(m)
    return d, se, p, k, f"{d:+.{f}f} ± {se:.{f}f}（{p:.2g}）"


def timing():
    rows, fails = [], []
    for path in sorted((OUT / "claims").glob("*/done.json")):
        d = json.loads(path.read_text())
        rows.append(d)
    for path in sorted((OUT / "attempts").glob("*.json")):
        for d in json.loads(path.read_text()):
            fails.append(d)
    return rows, fails


def qualitative(runs):
    v2, io_, cs, geo = runs["V2"], runs["InitOnly"], runs["CS"], runs["+geo"]
    best = {}
    for k in v2:
        d_elem = v2[k]["R_elem"] - io_[k]["R_elem"]
        d_p4 = v2[k]["P4"] - io_[k]["P4"]
        if d_elem != d_elem or d_elem <= 0 or d_p4 <= 0:
            continue
        cls = v2[k]["class"]
        if cls not in best or d_elem > best[cls][0]:
            best[cls] = (d_elem, d_p4, k)
    picks = sorted(best.values(), reverse=True)
    size, head, label_h = 256, 30, 40
    cols = [("入力", None), ("ControlSketch", cs), ("初期配置のみ", io_), ("＋幾何", geo), ("V2", v2)]
    font = ImageFont.truetype(FONT, 18)
    small = ImageFont.truetype(FONT, 14)
    sheet = Image.new("RGB", (size * len(cols), head + len(picks) * (size + label_h)), "white")
    draw = ImageDraw.Draw(sheet)
    for j, (name, _) in enumerate(cols):
        draw.text((j * size + 6, 4), name, font=font, fill=(0, 0, 0))
    html_rows = []
    for i, (d_elem, d_p4, k) in enumerate(picks):
        y = head + i * (size + label_h)
        cells = []
        for j, (name, run) in enumerate(cols):
            path = Path(v2[k]["sketch"]).parent / "input.png" if run is None else Path(run[k]["sketch"])
            im = Image.open(path).convert("RGB").resize((size, size), Image.LANCZOS)
            sheet.paste(im, (j * size, y))
            if run is not None:
                draw.text((j * size + 6, y + size + 2),
                          f"P4 {run[k]['P4']:.2f}  R_elem {run[k]['R_elem']:.2f}", font=small, fill=(60, 60, 60))
            buf = io.BytesIO()
            im.save(buf, format="PNG", optimize=True)
            cap = "" if run is None else f"P4 {run[k]['P4']:.3f} / R_elem {run[k]['R_elem']:.3f} / R_out {run[k]['R_out']:.3f}"
            cells.append(f"<td><img src='data:image/png;base64,{base64.b64encode(buf.getvalue()).decode()}' "
                         f"width=220><br><small>{cap}</small></td>")
        draw.text((4, y + size + 20), f"{k}  R_elem V2−初期配置のみ {d_elem:+.3f}, P4 {d_p4:+.3f}",
                  font=small, fill=(180, 0, 0))
        html_rows.append(f"<tr><th>{k}<br><small>R_elem 差 {d_elem:+.3f}<br>P4 差 {d_p4:+.3f}</small></th>"
                         + "".join(cells) + "</tr>")
    sheet.save(S / "qualitative.png")
    html = ("<!doctype html><meta charset='utf-8'><title>初期配置のみの定性例</title>"
            "<style>body{font-family:sans-serif;background:#fff;color:#000}td,th{padding:4px;text-align:center;"
            "vertical-align:top}</style><h1>初期配置のみ（実験 1）で線が輪郭から離れ部位が欠ける例（1 クラス 1 枚）</h1>"
            "<p>選び方：各クラスで、初期配置のみの P4・R_elem がともに V2 より低い画像のうち、R_elem（構成要素の再現率）の"
            "V2 − 初期配置のみ が最大の 1 枚。差の大きい順。n = 16、乱数 0。</p><table><tr><th></th>"
            + "".join(f"<th>{n}</th>" for n, _ in cols) + "</tr>" + "".join(html_rows) + "</table>")
    (S / "qualitative.html").write_text(html, encoding="utf-8")
    return picks


def main():
    S.mkdir(parents=True, exist_ok=True)
    reference = smv.Reference()
    runs = {m: smv.load(m, 16, 0, reference) for m in ORDER if available(m)}
    present = [m for m in ORDER if m in runs]
    v2 = runs["V2"]
    lines = ["# V2 の比較実験（n = 16、乱数 0、評価画像 50 枚）", "",
             "差は 各条件 − V2 の画像ごとの平均 ± 標準誤差、括弧は両側 Wilcoxon 符号順位検定の p。"
             "計算方法は main_v2 の summary と同じ（R_out・R_elem の参照も main_v2 の V2_n16_s0）。", "",
             "## 値", "", "| 指標 | " + " | ".join(LABEL[m] for m in present) + " |",
             "|---|" + "---|" * len(present)]
    table_rows = []
    for m in smv.METRICS:
        lines.append(f"| {m} | " + " | ".join(fmt(smv.image_mean(runs[x], m), m) for x in present) + " |")
    lines += ["", "## V2 との差（各条件 − V2）", "",
              "| 指標 | " + " | ".join(LABEL[x] for x in present if x != "V2") + " |",
              "|---|" + "---|" * (len(present) - 1)]
    for m in smv.METRICS:
        cells = []
        for x in present:
            row = {"metric": m, "condition": x, "mean": smv.image_mean(runs[x], m)}
            if x != "V2":
                d, se, p, k, cell = diff_cell(runs[x], v2, m)
                row.update(diff_vs_v2=d, se=se, wilcoxon_p=p, images=k)
                cells.append(cell)
            table_rows.append(row)
        lines.append(f"| {m} | " + " | ".join(cells) + " |")
    with (S / "table.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["metric", "condition", "mean", "diff_vs_v2", "se", "wilcoxon_p", "images"])
        w.writeheader()
        w.writerows(table_rows)
    with (S / "per_image.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["condition", "image", "class", "sketch", *smv.METRICS])
        for x in present:
            for k in sorted(runs[x]):
                w.writerow([x, k, runs[x][k]["class"], runs[x][k]["sketch"], *[runs[x][k][m] for m in smv.METRICS]])

    # Table 2: the workshop-draft version of the same cuts
    pairs = [("InitOnly", "C3"), ("NoSDS", "NoSDS_draft"), ("PosOnly", "PosOnly_draft"), ("CovOnly", "CovOnly_draft")]
    pairs = [(a, b) for a, b in pairs if a in runs and available(b)]
    if pairs:
        draft = {b: smv.load(b, 16, 0, reference) for _, b in pairs}
        d0b = smv.load("D0b", 16, 0, reference)
        lines += ["", "## 参考：研究会の原稿の版との比較（16 本・乱数 0）", "",
                  "原稿の版は D0b（VLM の重みの表）を基準にした同じ切り方（C3：review_c2c3、損失の各項：v2_ablate の"
                  "フェーズ 8）。「対 基準」は各版の基準（今回：V2、原稿：D0b v2_d0b_s0）との差、"
                  "「今回 − 原稿」は同じ画像での差（± 標準誤差、p）。", "",
                  "| 条件 | 指標 | 今回 | 原稿 | 今回 − 原稿 | 今回の対 基準（V2） | 原稿の対 基準（D0b） |",
                  "|---|---|---|---|---|---|---|"]
        draft_rows = []
        for a, b in pairs:
            for m in smv.METRICS:
                new_v, old_v = smv.image_mean(runs[a], m), smv.image_mean(draft[b], m)
                *_, c_diff = diff_cell(runs[a], draft[b], m)
                *_, c_new = diff_cell(runs[a], v2, m)
                *_, c_old = diff_cell(draft[b], d0b, m)
                d, se, p, k = smv.paired([runs[a]], [draft[b]], m)
                draft_rows.append({"condition": a, "draft": b, "metric": m, "new": new_v, "draft_value": old_v,
                                   "new_minus_draft": d, "se": se, "wilcoxon_p": p})
                lines.append(f"| {LABEL[a]} | {m} | {fmt(new_v, m)} | {fmt(old_v, m)} | {c_diff} | {c_new} | {c_old} |")
        with (S / "draft_comparison.csv").open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(draft_rows[0]))
            w.writeheader()
            w.writerows(draft_rows)

    if all(x in runs for x in ("CS", "InitOnly", "+geo", "V2")):
        picks = qualitative(runs)
        lines += ["", "## 定性評価の候補（実験 1）", "",
                  "各クラスで、初期配置のみの P4・R_elem がともに V2 より低い画像のうち R_elem の V2 − 初期配置のみ が最大の 1 枚"
                  "（差の大きい順）。列：入力・ControlSketch・初期配置のみ・＋幾何・V2。", "",
                  "| 画像 | R_elem 差（V2 − 初期配置のみ） | P4 差 |", "|---|---|---|"]
        lines += [f"| {k} | {d:+.3f} | {p:+.3f} |" for d, p, k in picks]
        lines += ["", "画像：outputs/ablation_v2/summary/qualitative.png・qualitative.html"]

    rows, fails = timing()
    by = defaultdict(list)
    with (S / "timing.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["key", "tag", "host", "gpu", "model", "seconds", "loop_seconds", "shared_with", "iter0_same_as_v2"])
        for d in rows:
            w.writerow([Path(d.get("sample") or "").name, d["tag"], d["host"], d["gpu"], d["model"], d["seconds"],
                        d.get("loop_seconds"), "|".join(d["shared_with"]), d.get("iter0_same_as_v2")])
            if d["kind"] == "gen":
                by[(d["tag"], d["model"], bool(d["shared_with"]))].append(d["seconds"])
    lines += ["", "## 1 回あたりの時間（秒、壁時計、SAM3 はキャッシュ）", "",
              "| 条件 | GPU | 共有 | 回数 | 中央値 | 平均 |", "|---|---|---|---|---|---|"]
    for (tag, model, shared), v in sorted(by.items()):
        lines.append(f"| {tag} | {model} | {'あり' if shared else 'なし'} | {len(v)} | {st.median(v):.0f} | {st.mean(v):.0f} |")
    lines += ["", f"失敗した試行：{len(fails)}" + ("（" + "、".join(f"{d['tag']} {d.get('sample')}" for d in fails) + "）" if fails else "")]
    (S / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
