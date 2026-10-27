"""The fixed class tables configs/element_weights_v2/ (14 classes), from the SAM3 check on the
confirmation images and the visual check of 10/27 (no GPU, no VLM).

Sources: configs/element_weights_draft/<class>.json for bird, cat, dog, lion, elephant
and fish, configs/element_weights/<class>.json for the other eight (neither is changed).
Only include, reviewed and review_notes change, and for the four hand-written drafts the
placeholder weight (100 split evenly over the included elements by largest remainder).
The reviewed Qwen weights of the other ten are kept; the table-uniform runs ignore them.

  principle 1  a pair of part elements with IoU >= 0.9 in at least 11 of the 20
               confirmation images (outputs/confirm_tables_sam3/summary_v2/pairs.csv):
               keep the element with more images with a mask
               (outputs/confirm_tables_sam3/summary/elements.csv); on a tie, the more
               general name (GENERAL); a tie GENERAL does not settle stops the script.
  principle 2  category pattern
  principle 3  category convention or context
  visual       VISUAL_EXCLUDE (the element returns the wrong region)

The other elements are included, among them house/walls, which configs/
mask_verification.json marks unreliable from the evaluation images; the copy
configs/element_weights_v2/mask_verification.json leaves walls out of the unreliable
statuses (object_sketching_table_v2.py reads it). Also writes noun_phrase_rules.json
(the draft rules, which add the four new classes), decisions.csv and README.md.
"""

import csv
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "ControlSketch"))
from element_weight_table import largest_remainder, validate_table  # noqa: E402

V2 = REPO / "configs/element_weights_v2"
DRAFT = REPO / "configs/element_weights_draft"
TABLES = REPO / "configs/element_weights"
CONFIRM = REPO / "outputs/confirm_tables_sam3"
DRAFT_CLASSES = ("bird", "cat", "dog", "lion")
TRAIN_CLASSES = DRAFT_CLASSES + ("elephant", "fish")
CLASSES = TRAIN_CLASSES + ("airplane", "bicycle", "flower", "guitar", "horse", "house", "rabbit", "teapot")
IMAGES = 20
MIN_IMAGES = 11
# The more general name of a principle-1 pair, for a tie in the images with a mask.
GENERAL = {
    ("bird", "wings", "wing_feathers"): "wings",
    ("bird", "tail", "tail_feathers"): "tail",
    ("lion", "tail", "tail_tuft"): "tail",
    ("lion", "paws", "claws"): "paws",
    ("guitar", "neck", "fretboard"): "neck",
    ("airplane", "tail", "horizontal_stabilizers"): "tail",
    ("flower", "center", "stamen"): "center",
}
# Synonyms: neither name is more general; settled by the mask count only.
SYNONYMS = {("bicycle", "seat", "saddle")}
VISUAL_EXCLUDE = {
    "guitar/pickguard": "目視確認：ボディ全体を返す画像が多い",
    "guitar/tuning_pegs": "目視確認：ヘッドが画面の外か小さく、正しいマスクか確かめられない",
    "elephant/belly": "目視確認：腹ではなく胴の側面を返す",
}
VISUAL_NOTE = {
    "lion/tail_tuft": "目視でも尾全体を返していた",
    "airplane/horizontal_stabilizers": "目視でも垂直尾翼を返していた",
}
VISUAL_INCLUDE = {
    "house/walls": "目視確認：確認用の画像では壁面を正しく返す（研究会のときの unreliable から変更）",
    "lion/mane": "目視確認：含める（部位。マスクが体全体になる画像は実行時に面積の上限で除かれる）",
    "bird/feet": "目視確認：含める",
    "lion/jaw": "目視確認：含める",
    "dog/tongue": "目視確認：含める",
}
KEEP_UNDETECTED = ("bird/crest", "cat/whisker_pads", "dog/teeth", "house/garage", "house/door_knob")
LINEAR = ("whiskers",)


def read_csv(path):
    with path.open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def source(cls):
    return (DRAFT if cls in TRAIN_CLASSES else TABLES) / f"{cls}.json"


def principle1(masks):
    """[(class, removed, kept, row, how)] for every pair with IoU >= 0.9 in >= 11 images."""
    out = []
    for row in read_csv(CONFIRM / "summary_v2/pairs.csv"):
        if int(row["iou_ge_0.9"]) < MIN_IMAGES:
            continue
        cls, a, b = row["class"], row["a"], row["b"]
        ma, mb = masks[(cls, a)], masks[(cls, b)]
        if ma != mb:
            kept, how = (a if ma > mb else b), "マスクが取れた枚数が多い方"
        else:
            kept = GENERAL.get((cls, a, b)) or GENERAL.get((cls, b, a))
            if kept is None:
                raise SystemExit(f"principle 1 tie with no general name: {cls} {a} / {b} ({ma} images each)")
            how = "同じ枚数で、名前のより一般的な方"
        if (cls, a, b) in SYNONYMS or (cls, b, a) in SYNONYMS:
            how += "（別名どうし。枚数の差だけで決めた）"
        out.append((cls, b if kept == a else a, kept, row, how))
    return out


def main():
    elements = {(r["class"], r["element"]): r for r in read_csv(CONFIRM / "summary/elements.csv")}
    masks = {k: int(r["mask_kept"]) for k, r in elements.items()}
    p1 = principle1(masks)
    V2.mkdir(parents=True, exist_ok=True)
    decisions, pair_rows = [], []
    for cls, removed, kept, row, how in p1:
        pair_rows.append({"class": cls, "pair": f"{row['a']} / {row['b']}", "iou_ge_0.9": int(row["iou_ge_0.9"]),
                          "masks_a": masks[(cls, row["a"])], "masks_b": masks[(cls, row["b"])],
                          "kept": kept, "removed": removed, "how": how})
    for cls in CLASSES:
        table = json.loads(source(cls).read_text(encoding="utf-8"))
        notes = []
        for name, entry in table["elements"].items():
            key = f"{cls}/{name}"
            r = elements[(cls, name)]
            numbers = (f"検出 {r['detected_0.3']}/{IMAGES}、マスク {r['mask_kept']}/{IMAGES}"
                       + (f"、面積の上限で除かれた {r['area_rejected']}/{IMAGES}" if int(r["area_rejected"]) else ""))
            hit = [p for p in p1 if p[0] == cls and p[1] == name]
            if hit:
                _, _, kept, row, how = hit[0]
                principle, reason = "1", (
                    f"原則 1：{kept} とのマスクの IoU が 0.9 以上の画像が {row['iou_ge_0.9']}/{IMAGES}。"
                    f"マスクが取れた枚数 {name} {masks[(cls, name)]}、{kept} {masks[(cls, kept)]}。{how}として {kept} を残す"
                    + (f"。{VISUAL_NOTE[key]}" if key in VISUAL_NOTE else ""))
            elif key in VISUAL_EXCLUDE:
                principle, reason = "目視", f"{VISUAL_EXCLUDE[key]}（{numbers}）"
            elif entry["category"] == "pattern":
                principle, reason = "2", f"原則 2：category pattern（質感）（{numbers}）"
            elif entry["category"] in ("convention", "context"):
                linear = "。線状で SAM 3 の領域にならない" if name in LINEAR else ""
                principle, reason = "3", f"原則 3：category {entry['category']}{linear}（{numbers}）"
            else:
                principle = ""
                if key in VISUAL_INCLUDE:
                    reason = f"{VISUAL_INCLUDE[key]}（{numbers}）"
                elif key in KEEP_UNDETECTED:
                    reason = f"含める：ほぼ検出されないが、マスクがなければ配分に影響しない（{numbers}）"
                else:
                    reason = f"含める（{numbers}）"
            entry["include"] = principle == ""
            notes.append(f"{name}: include={'true' if entry['include'] else 'false'}; {reason}")
            decisions.append({"class": cls, "element": name, "category": entry["category"],
                              "include": entry["include"], "principle": principle, "reason": reason,
                              "source_include": json.loads(source(cls).read_text(encoding="utf-8"))
                              ["elements"][name]["include"]})
        if cls in DRAFT_CLASSES:
            names = list(table["elements"])
            share = largest_remainder([1.0 if table["elements"][n]["include"] else 0.0 for n in names])
            for n, w in zip(names, share):
                table["elements"][n]["weight"] = int(w)
        table["reviewed"] = True
        table["review_notes"] = [
            f"v2 (2026-10-27): include fixed from the SAM3 check on the 20 confirmation images of the class "
            f"(outputs/confirm_tables_sam3) and the visual check of their overlays; the evaluation images were not used. "
            f"Source: {source(cls).relative_to(REPO)}. See configs/element_weights_v2/README.md.",
            "weight: " + ("placeholder, 100 split evenly over the included elements (the table-uniform runs ignore it)."
                          if cls in DRAFT_CLASSES else "the reviewed Qwen weight of the source, unchanged "
                          "(the table-uniform runs ignore it)."),
        ] + notes
        problems = validate_table(table)
        if problems:
            raise SystemExit(f"{cls}: {problems}")
        (V2 / f"{cls}.json").write_text(json.dumps(table, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    verification = json.loads((REPO / "configs/mask_verification.json").read_text(encoding="utf-8"))
    walls = verification["elements"]["house/walls"]
    walls.update(status="correct", status_before="unreliable", verified_at="2026-10-27",
                 reason="v2: on the 20 confirmation images the mask is the wall surface (visual check, 10/27)")
    verification["_meta"]["v2_note"] = ("copy of configs/mask_verification.json for the v2 tables; only house/walls "
                                        "changes (unreliable -> correct). The other unreliable elements are include "
                                        "false in the v2 tables as well.")
    (V2 / "mask_verification.json").write_text(json.dumps(verification, indent=2, ensure_ascii=False) + "\n",
                                               encoding="utf-8")
    (V2 / "noun_phrase_rules.json").write_text((DRAFT / "noun_phrase_rules.json").read_text(encoding="utf-8"),
                                               encoding="utf-8")
    with (V2 / "decisions.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(decisions[0]))
        writer.writeheader()
        writer.writerows(decisions)
    with (V2 / "principle1_pairs.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(pair_rows[0]))
        writer.writeheader()
        writer.writerows(pair_rows)
    write_readme(decisions, pair_rows)
    for p in pair_rows:
        print(p)
    for d in decisions:
        if d["include"] != d["source_include"]:
            print("changed from source:", d["class"], d["element"], d["source_include"], "->", d["include"], d["reason"])


def write_readme(decisions, pair_rows):
    md = ["# クラスの表 v2（確定版、14 クラス）", "",
          "`tools/build_tables_v2.py` で作った。元の表は bird・cat・dog・lion・elephant・fish が "
          "`configs/element_weights_draft/`、ほかの 8 クラスが `configs/element_weights/`（どちらも変えていない）。"
          "変えたのは include・reviewed・review_notes と、手で書いた 4 クラスの仮の weight（含める要素で 100 を均等に分けた）だけ。"
          "ほかの 10 クラスの weight は元の値のまま。表・一様の実行は weight を使わない。", "",
          "見直しには評価画像を使っていない。各クラス 20 枚の確認用の画像（`outputs/data_split_20261027/split.json`、"
          "`confirm_data/`）での SAM 3（`outputs/confirm_tables_sam3/`）と、その重ねた画像の目視確認だけで決めた。", "",
          "## 除外の原則", "",
          "1. **同じ領域の要素の重複**：category part の要素どうしで、確認用の画像 20 枚のうち 11 枚以上でマスクの IoU が 0.9 以上なら、"
          "一方を除く。region の要素（body・head など）は比べない。包含の関係（cockpit / windows、muzzle / nostrils など）は、"
          "IoU が低いので対象にならない。",
          "   - 残す方：(1) 確認用の画像でマスクが取れた枚数の多い方。(2) 同じ枚数なら、名前のより一般的な方"
          "（wing_feathers より wings、tail_feathers より tail、fretboard より neck）。",
          "2. **質感**：category pattern の要素は除く（fur_markings・feathers・scales・markings・wrinkles・decorative_pattern）。",
          "3. **描き方の約束・背景**：category convention・context の要素は除く（既存の 10 クラスと同じ）。"
          "whiskers は線状で SAM 3 の領域にならない。", "",
          "## 目視確認の基準", "",
          "原則とは別に、確認用の画像の重ねた画像で、名前の部位と違う領域を返す要素を除く。"
          "ほぼ検出されない要素は、マスクがなければ配分に影響しないので含めたままにする。", "",
          "- 除く：guitar/pickguard（ボディ全体を返す画像が多い）、guitar/tuning_pegs（ヘッドが画面の外か小さく、正しいか確かめられない）、"
          "elephant/belly（腹ではなく胴の側面を返す）",
          "- 含める：house/walls（確認用の画像では壁面を正しく返す。研究会のときの unreliable から変更）、lion/mane"
          "（部位。マスクが体全体になる画像は実行時に面積の上限で除かれる）、bird/feet、lion/jaw、dog/tongue",
          "- 含めたまま（ほぼ検出されない）：bird/crest、cat/whisker_pads、dog/teeth、house/garage、house/door_knob",
          "- lion/tail_tuft と airplane/horizontal_stabilizers は、目視でもそれぞれ尾全体・垂直尾翼を返していた（原則 1 で除く）。", "",
          "house/walls を実際に使うには、`configs/mask_verification.json`（walls が unreliable）ではなく、"
          "このディレクトリの `mask_verification.json`（walls だけ correct に変えた写し）を読む必要がある。"
          "`ControlSketch/object_sketching_table_v2.py` がそれを読む。", "",
          "## 原則 1 の組", "", "| class | 組 | IoU ≥ 0.9（/20） | マスクの枚数 | 残す | 除く | 決め方 |",
          "|---|---|---|---|---|---|---|"]
    md += [f"| {p['class']} | {p['pair']} | {p['iou_ge_0.9']} | {p['masks_a']} / {p['masks_b']} | {p['kept']} | {p['removed']} "
           f"| {p['how']} |" for p in pair_rows]
    md += ["", "## クラスごとの除いた要素", "", "| class | 要素 | 理由 |", "|---|---|---|"]
    md += [f"| {d['class']} | {d['element']} | {d['reason']} |" for d in decisions if not d["include"]]
    md += ["", "要素ごとの全部の理由は各表の review_notes と `decisions.csv`。", ""]
    (V2 / "README.md").write_text("\n".join(md), encoding="utf-8")


if __name__ == "__main__":
    main()
