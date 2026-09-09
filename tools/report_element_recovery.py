"""Verification 7.1: what sending every element to SAM3 actually recovers.

Counts are taken before any stroke allocation, from whether SAM3 produced a
mask, so budget pressure cannot mask the effect.
"""

import argparse
import json
from collections import defaultdict
from pathlib import Path
import statistics
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "ControlSketch"))
sys.path.insert(0, str(ROOT / "tools"))

from element_analysis_common import write_csv  # noqa: E402
from element_weight_table import (  # noqa: E402
    WEIGHT_TOTAL, load_mask_verification, load_weight_table,
)
from predict_conditions import (  # noqa: E402
    DEFAULT_CACHE, class_elements, load_enumerations, measure_set,
)

DEFAULT_INPUT = ROOT / "outputs/analysis/element_recovery"
DEFAULT_OUTPUT = ROOT / "outputs/analysis"
CLASSES = ("airplane", "bicycle", "elephant", "fish", "flower",
           "guitar", "horse", "house", "rabbit", "teapot")


def build_arg_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", default=str(DEFAULT_INPUT))
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT))
    parser.add_argument("--stroke-counts", nargs="+", type=int,
                        default=[16, 24, 32])
    parser.add_argument("--beta", type=float, default=0.5)
    return parser


def load_results(root):
    results = []
    for path in sorted(Path(root).glob("*.json")):
        results.append(json.loads(path.read_text(encoding="utf-8")))
    if not results:
        raise SystemExit(f"no measurements under {root}")
    return results


def area_rejected(row):
    return any(
        item["reason"] == "max_part_area_ratio" for item in row["rejected"]
    )


def main(argv=None):
    args = build_arg_parser().parse_args(argv)
    results = load_results(args.input)
    out = Path(args.output_dir)

    element_rows = []
    for result in results:
        for row in result["elements"]:
            element_rows.append({
                "class_name": result["class"],
                "image_id": result["image_id"],
                **{key: row[key] for key in (
                    "element_id", "noun_phrase", "source", "category",
                    "weight", "thin", "in_vlm_raw", "in_vlm_kept",
                    "sam3_present", "sam3_detected", "sam3_score",
                    "n_detections", "n_instances", "mask_area", "fg_area",
                    "area_ratio")},
                "area_rejected": area_rejected(row),
                "n_rejected": len(row["rejected"]),
            })
    write_csv(out / "element_recovery.csv", element_rows)
    print(f"wrote {out / 'element_recovery.csv'}  ({len(element_rows)} rows)")

    # ---- 1. retained element counts, before and after -------------------
    print("\n1. retained elements per image: vlm_kept (before) -> sam3_present (after)")
    print(f"{'class':10s} {'incl':>4s}  before -> after")
    before_total = after_total = 0
    outline_only_before = outline_only_after = 0
    for class_name in CLASSES:
        subset = [r for r in results if r["class"] == class_name]
        if not subset:
            continue
        pairs = []
        for result in sorted(subset, key=lambda r: r["image_id"]):
            before = sum(row["in_vlm_kept"] for row in result["elements"])
            after = result["n_present"]
            pairs.append((before, after))
            before_total += before
            after_total += after
            outline_only_before += before == 0
            outline_only_after += after == 0
        incl = len(class_elements(class_name))
        print(f"{class_name:10s} {incl:4d}  " +
              "  ".join(f"{b}->{a}" for b, a in pairs))
    n_images = len(results)
    print(f"\n  total retained: {before_total} -> {after_total} "
          f"over {n_images} images "
          f"({before_total / n_images:.1f} -> {after_total / n_images:.1f} per image)")
    print(f"  2. outline-only images: {outline_only_before} -> {outline_only_after}")

    # ---- 3. recovery of what the VLM filter dropped ---------------------
    dropped = [r for r in element_rows if not r["in_vlm_kept"]]
    recovered = [r for r in dropped if r["sam3_present"]]
    print(f"\n3. elements the VLM route never had: {len(dropped)}")
    print(f"   of those, SAM3 returns a mask for: {len(recovered)} "
          f"({len(recovered) / max(len(dropped), 1):.1%})")
    print(f"   weight recovered, summed over images: "
          f"{sum(r['weight'] for r in recovered)} "
          f"(mean {sum(r['weight'] for r in recovered) / n_images:.1f} per image "
          f"out of {WEIGHT_TOTAL})")
    per_class = defaultdict(lambda: [0, 0])
    for row in recovered:
        per_class[row["class_name"]][0] += 1
        per_class[row["class_name"]][1] += row["weight"]
    print(f"   {'class':10s} {'n':>3s} {'weight/img':>10s}")
    for class_name in CLASSES:
        count, weight = per_class.get(class_name, (0, 0))
        images = sum(1 for r in results if r["class"] == class_name) or 1
        print(f"   {class_name:10s} {count:3d} {weight / images:10.1f}")

    # ---- 4. the two named failure cases ---------------------------------
    print("\n4. the two known failure cases")
    for class_name, element_id in (("house", "attic_window"),
                                   ("bicycle", "saddle")):
        rows = [r for r in element_rows
                if r["class_name"] == class_name and r["element_id"] == element_id]
        if not rows:
            print(f"   {class_name}/{element_id}: not in the target set")
            continue
        print(f"   {class_name}/{element_id}: weight {rows[0]['weight']}, "
              f"present {sum(r['sam3_present'] for r in rows)}/{len(rows)}, "
              f"in vlm_kept {sum(r['in_vlm_kept'] for r in rows)}/{len(rows)}, "
              f"scores {[round(r['sam3_score'], 3) for r in rows]}")

    # ---- 5. is the thin flag right? -------------------------------------
    print("\n5. thin flag against measured presence")
    by_element = defaultdict(list)
    for row in element_rows:
        by_element[(row["class_name"], row["element_id"])].append(row)
    thin_rows = [r for r in element_rows if r["thin"]]
    print(f"   thin=true elements: present "
          f"{sum(r['sam3_present'] for r in thin_rows)}/{len(thin_rows)} "
          f"({sum(r['sam3_present'] for r in thin_rows) / max(len(thin_rows), 1):.1%})")
    plain = [r for r in element_rows if not r["thin"]]
    print(f"   thin=false elements: present "
          f"{sum(r['sam3_present'] for r in plain)}/{len(plain)} "
          f"({sum(r['sam3_present'] for r in plain) / max(len(plain), 1):.1%})")
    print("   flag misses: thin=false but never present")
    for (class_name, element_id), rows in sorted(by_element.items()):
        rate = sum(r["sam3_present"] for r in rows) / len(rows)
        if not rows[0]["thin"] and rate <= 0.2:
            print(f"     {class_name}/{element_id:22s} present {rate:.0%} "
                  f"weight {rows[0]['weight']:2d} "
                  f"max score {max(r['sam3_score'] for r in rows):.3f}")
    print("   mis-flagged: thin=true but usually present")
    for (class_name, element_id), rows in sorted(by_element.items()):
        rate = sum(r["sam3_present"] for r in rows) / len(rows)
        if rows[0]["thin"] and rate >= 0.6:
            print(f"     {class_name}/{element_id:22s} present {rate:.0%} "
                  f"weight {rows[0]['weight']:2d}")

    # ---- 7. body and the area filter ------------------------------------
    print("\n7. body and the other region elements: area ratio and rejection")
    print(f"   {'class':10s} {'element':12s} {'present':>7s} {'rejected':>8s} "
          f"{'area ratio q1/med/q3':>24s}")
    for class_name in CLASSES:
        table = load_weight_table(class_name)["elements"]
        for element_id, entry in table.items():
            if entry["category"] != "region" or not entry["include"]:
                continue
            rows = by_element.get((class_name, element_id), [])
            if not rows:
                continue
            ratios = sorted(r["area_ratio"] for r in rows if r["area_ratio"] > 0)
            summary = "-"
            if ratios:
                quart = statistics.quantiles(ratios, n=4) if len(ratios) > 1 else [
                    ratios[0], ratios[0], ratios[0]]
                summary = (f"{quart[0]:.2f} / {statistics.median(ratios):.2f}"
                           f" / {quart[2]:.2f}")
            print(f"   {class_name:10s} {element_id:12s} "
                  f"{sum(r['sam3_present'] for r in rows):3d}/{len(rows):<3d} "
                  f"{sum(r['area_rejected'] for r in rows):8d} {summary:>24s}")

    # ---- 4-stage loss decomposition -------------------------------------
    print("\nloss decomposition over the class weight table (mean of 100)")
    verification = load_mask_verification()
    stages = defaultdict(float)
    banned = {"body"}
    for result in results:
        rows = result["elements"]
        sent = {row["element_id"] for row in rows}
        table = load_weight_table(result["class"])["elements"]
        stages["excluded_unreliable"] += sum(
            entry["weight"] for name, entry in table.items()
            if entry["include"] and name not in sent
            and verification.get(f"{result['class']}/{name}", {}).get("status")
            == "unreliable"
        )
        stages["excluded_duplicate"] += sum(
            entry["weight"] for name, entry in table.items()
            if entry["include"] and name not in sent
            and verification.get(f"{result['class']}/{name}", {}).get("status")
            == "duplicate_of"
        )
        stages["sent"] += sum(r["weight"] for r in rows)
        stages["vlm_raw"] += sum(r["weight"] for r in rows if r["in_vlm_raw"])
        stages["vlm_banned"] += sum(
            r["weight"] for r in rows
            if not r["in_vlm_raw"] and r["element_id"] in banned
        )
        stages["detected"] += sum(r["weight"] for r in rows if r["sam3_detected"])
        stages["present"] += sum(r["weight"] for r in rows if r["sam3_present"])
        for row in rows:
            if row["sam3_present"] or not row["sam3_detected"]:
                continue
            reasons = {item["reason"] for item in row["rejected"]}
            if "max_part_area_ratio_union" in reasons:
                stages["area_union"] += row["weight"]
            elif "max_part_area_ratio" in reasons:
                stages["area_per_mask"] += row["weight"]
            else:
                stages["area_min"] += row["weight"]
    for key in stages:
        stages[key] /= n_images
    print(f"  all included elements                        {WEIGHT_TOTAL:6.1f}")
    print(f"  minus verified-wrong elements                {stages['sent']:6.1f}"
          f"   (unreliable {stages['excluded_unreliable']:.1f}, "
          f"duplicate_of {stages['excluded_duplicate']:.1f})")
    print(f"  the VLM route would enumerate                {stages['vlm_raw']:6.1f}"
          f"   (of the loss, {stages['vlm_banned']:.1f} is the parser's banned list)")
    print(f"  SAM3 returns a detection                     {stages['detected']:6.1f}")
    print(f"  survives the area filters                    {stages['present']:6.1f}"
          f"   (per-mask {stages['area_per_mask']:.1f}, "
          f"union {stages['area_union']:.1f}, min area {stages['area_min']:.1f})")

    # ---- 6. the two contrasting failure modes ---------------------------
    print("\n6. fish and guitar: the two kinds of loss")
    for class_name in ("fish", "guitar"):
        subset = [r for r in results if r["class"] == class_name]
        rows = [r for r in element_rows if r["class_name"] == class_name]
        images = len(subset)
        thin_weight = sum(
            entry["weight"] for entry in
            load_weight_table(class_name)["elements"].values()
            if entry["include"]
        ) and sum(
            row["weight"] for row in rows[:len(rows) // images]
            if row["thin"]
        )
        print(
            f"   {class_name}: static upper bound 1.00, "
            f"reachable ceiling {1 - thin_weight / WEIGHT_TOTAL:.2f} "
            f"(thin weight {thin_weight}), "
            f"measured present {sum(r['sam3_present'] for r in rows) / images:.1f}"
            f"/{len(rows) / images:.0f} elements, "
            f"weight {sum(r['weight'] for r in rows if r['sam3_present']) / images:.1f}"
            f"/100"
        )
        missing = defaultdict(int)
        for row in rows:
            if not row["sam3_present"]:
                missing[row["element_id"]] += row["weight"]
        top = sorted(missing.items(), key=lambda kv: -kv[1])[:5]
        print("     largest unreached weight: " + ", ".join(
            f"{name}={value / images:.1f}" for name, value in top))

    # ---- 8/9. allocation on the measured sets ---------------------------
    print("\n8/9. allocated_weight_fraction on the measured present sets")
    enumerations, _ = load_enumerations(DEFAULT_CACHE)
    alloc_rows = []
    for weight_source in ("table", "vlm"):
        for instance_floor in ("per_element", "none"):
            for total_points in args.stroke_counts:
                per_class = defaultdict(list)
                for result in results:
                    elements = class_elements(result["class"])
                    present = {
                        row["element_id"] for row in result["elements"]
                        if row["sam3_present"]
                    }
                    driving = None
                    if weight_source == "vlm":
                        driving = enumerations[
                            (result["class"], result["image_id"])
                        ]["vlm_weights"]
                    measured = measure_set(
                        elements, present, total_points, args.beta,
                        instance_floor, 0.05, driving_weights=driving,
                    )
                    per_class[result["class"]].append(
                        measured["allocated_weight_fraction"]
                    )
                    alloc_rows.append({
                        "weight_source": weight_source,
                        "instance_floor": instance_floor,
                        "n": total_points, "beta": args.beta,
                        "class_name": result["class"],
                        "image_id": result["image_id"],
                        "allocated_weight_fraction":
                            measured["allocated_weight_fraction"],
                        "n_allocated": measured["n_allocated"],
                    })
                means = {k: sum(v) / len(v) for k, v in per_class.items()}
                print(f"  {weight_source:6s} {instance_floor:12s} n={total_points:2d} "
                      + " ".join(f"{means.get(c, 0):.2f}" for c in CLASSES)
                      + f"  mean {sum(means.values()) / len(means):.3f}")
    write_csv(out / "element_recovery_allocation.csv", alloc_rows)
    print(f"\nwrote {out / 'element_recovery_allocation.csv'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
