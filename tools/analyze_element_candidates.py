#!/usr/bin/env python3
"""Summarize candidate adoption, weight shifts, and count-budget overflow."""

import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "ControlSketch"))

from element_vocab import ElementVocabulary


def read_meta(path):
    return json.loads(path.read_text(encoding="utf-8"))


def discover(root):
    records = []
    for path in sorted(Path(root).glob("*/*/*/meta.json")):
        meta = read_meta(path)
        meta["_path"] = str(path)
        records.append(meta)
    if not records:
        raise ValueError(f"No meta.json files under {root}")
    return records


def unique_images(records):
    selected = {}
    for meta in records:
        key = (meta["class"], meta["image_id"])
        previous = selected.get(key)
        if previous and previous["cache_hash"] != meta["cache_hash"]:
            raise ValueError(f"Multiple semantic caches for {key}")
        selected[key] = meta
    return selected


def write_csv(path, rows, fields):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def adoption_rows(candidate_images):
    totals = defaultdict(lambda: {"images": 0, "offered": 0, "adopted": 0,
                                  "independent": 0})
    for (class_name, _), meta in candidate_images.items():
        offered = set(meta.get("candidates_offered", []))
        adopted = {
            part["matched_candidate"] for part in meta.get("parts", [])
            if part.get("matched_candidate") is not None
        }
        values = totals[class_name]
        values["images"] += 1
        values["offered"] += len(offered)
        values["adopted"] += len(adopted)
        values["independent"] += sum(
            not part.get("from_candidate", False)
            for part in meta.get("parts", [])
        )
    rows = []
    for class_name, values in sorted(totals.items()):
        offered = values["offered"]
        rows.append({
            "class": class_name,
            "images": values["images"],
            "candidates_offered": offered,
            "candidates_adopted": values["adopted"],
            "adoption_rate": values["adopted"] / offered if offered else "",
            "parts_not_offered": values["independent"],
        })
    return rows


def part_map(meta, vocabulary):
    result = {}
    class_name = meta["class"]
    for part in meta.get("parts", []):
        name = vocabulary.normalize(part["name"], class_name)[0]
        result[name] = part
    return result


def weight_shift_rows(baseline_images, candidate_images, vocabulary):
    rows = []
    for key in sorted(set(baseline_images) & set(candidate_images)):
        left = part_map(baseline_images[key], vocabulary)
        right = part_map(candidate_images[key], vocabulary)
        for name in sorted(set(left) & set(right)):
            before = float(left[name]["weight"])
            after = float(right[name]["weight"])
            rows.append({
                "class": key[0], "image_id": key[1], "part": name,
                "weight_none": before,
                "weight_commonsketch": after,
                "weight_shift": after - before,
                "was_none_top_weight": int(
                    before == max(float(item["weight"]) for item in left.values())
                ),
            })
    return rows


def budget_rows(records):
    rows = []
    for meta in records:
        count_sum = sum(int(part.get("count", 1)) for part in meta.get("parts", []))
        budget = int(meta["n"])
        rows.append({
            "class": meta["class"], "image_id": meta["image_id"],
            "n": budget, "seed": int(meta["seed"]),
            "count_sum": count_sum,
            "count_exceeds_n": int(count_sum > budget),
        })
    return rows


def known_failure_rows(candidate_images):
    rows = []
    for key, element in (("house", "attic_window"), ("bicycle", "saddle")):
        for (class_name, image_id), meta in sorted(candidate_images.items()):
            if class_name != key:
                continue
            adopted = any(
                part.get("matched_candidate") == element
                for part in meta.get("parts", [])
            )
            retained = any(
                part.get("matched_candidate") == element
                for part in meta.get("sam_retained_parts", [])
            )
            rows.append({
                "class": class_name, "image_id": image_id, "element": element,
                "offered": int(element in meta.get("candidates_offered", [])),
                "adopted": int(adopted), "sam_mask_obtained": int(retained),
            })
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--none-root", type=Path, required=True)
    parser.add_argument("--commonsketch-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs/analysis")
    args = parser.parse_args()
    baseline = discover(args.none_root)
    candidates = discover(args.commonsketch_root)
    baseline_images = unique_images(baseline)
    candidate_images = unique_images(candidates)
    vocabulary = ElementVocabulary()

    adoption = adoption_rows(candidate_images)
    shifts = weight_shift_rows(baseline_images, candidate_images, vocabulary)
    budgets = budget_rows(candidates)
    known = known_failure_rows(candidate_images)
    write_csv(args.output_dir / "candidate_adoption.csv", adoption, list(adoption[0]))
    write_csv(args.output_dir / "weight_shift.csv", shifts, [
        "class", "image_id", "part", "weight_none", "weight_commonsketch",
        "weight_shift", "was_none_top_weight",
    ])
    write_csv(args.output_dir / "count_budget.csv", budgets, list(budgets[0]))
    write_csv(args.output_dir / "known_failures.csv", known, list(known[0]))
    print(json.dumps({
        "candidate_images": len(candidate_images),
        "shared_images": len(set(baseline_images) & set(candidate_images)),
        "count_exceeds_n": sum(row["count_exceeds_n"] for row in budgets),
        "output_dir": str(args.output_dir),
    }, indent=2))


if __name__ == "__main__":
    main()
