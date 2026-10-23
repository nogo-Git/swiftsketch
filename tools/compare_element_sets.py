"""Measure B_vis minus cached VLM parts; never invoke generation or evaluators.

Run with conda run -n mysketch_env python tools/compare_element_sets.py.
"""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import sys
import warnings

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "ControlSketch"))

from element_vocab import ElementVocabulary
from element_analysis_common import (
    DEFAULT_EVAL, DEFAULT_RUNS, detail_key, discover_runs, read_json, write_csv,
)

BUCKETS = ("A_and_Bvis", "Bvis_not_A", "A_not_Bvis", "B_not_visible")


def load_visibility(root):
    grouped = defaultdict(list)
    for path in sorted(Path(root).rglob("*.json")):
        detail = read_json(path)
        if "reference_visibility" in detail and "class_name" in detail:
            grouped[detail_key(detail)].append((path, detail["reference_visibility"]))
    selected = {}
    conflicting_images = conflicting_details = 0
    for key, entries in grouped.items():
        entries.sort(key=lambda entry: ("normal" not in entry[0].parts, str(entry[0])))
        chosen = entries[0][1]
        conflicts = sum(values != chosen for _, values in entries)
        if conflicts:
            conflicting_images += 1
            conflicting_details += conflicts
            warnings.warn(f"Visibility conflict {key}: {conflicts} details; using {entries[0][0]}")
        selected[key] = chosen
    return selected, {
        "visibility_detail_count": sum(map(len, grouped.values())),
        "visibility_unique_images": len(grouped),
        "visibility_conflicting_images": conflicting_images,
        "visibility_conflicting_details": conflicting_details,
        "visibility_selection": "normal first, then lexicographic path",
    }


def representation_counts(eval_root):
    counts = defaultdict(Counter)
    count = 0
    roots = sorted(Path(eval_root).glob("outputs_eval_*"))
    for root in roots:
        for path in sorted(root.rglob("*.json")):
            detail = read_json(path)
            if "sketch_representation" not in detail or "class_name" not in detail:
                continue
            count += 1
            for element, score in detail["sketch_representation"].items():
                stats = counts[(detail["class_name"], element)]
                stats["n"] += 1
                stats["represented"] += float(score) > 0
    if not count:
        raise ValueError(f"No evaluation representation details in {eval_root}")
    return counts, count, len(roots)


def compare_sample(class_name, sample_id, parts, elements, visibility, vocab,
                   threshold=0.0, representations=None):
    names = [element["name"] for element in elements]
    raw = [part["name"] for part in parts["vlm_parts"]]
    kept = [part["name"] for part in parts["parts"]]
    dropped = parts.get("sam_dropped_parts", [])

    def mapped(values):
        result = {}
        for value in values:
            matched, via = vocab.match(value, names, class_name)
            key = matched or vocab.normalize(value, class_name)[0]
            # Preserve the strongest evidence when raw names collapse.
            if key not in result or via == "exact":
                result[key] = via
        return result

    raw_map, kept_map, dropped_map = map(mapped, (raw, kept, dropped))
    optional = {element["name"]: bool(element.get("optional", False)) for element in elements}
    rows = []
    for element in sorted(set(names) | set(raw_map)):
        in_b = element in names
        if in_b and element not in visibility:
            raise ValueError(f"Missing visibility for {class_name}/{sample_id}/{element}")
        score = float(visibility[element]) if in_b else None
        visible = in_b and score > 0 and score >= threshold
        in_raw = element in raw_map
        if visible:
            bucket = "A_and_Bvis" if in_raw else "Bvis_not_A"
        else:
            bucket = "A_not_Bvis" if in_raw else "B_not_visible"
        stats = (representations or {}).get((class_name, element), {})
        n = stats.get("n", 0) if bucket == "Bvis_not_A" else 0
        represented = stats.get("represented", 0) if n else ""
        rows.append({
            "class_name": class_name, "sample_id": sample_id, "element": element,
            "in_A_raw": int(in_raw), "in_A_kept": int(element in kept_map),
            "in_B": int(in_b), "in_B_vis": int(visible),
            "visibility_score": score if score is not None else "",
            "sam_dropped": int(element in dropped_map), "bucket": bucket,
            "matched_via": raw_map.get(element, "unmatched"),
            "optional": int(optional[element]) if in_b else "",
            "representation_n": n if bucket == "Bvis_not_A" else "",
            "representation_positive": represented,
            "representation_rate": represented / n if n else "",
        })
    return rows


def summarize(rows):
    summaries = []
    for class_name in sorted({row["class_name"] for row in rows}):
        group = [row for row in rows if row["class_name"] == class_name]
        counts = Counter(row["bucket"] for row in group)
        visible = sum(row["in_B_vis"] for row in group)
        summaries.append({
            "class_name": class_name,
            "n_images": len({row["sample_id"] for row in group}),
            **{bucket: counts[bucket] for bucket in BUCKETS},
            "n_B_vis": visible,
            "missing_ratio": counts["Bvis_not_A"] / visible if visible else "",
            "n_A_raw": sum(row["in_A_raw"] for row in group),
            "n_A_kept": sum(row["in_A_kept"] for row in group),
            "Bvis_not_A_kept": sum(row["in_B_vis"] and not row["in_A_kept"] for row in group),
            "sam_dropped": sum(row["sam_dropped"] for row in group),
        })
    return summaries


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs-root", type=Path, default=DEFAULT_RUNS)
    parser.add_argument("--cache-dir", type=Path)
    parser.add_argument("--commonsketch-json", type=Path, default=Path.home() / "sketch/sea/data/CommonSketch/metadata/commonsense_elements.json")
    parser.add_argument("--visibility-root", type=Path, default=DEFAULT_EVAL / "outputs_eval_20260825")
    parser.add_argument("--eval-root", type=Path, default=DEFAULT_EVAL)
    parser.add_argument("--visibility-threshold", type=float, default=0.0)
    parser.add_argument("--normalization-json", type=Path, default=ROOT / "configs/element_normalization.json")
    parser.add_argument("--synonyms-json", type=Path, default=ROOT / "configs/element_synonyms.json")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "scores")
    args = parser.parse_args()
    if not 0 <= args.visibility_threshold <= 1:
        parser.error("--visibility-threshold must be in [0, 1]")
    vocab = ElementVocabulary(args.normalization_json, args.synonyms_json)
    runs = discover_runs(args.runs_root)
    b = read_json(args.commonsketch_json.expanduser())
    visibility, audit = load_visibility(args.visibility_root)
    representations, count, n_roots = representation_counts(args.eval_root)
    cache_dir = args.cache_dir or args.runs_root / "cache"
    rows = []
    for (class_name, sample_id), run in sorted(runs.items()):
        parts = read_json(cache_dir / run["cache_hash"] / "parts.json")
        rows.extend(compare_sample(class_name, sample_id, parts, b[class_name]["elements"],
                                   visibility[(class_name, sample_id)], vocab,
                                   args.visibility_threshold, representations))
    write_csv(args.output_dir / "element_set_diff.csv", rows)
    write_csv(args.output_dir / "element_set_diff_summary.csv", summarize(rows))
    visible = sum(row["in_B_vis"] for row in rows)
    missing = sum(row["bucket"] == "Bvis_not_A" for row in rows)
    audit.update({
        "runs_root": str(args.runs_root.resolve()),
        "visibility_root": str(args.visibility_root.resolve()),
        "eval_root": str(args.eval_root.resolve()),
        "run_images": len(runs), "element_rows": len(rows),
        "representation_detail_count": count, "representation_output_roots": n_roots,
        "representation_denominator": "all available output detail JSONs per class/element, including repeated experiments; not independent trials",
        "visibility_threshold": args.visibility_threshold,
        "n_B_vis": visible, "n_Bvis_not_A": missing,
        "missing_ratio": missing / visible if visible else None,
        "low_representation_missing_rows": sum(row["bucket"] == "Bvis_not_A" and row["representation_rate"] != "" and row["representation_rate"] < 0.5 for row in rows),
    })
    (args.output_dir / "element_set_diff_audit.json").write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(audit, indent=2))
    for row in rows:
        if (row["class_name"], row["element"]) in (("house", "attic_window"), ("bicycle", "saddle")):
            print(f"{row['sample_id']}/{row['element']}: {row['bucket']} sam_dropped={row['sam_dropped']} representation={row['representation_rate']} n={row['representation_n']}")


if __name__ == "__main__":
    main()
