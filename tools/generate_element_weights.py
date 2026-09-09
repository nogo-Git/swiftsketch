"""Draft one element weight table per class with an image-free VLM call.

The VLM is called here and nowhere else in the pipeline: the tables it drafts
are reviewed by hand, committed, and read afterwards as fixed data. Existing
tables are never overwritten without ``--force``.

Run with the Qwen environment, for example:
  conda run -n mysketch_env_qwen python tools/generate_element_weights.py
"""

import argparse
import datetime
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "ControlSketch"))

from element_candidates import (  # noqa: E402
    DEFAULT_COMMONSKETCH_ELEMENTS,
    load_commonsense_elements,
)
from element_weight_table import (  # noqa: E402
    DEFAULT_WEIGHT_ROOT,
    build_table,
    build_weight_prompt,
    parse_weight_table,
    validate_table,
    weight_table_path,
)

DEFAULT_CLASSES = (
    "airplane", "bicycle", "elephant", "fish", "flower",
    "guitar", "horse", "house", "rabbit", "teapot",
)
DEFAULT_MODEL = "Qwen/Qwen2.5-VL-7B-Instruct"


def build_arg_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--classes", nargs="+", default=list(DEFAULT_CLASSES))
    parser.add_argument(
        "--commonsketch-elements-path", default=str(DEFAULT_COMMONSKETCH_ELEMENTS)
    )
    parser.add_argument("--output-dir", default=str(DEFAULT_WEIGHT_ROOT))
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--temperature", type=float, default=0.0,
        help="0 runs greedy decoding, which keeps the draft reproducible",
    )
    parser.add_argument(
        "--force", action="store_true",
        help="regenerate tables that already exist, discarding any review",
    )
    parser.add_argument(
        "--check", action="store_true",
        help="validate the committed tables without calling the model",
    )
    parser.add_argument(
        "--print-prompt", action="store_true",
        help="print the prompt for each class and exit without calling the model",
    )
    return parser


def _class_elements(class_name, elements_path):
    return load_commonsense_elements(elements_path, class_name)


def check_tables(classes, elements_path, output_dir):
    failures = 0
    for class_name in classes:
        path = weight_table_path(class_name, output_dir)
        if not path.is_file():
            print(f"MISSING {class_name}: {path}")
            failures += 1
            continue
        table = json.loads(path.read_text(encoding="utf-8"))
        problems = validate_table(table, _class_elements(class_name, elements_path))
        if not table.get("reviewed", False):
            problems.append("reviewed is false")
        if problems:
            failures += 1
            print(f"FAIL {class_name}")
            for problem in problems:
                print(f"  - {problem}")
        else:
            included = sum(
                1 for entry in table["elements"].values() if entry["include"]
            )
            print(
                f"OK {class_name}: {len(table['elements'])} elements, "
                f"{included} included, weights sum to 100"
            )
    return failures


def generate_tables(args):
    from semantic_part_enumerator import _generate_qwen_vl, _load_qwen_vl

    output_dir = Path(args.output_dir)
    raw_dir = output_dir / "_raw"
    pending = []
    for class_name in args.classes:
        path = weight_table_path(class_name, output_dir)
        if path.is_file() and not args.force:
            print(f"SKIP {class_name}: {path} exists (use --force to regenerate)")
            continue
        pending.append((class_name, path))
    if not pending:
        print("nothing to generate")
        return 0

    import torch

    device_name = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"loading {args.model} on {device_name}", flush=True)
    model, processor, family = _load_qwen_vl(args.model, device_name)
    generated_at = datetime.date.today().isoformat()
    failures = 0

    output_dir.mkdir(parents=True, exist_ok=True)
    raw_dir.mkdir(parents=True, exist_ok=True)
    for class_name, path in pending:
        elements = _class_elements(class_name, args.commonsketch_elements_path)
        prompt = build_weight_prompt(class_name, elements)
        raw_text = _generate_qwen_vl(
            model, processor, family, None, prompt,
            seed=args.seed, temperature=args.temperature,
        )
        (raw_dir / f"{class_name}.txt").write_text(raw_text, encoding="utf-8")
        try:
            entries, problems = parse_weight_table(raw_text, elements, class_name)
        except (json.JSONDecodeError, TypeError, ValueError) as error:
            print(f"FAIL {class_name}: {error}")
            failures += 1
            continue
        table = build_table(
            class_name, entries, args.model, generated_at, prompt=prompt
        )
        path.write_text(
            json.dumps(table, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        print(f"WROTE {path}")
        for problem in problems + validate_table(table, elements):
            print(f"  review: {problem}")
    return failures


def main(argv=None):
    args = build_arg_parser().parse_args(argv)
    if args.print_prompt:
        for class_name in args.classes:
            elements = _class_elements(class_name, args.commonsketch_elements_path)
            print(build_weight_prompt(class_name, elements))
        return 0
    if args.check:
        return 1 if check_tables(
            args.classes, args.commonsketch_elements_path, args.output_dir
        ) else 0
    return 1 if generate_tables(args) else 0


if __name__ == "__main__":
    sys.exit(main())
