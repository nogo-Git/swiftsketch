"""Recognition only, as the element evaluator computes it (GPU, run with the Qwen env).

scripts/evaluate_directory.py of ~/sketch/eval/element_evaluator also runs the Qwen VLM for
the element coverage, which the scores here do not use. This calls the same recognition:
CLIPRecognitionScorer (openai/clip-vit-large-patch14, its default prompts) over the classes
of the CommonSketch element database (scripts/evaluate.py, DEFAULT_COMMONSENSE_JSON, no
class excluded), recognition_score = score_details(...)["target_probability"].

Usage: python tools/swiftsketch_recognition.py INPUT_CSV OUTPUT_CSV
       (columns sample_id, sketch_image, class_name, stroke_count)
"""

import csv
import sys
from pathlib import Path

EVALUATOR = Path.home() / "sketch/eval/element_evaluator"


def main():
    sys.path.insert(0, str(EVALUATOR))
    from scripts.evaluate import DEFAULT_COMMONSENSE_JSON
    from src.commonsense import load_element_database
    from src.recognition import CLIPRecognitionScorer

    scorer = CLIPRecognitionScorer(list(load_element_database(str(DEFAULT_COMMONSENSE_JSON))), device="cuda")
    rows = list(csv.DictReader(open(sys.argv[1], newline="")))
    out = []
    for r in rows:
        d = scorer.score_details(r["sketch_image"], r["class_name"])
        out.append({"sample_id": r["sample_id"], "class_name": r["class_name"], "stroke_count": r["stroke_count"],
                    "sketch_image": r["sketch_image"], "recognition_score": d["target_probability"],
                    "target_rank": d["target_rank"]})
    tmp = Path(sys.argv[2] + ".tmp")
    with tmp.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0]))
        w.writeheader()
        w.writerows(out)
    tmp.rename(sys.argv[2])
    return 0


if __name__ == "__main__":
    sys.exit(main())
