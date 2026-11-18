"""Recognition with another CLIP, for reference: OpenCLIP ViT-H/14 (laion2b_s32b_b79k), used neither by the
evaluation (ViT-L/14 of openai, tools/swiftsketch_recognition.py) nor by the training (ViT-B/32 of openai).

As the evaluation's recognition (the element evaluator's CLIPRecognitionScorer): zero-shot
classification over the classes of the CommonSketch element database (the same list, normalization
and prompts "a sketch of a {}" / "a line drawing of a {}", the prompts' features averaged per class),
softmax of the cosines times the model's logit scale; the score is the probability of the true class.
The image goes through OpenCLIP's own preprocessing.

    score(items, device) -> [probability]    items: [(png path, class name)]

Usage: python tools/recognition_openclip.py INPUT_CSV OUTPUT_CSV  (columns sketch_image, class_name; GPU)
"""

import csv
import sys
from pathlib import Path

EVALUATOR = Path.home() / "sketch/eval/element_evaluator"
MODEL, PRETRAINED = "ViT-H-14", "laion2b_s32b_b79k"
TEMPLATES = ("a sketch of a {}", "a line drawing of a {}")


class Scorer:
    def __init__(self, device="cuda"):
        import open_clip
        import torch

        sys.path.insert(0, str(EVALUATOR))
        from scripts.evaluate import DEFAULT_COMMONSENSE_JSON
        from src.commonsense import load_element_database, normalize_class_name

        self.norm = normalize_class_name
        self.classes = list(load_element_database(str(DEFAULT_COMMONSENSE_JSON)))
        self.index = {normalize_class_name(c): i for i, c in enumerate(self.classes)}
        if len(self.index) != len(self.classes):
            raise SystemExit("candidate classes with the same normalized name")
        self.device = device
        self.model, _, self.preprocess = open_clip.create_model_and_transforms(MODEL, pretrained=PRETRAINED, device=device)
        self.model.eval()
        tok = open_clip.get_tokenizer(MODEL)
        prompts = [t.format(normalize_class_name(c)) for c in self.classes for t in TEMPLATES]
        feats = []
        with torch.inference_mode():
            for s in range(0, len(prompts), 128):
                f = self.model.encode_text(tok(prompts[s:s + 128]).to(device)).float()
                feats.append(f / f.norm(dim=-1, keepdim=True))
        f = torch.cat(feats).reshape(len(self.classes), len(TEMPLATES), -1).mean(1)
        self.text = f / f.norm(dim=-1, keepdim=True)
        self.scale = float(self.model.logit_scale.exp())

    def score(self, items, batch=64):
        import torch
        from PIL import Image

        out = []
        for s in range(0, len(items), batch):
            chunk = items[s:s + batch]
            x = torch.stack([self.preprocess(Image.open(p).convert("RGB")) for p, _ in chunk]).to(self.device)
            with torch.inference_mode():
                f = self.model.encode_image(x).float()
                f = f / f.norm(dim=-1, keepdim=True)
                prob = (self.scale * f @ self.text.T).softmax(-1)
            for j, (_, c) in enumerate(chunk):
                out.append(float(prob[j, self.index[self.norm(c)]]))
        return out


def main():
    rows = list(csv.DictReader(open(sys.argv[1], newline="")))
    scores = Scorer().score([(r["sketch_image"], r["class_name"]) for r in rows])
    tmp = Path(sys.argv[2] + ".tmp")
    with tmp.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]) + ["recognition_h14"])
        w.writeheader()
        for r, s in zip(rows, scores):
            w.writerow({**r, "recognition_h14": s})
    tmp.rename(sys.argv[2])
    return 0


if __name__ == "__main__":
    sys.exit(main())
