"""Explicit, shared element matching without compound substring matches."""

import json
import re
from pathlib import Path
from typing import Iterable, Optional, Tuple

CONFIG_ROOT = Path(__file__).resolve().parents[1] / "configs"


class ElementVocabulary:
    def __init__(self, normalization_path=CONFIG_ROOT / "element_normalization.json",
                 synonyms_path=CONFIG_ROOT / "element_synonyms.json"):
        self.rules = json.loads(Path(normalization_path).read_text(encoding="utf-8"))
        self.synonyms = json.loads(Path(synonyms_path).read_text(encoding="utf-8"))

    def spelling(self, name: str) -> str:
        name = name.lower().strip().replace("’", "'")
        for separator in self.rules["separators"]:
            name = name.replace(separator, " ")
        return " ".join(name.split())

    def normalize(self, name: str, class_name: str) -> Tuple[str, str]:
        value = self.spelling(name)
        value = re.sub(r"\b([a-z0-9]+)'s\b", r"\1", value)
        articles = set(self.rules.get("articles", ()))
        tokens = [token for token in value.split() if token not in articles]
        value = " ".join(tokens)
        prefix = self.spelling(class_name) + " "
        via = "exact"
        if self.rules["strip_class_prefix"] and value.startswith(prefix):
            value = value[len(prefix):]
            via = "class_prefix"
        forms = self.rules["singular_forms"]
        singular = " ".join(forms.get(token, token) for token in value.split())
        if singular != value and via == "exact":
            via = "plural"
        return singular, via

    def match(self, name: str, candidates: Iterable[str],
              class_name: str) -> Tuple[Optional[str], str]:
        candidates = list(candidates)
        # Exact IDs win over aliases, including B lists containing both aliases.
        for candidate in candidates:
            if self.spelling(name) == self.spelling(candidate):
                return candidate, "exact"
        value, via = self.normalize(name, class_name)
        for candidate in candidates:
            other, other_via = self.normalize(candidate, class_name)
            if value == other:
                reason = (
                    "class_prefix" if "class_prefix" in (via, other_via)
                    else "plural"
                )
                return candidate, reason
        matches = []
        for canonical, aliases in self.synonyms.get(class_name, {}).items():
            group = {
                self.normalize(item, class_name)[0]
                for item in [canonical] + aliases
            }
            if value in group:
                matches.extend(c for c in candidates
                               if self.normalize(c, class_name)[0] in group)
        matches = sorted(set(matches))
        if len(matches) > 1:
            raise ValueError(f"Ambiguous synonym for {class_name}/{name}: {matches}")
        return (matches[0], "synonym") if matches else (None, "unmatched")
