"""Run the element evaluator's Coverage with a different Qwen VLM as the judge.

Prompts, image loading, validation/retries and scoring are the evaluator's own
(/home/takei/sketch/eval/element_evaluator); only the model class used to load
--model_name changes, so Qwen3-VL can be loaded. Decoding stays greedy
(do_sample=False, i.e. temperature 0). CLIP recognition is disabled: only
Coverage is wanted, so recognition_score in the output CSV is a 1.0 placeholder.

Run with the mysketch_env_qwen interpreter, e.g.

    CUDA_VISIBLE_DEVICES=1 python tools/evaluate_coverage_vlm.py \
        --model_name Qwen/Qwen3-VL-8B-Instruct --input_csv IN.csv \
        --output_csv OUT.csv --output_json_dir DETAILS --cache_dir CACHE
"""

import json
import platform
import sys
import time
from pathlib import Path

EVALUATOR_ROOT = Path("/home/takei/sketch/eval/element_evaluator")
sys.path.insert(0, str(EVALUATOR_ROOT))

import scripts.evaluate as evaluate_cli  # noqa: E402
import scripts.evaluate_directory as evaluate_directory  # noqa: E402
from src.evaluator import ElementEvaluator  # noqa: E402
from src.vlm.qwen_backend import QwenVLMBackend  # noqa: E402


class AnyQwenVLMBackend(QwenVLMBackend):
    """QwenVLMBackend whose model class follows the checkpoint (2.5-VL or 3-VL)."""

    def _load(self) -> None:
        if self._model is not None:
            return
        if "Qwen3-VL" not in self.model_name:
            super()._load()
            return
        import torch
        from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

        device_map = "auto" if self.device == "cuda" else self.device
        self._model = Qwen3VLForConditionalGeneration.from_pretrained(
            self.model_name, torch_dtype=getattr(torch, self.dtype), device_map=device_map
        ).eval()
        self._processor = AutoProcessor.from_pretrained(self.model_name)


def run_info(model_name: str) -> dict:
    import torch
    import transformers
    from huggingface_hub import snapshot_download
    from transformers import GenerationConfig

    snapshot = Path(snapshot_download(model_name, local_files_only=True))
    generation = GenerationConfig.from_pretrained(model_name).to_dict()
    return {
        "model_name": model_name,
        "model_revision": snapshot.name,
        "decoding": {"do_sample": False, "max_new_tokens": 2048, "use_cache": True,
                     "note": "do_sample=False overrides the checkpoint's sampling "
                             "defaults (greedy = temperature 0); other logits "
                             "processors in generation_config (e.g. repetition_penalty) "
                             "still apply"},
        "checkpoint_generation_config": {k: generation.get(k) for k in (
            "do_sample", "temperature", "top_p", "top_k", "repetition_penalty")},
        "dtype": "bfloat16",
        "prompt_version": QwenVLMBackend.prompt_version,
        "visibility_prompt_version": QwenVLMBackend.visibility_prompt_version,
        "representation_prompt_version": QwenVLMBackend.representation_prompt_version,
        "recognition": "disabled",
        "python": platform.python_version(),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "transformers": transformers.__version__,
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
    }


def main() -> None:
    evaluate_cli.QwenVLMBackend = AnyQwenVLMBackend
    if "--disable_recognition" not in sys.argv:
        sys.argv.append("--disable_recognition")
    model_name = sys.argv[sys.argv.index("--model_name") + 1]
    output_csv = Path(sys.argv[sys.argv.index("--output_csv") + 1])

    times = []
    original = ElementEvaluator.evaluate

    def timed(self, *args, **kwargs):
        start = time.perf_counter()
        result = original(self, *args, **kwargs)
        times.append({"sketch": args[1], "seconds": time.perf_counter() - start,
                      "visibility_cache_hit": result["cache"]["visibility_hit"],
                      "attempts": result["vlm_attempts"]})
        return result

    ElementEvaluator.evaluate = timed
    start = time.perf_counter()
    evaluate_directory.main()
    import torch

    info = run_info(model_name)
    info.update(
        wall_seconds=time.perf_counter() - start,
        peak_allocated_gib=torch.cuda.max_memory_allocated() / 2**30,
        peak_reserved_gib=torch.cuda.max_memory_reserved() / 2**30,
        per_image=times,
    )
    output_csv.with_suffix(".run.json").write_text(json.dumps(info, indent=2) + "\n")
    print(f"peak allocated {info['peak_allocated_gib']:.2f} GiB, "
          f"reserved {info['peak_reserved_gib']:.2f} GiB, wall {info['wall_seconds']:.0f}s")


if __name__ == "__main__":
    main()
