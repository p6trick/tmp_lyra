import argparse
import json
import logging
import math
from html import escape
from pathlib import Path
from tempfile import TemporaryDirectory

from ..common import CONFIG_DIR, write_json
from .stylevector import (
    chat_prefix,
    extract_style_vector,
    generate_responses,
    load_model_and_tokenizer,
)


LOGGER = logging.getLogger(__name__)
TEST_COUNT = 3
LAYER = 17
SEED = 42
MIN_PAIR_WORDS = 20
MAX_PAIR_WORDS = 48
MAX_WORD_RATIO = 1.35
PAIR_ATTEMPTS = 6
SAMPLING = {
    "do_sample": True,
    "temperature": 0.7,
    "top_p": 0.8,
    "top_k": 20,
    "max_new_tokens": 128,
}


def read_prompts(config_path):
    config = json.loads(config_path.read_text(encoding="utf-8"))
    dataset_prompts = config["dataset_prompts"]
    test_prompts = config["test_prompts"]
    if (
        not isinstance(dataset_prompts, list)
        or not isinstance(test_prompts, list)
        or not dataset_prompts
        or len(test_prompts) != TEST_COUNT
    ):
        raise ValueError(f"Provide a nonempty list of dataset prompts and {TEST_COUNT} held-out prompts.")
    prompts = dataset_prompts + test_prompts
    if any(not isinstance(prompt, str) or not prompt.strip() for prompt in prompts):
        raise ValueError("All prompts must be nonempty strings.")
    if len({" ".join(prompt.split()).casefold() for prompt in prompts}) != len(prompts):
        raise ValueError("Dataset and held-out prompts must be distinct.")
    return dataset_prompts, test_prompts


def generate_text(model, tokenizer, prompt, generation_config, **generation_options):
    inputs = tokenizer(chat_prefix(tokenizer, prompt), add_special_tokens=False, return_tensors="pt")
    inputs = inputs.to(model.device)
    output = model.generate(**inputs, generation_config=generation_config, **generation_options)
    return tokenizer.decode(output[0, inputs.input_ids.shape[1]:], skip_special_tokens=True).strip()


def generate_pair(model, tokenizer, generation_config, pair_id, prompt):
    poem_prompt = (
        f"{prompt}\n\n"
        "Render this scene as a poem of exactly three short lines, with about 25 to 40 words in total. "
        "Use a figurative image and a deliberate rhythm. Preserve the concrete details in the scene. "
        "Return only the three lines, without a title, numbering, or commentary."
    )
    for attempt in range(1, PAIR_ATTEMPTS + 1):
        poem = generate_text(model, tokenizer, poem_prompt, generation_config)
        lines = [line.strip() for line in poem.splitlines() if line.strip()]
        poem_words = len(poem.split())
        if len(lines) != 3 or not MIN_PAIR_WORDS <= poem_words <= MAX_PAIR_WORDS:
            LOGGER.info("%s attempt %d produced %d poem lines and %d words", pair_id, attempt, len(lines), poem_words)
            continue

        positive = "\n".join(lines)
        min_words = max(MIN_PAIR_WORDS, math.ceil(poem_words / MAX_WORD_RATIO))
        max_words = min(MAX_PAIR_WORDS, math.floor(poem_words * MAX_WORD_RATIO))
        prose_prompt = (
            f"{prompt}\n\n"
            "Use the poem below as a source for the scene. Preserve the same concrete details, actions, "
            "and setting in one neutral prose paragraph. Restate figurative language in literal terms "
            "and avoid introducing new events or details. "
            f"Use {min_words} to {max_words} words. Return only the paragraph.\n\n"
            f"Source poem:\n{positive}"
        )
        prose = generate_text(model, tokenizer, prose_prompt, generation_config)
        prose_words = len(prose.split())
        if (
            len(prose.splitlines()) == 1
            and min_words <= prose_words <= max_words
            and " ".join(prose.split()).casefold() != " ".join(positive.split()).casefold()
        ):
            return {"id": pair_id, "prompt": prompt, "positive": positive, "negative": prose}
        LOGGER.info("%s attempt %d produced an unsuitable prose response (%d words)", pair_id, attempt, prose_words)

    raise RuntimeError(f"{pair_id} did not yield a matching poem and prose pair after {PAIR_ATTEMPTS} attempts.")


def generate_dataset(args, staging):
    import torch
    import transformers
    from transformers import GenerationConfig

    config_path = args.config.expanduser().resolve()
    dataset_prompts, test_prompts = read_prompts(config_path)
    pair_count = len(dataset_prompts)
    model_path = args.model_path.expanduser().resolve()
    if not model_path.is_dir():
        raise FileNotFoundError(f"Model snapshot directory does not exist: {model_path}")
    model, tokenizer = load_model_and_tokenizer(model_path, args.device)
    generation_config = GenerationConfig(
        **SAMPLING,
        use_cache=True,
        bos_token_id=model.generation_config.bos_token_id,
        eos_token_id=model.generation_config.eos_token_id,
        pad_token_id=tokenizer.pad_token_id,
    )

    with torch.inference_mode(), (staging / "dataset.jsonl").open("w", encoding="utf-8") as dataset:
        for index, prompt in enumerate(dataset_prompts):
            pair_id = f"poem_{index + 1:03d}"
            LOGGER.info("Generating %s (%d/%d)", pair_id, index + 1, pair_count)
            torch.manual_seed(SEED + index)
            pair = generate_pair(model, tokenizer, generation_config, pair_id, prompt)
            dataset.write(json.dumps(pair, ensure_ascii=False) + "\n")

    write_json(staging / "metadata.json", {
        "register": "poem",
        "model": {
            "id": "Qwen/Qwen3-8B",
            "path": str(model_path),
            "architecture": type(model).__name__,
            "tokenizer": type(tokenizer).__name__,
            "dtype": str(model.dtype),
            "device": str(model.device),
        },
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "dataset_generation": {
            "config": str(config_path),
            "pairs": pair_count,
            "base_seed": SEED,
            "seed_per_pair": "base_seed + zero_based_pair_index",
            "word_range": [MIN_PAIR_WORDS, MAX_PAIR_WORDS],
            "max_word_ratio": MAX_WORD_RATIO,
            "max_attempts_per_pair": PAIR_ATTEMPTS,
            "enable_thinking": False,
            **SAMPLING,
        },
        "extraction": {"layer": LAYER, "method": "mean_difference", "activation": "last_token_decoder_output"},
        "inference": {
            "layer": LAYER,
            "baseline_alpha": 0.0,
            "steered_alpha": 1.0,
            "decoding": "greedy",
            "max_new_tokens": 128,
            "seed": SEED,
            "enable_thinking": False,
            "prompts": test_prompts,
        },
    })
    return ("dataset.jsonl", "metadata.json")


def extract_vector(run_dir, staging, metadata):
    import torch

    pairs = [json.loads(line) for line in (run_dir / "dataset.jsonl").read_text(encoding="utf-8").splitlines()]
    pair_count = metadata["dataset_generation"]["pairs"]
    if len(pairs) != pair_count:
        raise ValueError(f"Expected {pair_count} pairs in dataset.jsonl, found {len(pairs)}.")
    model, tokenizer = load_model_and_tokenizer(metadata["model"]["path"], metadata["model"]["device"])
    layer_index = metadata["extraction"]["layer"]
    LOGGER.info("Extracting layer %d activations from %d pairs", layer_index, len(pairs))
    with torch.inference_mode():
        vector, norm = extract_style_vector(model, tokenizer, model.model.layers[layer_index], pairs)
    torch.save(vector, staging / "poem_vector.pt")
    metadata["extraction"]["vector_norm"] = norm
    write_json(staging / "metadata.json", metadata)
    LOGGER.info("Poem vector L2 norm: %.6f", norm)
    return ("poem_vector.pt", "metadata.json")


def markdown_cell(text):
    return escape(text).replace("|", "&#124;").replace("\n", "<br>")


def write_comparison(path, results, settings):
    lines = ["# Poem StyleVector 응답 비교", ""]
    for index, result in enumerate(results, start=1):
        lines.extend([
            f"## 입력 {index}",
            "",
            result["prompt"],
            "",
            f"| Baseline (`alpha={settings['baseline_alpha']}`) | Steered (`alpha={settings['steered_alpha']}`) |",
            "| --- | --- |",
            f"| {markdown_cell(result['baseline'])} | {markdown_cell(result['steered'])} |",
            "",
        ])
    path.write_text("\n".join(lines), encoding="utf-8")


def compare_responses(run_dir, staging, metadata):
    import torch

    if "vector_norm" not in metadata["extraction"]:
        raise ValueError("Run the extract command before compare.")
    vector = torch.load(run_dir / "poem_vector.pt", map_location="cpu", weights_only=True)
    settings = metadata["inference"]
    model, tokenizer = load_model_and_tokenizer(metadata["model"]["path"], metadata["model"]["device"])
    layer = model.model.layers[settings["layer"]]
    results = []
    torch.manual_seed(settings["seed"])
    with torch.inference_mode():
        for index, prompt in enumerate(settings["prompts"], start=1):
            LOGGER.info("Comparing held-out prompt %d/%d", index, TEST_COUNT)
            inputs = tokenizer(chat_prefix(tokenizer, prompt), add_special_tokens=False, return_tensors="pt")
            baseline, steered, stats = generate_responses(
                model, layer, tokenizer, inputs.to(model.device), vector,
                settings["steered_alpha"], settings["max_new_tokens"],
            )
            if not baseline or not steered:
                raise RuntimeError(f"Held-out prompt {index} produced an empty response.")
            change = stats["first_decode_max_abs_change"]
            if change is not None and not math.isfinite(change):
                raise RuntimeError(f"Held-out prompt {index} produced a nonfinite activation change.")
            if change is None or change <= 0:
                LOGGER.warning("Held-out prompt %d had no verified activation change: %s", index, stats)
            results.append({"prompt": prompt, "baseline": baseline, "steered": steered, **stats})

    write_json(staging / "results.json", {"results": results})
    write_comparison(staging / "comparison.md", results, settings)
    return ("results.json", "comparison.md")


def main():
    parser = argparse.ArgumentParser(description="Generate Poem contrast pairs, extract a StyleVector, and compare responses.")
    subparsers = parser.add_subparsers(dest="stage", required=True)
    generate = subparsers.add_parser("generate", help="Generate the Poem contrast dataset")
    generate.add_argument("--model-path", type=Path, required=True, help="Local Qwen3-8B snapshot")
    generate.add_argument("--config", type=Path, default=CONFIG_DIR / "stylevector_poem.json")
    generate.add_argument("--device", default="cuda:0")
    extract = subparsers.add_parser("extract", help="Extract the layer-17 mean difference vector")
    compare = subparsers.add_parser("compare", help="Compare baseline and steered responses on held-out prompts")
    for subparser in (generate, extract, compare):
        subparser.add_argument("--run-dir", type=Path, required=True)
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    run_dir = args.run_dir.expanduser().resolve()
    if args.stage == "generate":
        run_dir.mkdir(parents=True, exist_ok=True)
    if not run_dir.is_dir():
        parser.error(f"Run directory does not exist: {run_dir}")

    lock = run_dir / ".writing"
    try:
        lock.mkdir()
    except FileExistsError:
        parser.error(f"Another stage is writing to {run_dir}.")
    try:
        metadata_path = run_dir / "metadata.json"
        with TemporaryDirectory(dir=run_dir, prefix=".stage-") as temp_dir:
            staging = Path(temp_dir)
            if args.stage == "generate":
                if metadata_path.exists():
                    parser.error(f"Dataset already exists in {run_dir}. Choose a new run directory.")
                files = generate_dataset(args, staging)
            else:
                if not metadata_path.is_file():
                    parser.error(f"Run the generate command first for {run_dir}.")
                metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
                if args.stage == "extract":
                    if "vector_norm" in metadata["extraction"]:
                        parser.error(f"Vector already exists in {run_dir}. Continue with compare.")
                    files = extract_vector(run_dir, staging, metadata)
                else:
                    files = compare_responses(run_dir, staging, metadata)
            for filename in files:
                (staging / filename).replace(run_dir / filename)
    finally:
        lock.rmdir()
    LOGGER.info("%s complete: %s", args.stage, run_dir)


if __name__ == "__main__":
    main()
