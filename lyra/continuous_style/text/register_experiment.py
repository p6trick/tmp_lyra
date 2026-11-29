import argparse
import fcntl
import json
import logging
import math
from contextlib import contextmanager
from functools import cache
from hashlib import sha256
from importlib.metadata import version
from pathlib import Path
from pickle import UnpicklingError
from tempfile import TemporaryDirectory

from ...experiment1.conditions import read_genres
from ..common import CONFIG_DIR, write_json
from .poem_experiment import SAMPLING, generate_text, markdown_cell, read_prompts
from .stylevector import (
    chat_prefix,
    extract_style_vector,
    generate_greedy,
    generate_steered,
    greedy_generation_config,
    load_model_and_tokenizer,
)


LOGGER = logging.getLogger(__name__)
EXPERIMENT = "all_registers_stylevector"
PAIR_COUNT = 50
LAYER = 17
SEED = 42
ALPHAS = (0.5, 1.0)
POSITIVE_ATTEMPTS = 4
DATA_GENERATION = {**SAMPLING, "max_new_tokens": 256}
EXTRACTION = {"layer": LAYER, "method": "mean_difference", "activation": "last_token_decoder_output"}


@contextmanager
def staged_file(destination):
    with TemporaryDirectory(dir=destination.parent, prefix=".stage-") as temp_dir:
        path = Path(temp_dir) / destination.name
        yield path
        path.replace(destination)


def save_json(destination, data):
    with staged_file(destination) as path:
        write_json(path, data)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def digest_file(path):
    return sha256(path.read_bytes()).hexdigest()


def normalize(text):
    return " ".join(text.split()).casefold()


def read_seed_pairs(path, held_out):
    pairs = read_jsonl(path)
    if len(pairs) != PAIR_COUNT:
        raise ValueError(f"Expected {PAIR_COUNT} Poem pairs in {path}, found {len(pairs)}.")
    for index, pair in enumerate(pairs, start=1):
        if not isinstance(pair, dict) or any(
            not isinstance(pair.get(key), str) or not pair[key].strip()
            for key in ("prompt", "positive", "negative")
        ):
            raise ValueError(f"Invalid Poem pair in {path} at row {index}.")
    prompts = {normalize(pair["prompt"]) for pair in pairs}
    if len(prompts) != PAIR_COUNT or prompts.intersection(map(normalize, held_out)):
        raise ValueError(f"Expected distinct extraction prompts with no held-out matches in {path}.")
    return pairs


def read_run_metadata(run_dir):
    path = run_dir / "metadata.json"
    if not path.is_file():
        raise ValueError(f"Run the generate command first for {run_dir}.")
    metadata = read_json(path)
    if metadata.get("experiment") != EXPERIMENT:
        raise ValueError(f"{run_dir} belongs to a different experiment.")
    return metadata


def prepare_run(args, run_dir):
    source = args.poem_run.expanduser().resolve()
    source_dataset = source / "dataset.jsonl"
    _, held_out = read_prompts(CONFIG_DIR / "stylevector_poem.json")
    register_instructions = read_genres()
    if len(register_instructions) != 13 or "poem" not in register_instructions:
        raise ValueError("Expected the 13 Artistic Registers from Experiment 1.")
    seeds = read_seed_pairs(source_dataset, held_out)
    model_path = args.model_path.expanduser().resolve()
    if not model_path.is_dir():
        raise FileNotFoundError(f"Model snapshot directory does not exist: {model_path}")

    settings = {
        "model": {"id": "Qwen/Qwen3-8B", "path": str(model_path), "device": args.device, "dtype": "torch.bfloat16"},
        "source_poem": {
            "run_dir": str(source),
            "dataset_sha256": digest_file(source_dataset),
            "poem_positive_format": "existing three-line poems preserved verbatim",
            "shared_negative": True,
        },
        "register_instructions": register_instructions,
        "dataset_generation": {
            "pairs_per_register": PAIR_COUNT,
            "base_seed": SEED,
            "seed_per_sample": "base_seed + zero_based_register_index * pairs_per_register + zero_based_seed_index",
            "max_attempts_per_positive": POSITIVE_ATTEMPTS,
            "enable_thinking": False,
            "use_model_defaults": False,
            **DATA_GENERATION,
        },
        "extraction": EXTRACTION,
        "inference": {
            "layer": LAYER,
            "alphas": [0.0, *ALPHAS],
            "decoding": "greedy",
            "do_sample": False,
            "enable_thinking": False,
            "use_model_defaults": False,
            "seed": SEED,
            "max_new_tokens": 256,
            "prompts": [{"id": f"test_{i:03d}", "prompt": prompt} for i, prompt in enumerate(held_out, start=1)],
        },
        "software": {"torch": version("torch"), "transformers": version("transformers")},
    }
    path = run_dir / "metadata.json"
    if path.is_file():
        metadata = read_run_metadata(run_dir)
        if metadata["settings"] != settings:
            raise ValueError(f"Run settings differ from the settings recorded in {path}.")
    else:
        metadata = {"experiment": EXPERIMENT, "settings": settings, "vectors": {}}
        save_json(path, metadata)
    return metadata, seeds


@cache
def open_model(path, device):
    return load_model_and_tokenizer(path, device)


def pair_fields(register, index, seed):
    return {
        "id": f"{register}_{index:03d}",
        "seed_id": f"seed_{index:03d}",
        "register": register,
        "prompt": seed["prompt"],
        "negative": seed["negative"],
    }


def read_register_dataset(path, register, seeds):
    records = read_jsonl(path) if path.is_file() else []
    if len(records) > len(seeds):
        raise ValueError(f"Too many pairs in {path}.")
    for index, (record, seed) in enumerate(zip(records, seeds), start=1):
        expected = pair_fields(register, index, seed)
        if (
            not isinstance(record, dict)
            or any(record.get(key) != value for key, value in expected.items())
            or not isinstance(record.get("positive"), str)
            or not record["positive"].strip()
            or (register == "poem" and record["positive"] != seed["positive"])
        ):
            raise ValueError(f"Pair at row {index} in {path} does not match the common seed data.")
    return records


def save_dataset(path, records):
    with staged_file(path) as staging:
        with staging.open("w", encoding="utf-8") as output:
            for record in records:
                output.write(json.dumps(record, ensure_ascii=False) + "\n")


def positive_prompt(register, instruction, seed):
    genre = register.replace("_", " ").title()
    return (
        f"Rewrite the source description below as a short {genre} response to the original request. "
        f"{instruction}\n"
        "Preserve the scene's core setting, actions, relationships, and concrete details. "
        "Keep new details to the minimum needed to express the register. "
        "Keep the piece concise and self-contained. Return only the finished response.\n\n"
        f"Original request:\n{seed['prompt']}\n\n"
        f"Source description:\n{seed['negative']}"
    )


def generate_datasets(run_dir, settings, seeds):
    import torch
    from transformers import GenerationConfig

    directory = run_dir / "datasets"
    directory.mkdir(exist_ok=True)
    registers = settings["register_instructions"]
    datasets = {name: read_register_dataset(directory / f"{name}.jsonl", name, seeds) for name in registers}
    if len(datasets["poem"]) != PAIR_COUNT:
        poem = [{**pair_fields("poem", i, seed), "positive": seed["positive"]} for i, seed in enumerate(seeds, start=1)]
        save_dataset(directory / "poem.jsonl", poem)
        datasets["poem"] = poem
    if all(len(dataset) == PAIR_COUNT for dataset in datasets.values()):
        return

    model, tokenizer = open_model(settings["model"]["path"], settings["model"]["device"])
    sampling = GenerationConfig(
        **DATA_GENERATION,
        use_cache=True,
        bos_token_id=model.generation_config.bos_token_id,
        eos_token_id=model.generation_config.eos_token_id,
        pad_token_id=tokenizer.pad_token_id,
    )
    with torch.inference_mode():
        for register_index, (register, instruction) in enumerate(registers.items()):
            records = datasets[register]
            if len(records) == PAIR_COUNT:
                continue
            path = directory / f"{register}.jsonl"
            for seed_index in range(len(records), PAIR_COUNT):
                seed = seeds[seed_index]
                row = pair_fields(register, seed_index + 1, seed)
                LOGGER.info("Generating %s (%d/%d)", row["id"], seed_index + 1, PAIR_COUNT)
                torch.manual_seed(SEED + register_index * PAIR_COUNT + seed_index)
                prompt = positive_prompt(register, instruction, seed)
                for _ in range(POSITIVE_ATTEMPTS):
                    positive = generate_text(model, tokenizer, prompt, sampling, use_model_defaults=False)
                    if positive and normalize(positive) != normalize(seed["negative"]):
                        records.append({**row, "positive": positive})
                        save_dataset(path, records)
                        break
                else:
                    raise RuntimeError(f"No usable positive response generated for {row['id']}.")


def checked_vector_norm(vector, model):
    import torch

    if not isinstance(vector, torch.Tensor) or vector.dtype != torch.float32:
        raise ValueError("Expected a float32 style vector tensor.")
    if vector.shape != (model.config.hidden_size,):
        raise ValueError(f"Style vector has shape {tuple(vector.shape)}, expected ({model.config.hidden_size},).")
    norm = vector.norm().item()
    if not math.isfinite(norm) or norm <= 0:
        raise ValueError(f"Style vector has invalid L2 norm {norm}.")
    return norm


def load_source_poem_vector(settings, model, pairs):
    import torch

    source = Path(settings["source_poem"]["run_dir"])
    source_vector = source / "poem_vector.pt"
    try:
        if not source_vector.is_file():
            return None, "Source poem_vector.pt is absent."
        metadata = read_json(source / "metadata.json")
        source_model = metadata["model"]
        extraction = metadata["extraction"]
        if (
            metadata["register"] != "poem"
            or any(source_model.get(key) != settings["model"][key] for key in ("id", "path", "dtype"))
            or any(extraction.get(key) != value for key, value in EXTRACTION.items())
            or metadata["dataset_generation"]["pairs"] != PAIR_COUNT
        ):
            return None, "Source Poem model or extraction settings differ."
        source_dataset = source / "dataset.jsonl"
        if digest_file(source_dataset) != settings["source_poem"]["dataset_sha256"]:
            return None, "Source Poem dataset changed after this run was initialized."
        original_pairs = read_jsonl(source_dataset)
        if any(
            pair[key] != original[key]
            for pair, original in zip(pairs, original_pairs, strict=True)
            for key in ("prompt", "positive", "negative")
        ):
            return None, "Saved Poem pairs differ from the source Poem dataset."
        vector = torch.load(source_vector, map_location="cpu", weights_only=True)
        norm = checked_vector_norm(vector, model)
        if not math.isclose(norm, extraction["vector_norm"], rel_tol=1e-5):
            return None, "Source Poem vector norm differs from its recorded norm."
    except (OSError, EOFError, KeyError, TypeError, ValueError, RuntimeError, UnpicklingError) as exc:
        return None, f"Could not validate the source Poem vector: {exc}"
    return vector, None


def saved_vector_path(run_dir, register, info):
    dataset_path = run_dir / "datasets" / f"{register}.jsonl"
    vector_path = run_dir / "vectors" / f"{register}.pt"
    if digest_file(dataset_path) != info["dataset_sha256"] or digest_file(vector_path) != info["sha256"]:
        raise ValueError(f"The saved dataset or vector for {register} differs from the recorded artifact.")
    return vector_path


def extract_vectors(run_dir, metadata):
    import torch

    settings = metadata["settings"]
    held_out = [item["prompt"] for item in settings["inference"]["prompts"]]
    seeds = read_seed_pairs(run_dir / "datasets" / "poem.jsonl", held_out)
    artifacts = metadata["vectors"]
    pending = {}
    for register in settings["register_instructions"]:
        path = run_dir / "datasets" / f"{register}.jsonl"
        pairs = read_register_dataset(path, register, seeds)
        if len(pairs) != PAIR_COUNT:
            raise ValueError(f"Run generate first to complete {path} ({len(pairs)}/{PAIR_COUNT}).")
        if register in artifacts:
            saved_vector_path(run_dir, register, artifacts[register])
        else:
            pending[register] = pairs
    if not pending:
        return

    directory = run_dir / "vectors"
    directory.mkdir(exist_ok=True)
    model, tokenizer = open_model(settings["model"]["path"], settings["model"]["device"])
    layer = model.model.layers[settings["extraction"]["layer"]]
    negative_cache = {}
    with torch.inference_mode():
        for register, pairs in pending.items():
            vector = reason = None
            if register == "poem":
                vector, reason = load_source_poem_vector(settings, model, pairs)
            if vector is None:
                LOGGER.info("Extracting %s vector from %d pairs", register, len(pairs))
                vector, norm = extract_style_vector(model, tokenizer, layer, pairs, negative_cache=negative_cache)
                origin = "extracted"
            else:
                LOGGER.info("Reusing source Poem vector")
                norm = checked_vector_norm(vector, model)
                origin = "reused_poem"

            vector_path = directory / f"{register}.pt"
            with staged_file(vector_path) as staging:
                torch.save(vector, staging)
            artifacts[register] = {
                "path": str(vector_path.relative_to(run_dir)),
                "l2_norm": norm,
                "pairs": len(pairs),
                "origin": origin,
                "sha256": digest_file(vector_path),
                "dataset_sha256": digest_file(run_dir / "datasets" / f"{register}.jsonl"),
            }
            if register == "poem":
                if reason is None:
                    artifacts[register]["source_path"] = str(Path(settings["source_poem"]["run_dir"]) / "poem_vector.pt")
                else:
                    LOGGER.info("Poem vector re-extraction reason: %s", reason)
                    artifacts[register]["re_extraction_reason"] = reason
            save_json(run_dir / "metadata.json", metadata)


def decode_response(tokenizer, output, prompt_length, generation_config):
    tokens = output[0, prompt_length:]
    count = tokens.shape[0]
    eos_ids = generation_config.eos_token_id
    if isinstance(eos_ids, int):
        eos_ids = [eos_ids]
    ended_with_eos = count > 0 and tokens[-1].item() in (eos_ids or [])
    truncated = count >= generation_config.max_new_tokens and not ended_with_eos
    return {
        "response": tokenizer.decode(tokens, skip_special_tokens=True).strip(),
        "new_tokens": count,
        "truncated": truncated,
    }


def write_comparison(path, results, settings):
    def response_cell(entry):
        if entry is None:
            return "*(생성 전)*"
        cell = markdown_cell(entry["response"]) or "*(빈 응답)*"
        if entry["truncated"]:
            cell += f"<br><br>**{entry['new_tokens']}토큰 한도 도달**"
        return cell

    lines = ["# Artistic Register StyleVector 비교", ""]
    for register in settings["register_instructions"]:
        lines.extend([f"## Register · {register.replace('_', ' ').title()}", ""])
        register_results = results["steered"].get(register, {})
        for item in results["prompts"]:
            prompt_id = item["id"]
            lines.extend([f"**입력** · {item['prompt']}", "", "| Alpha | Generated Response |", "| --- | --- |"])
            lines.append(f"| 0.0 | {response_cell(results['baseline'].get(prompt_id))} |")
            responses = register_results.get(prompt_id, {})
            for alpha in ALPHAS:
                lines.append(f"| {alpha} | {response_cell(responses.get(str(alpha)))} |")
            lines.append("")
    with staged_file(path) as staging:
        staging.write_text("\n".join(lines), encoding="utf-8")


def compare_registers(run_dir, metadata):
    import torch

    settings = metadata["settings"]
    inference = settings["inference"]
    prompts = inference["prompts"]
    registers = settings["register_instructions"]
    vectors = metadata["vectors"]
    if any(register not in vectors for register in registers):
        raise ValueError("Run extract first to write all 13 vectors.")
    vector_paths = {name: saved_vector_path(run_dir, name, vectors[name]) for name in registers}
    results_path = run_dir / "results.json"
    comparison_path = run_dir / "comparison.md"
    results = (
        read_json(results_path) if results_path.is_file() else {"prompts": prompts, "baseline": {}, "steered": {}}
    )
    if results["prompts"] != prompts:
        raise ValueError(f"Held-out prompts differ from the saved results in {results_path}.")

    baseline = results["baseline"]
    pending_baseline = [item for item in prompts if item["id"] not in baseline]
    pending_registers = {}
    for register in registers:
        by_prompt = results["steered"].get(register, {})
        missing = [
            (item, alpha)
            for item in prompts
            for alpha in ALPHAS
            if str(alpha) not in by_prompt.get(item["id"], {})
        ]
        if missing:
            pending_registers[register] = missing
    if not pending_baseline and not pending_registers:
        write_comparison(comparison_path, results, settings)
        return

    model, tokenizer = open_model(settings["model"]["path"], settings["model"]["device"])
    layer = model.model.layers[inference["layer"]]
    generation = greedy_generation_config(model, tokenizer, inference["max_new_tokens"])
    inputs = {
        item["id"]: tokenizer(
            chat_prefix(tokenizer, item["prompt"]), add_special_tokens=False, return_tensors="pt"
        ).to(model.device)
        for item in prompts
    }
    torch.manual_seed(inference["seed"])
    with torch.inference_mode():
        for item in pending_baseline:
            prompt_id = item["id"]
            encoded = inputs[prompt_id]
            LOGGER.info("Generating shared baseline for %s", prompt_id)
            output = generate_greedy(model, encoded, generation)
            baseline[prompt_id] = decode_response(tokenizer, output, encoded.input_ids.shape[1], generation)
            save_json(results_path, results)

        for register, missing in pending_registers.items():
            vector = torch.load(vector_paths[register], map_location="cpu", weights_only=True)
            checked_vector_norm(vector, model)
            by_prompt = results["steered"].setdefault(register, {})
            for item, alpha in missing:
                prompt_id = item["id"]
                encoded = inputs[prompt_id]
                LOGGER.info("Generating %s for %s with alpha=%s", register, prompt_id, alpha)
                output, stats = generate_steered(model, layer, encoded, vector, alpha, generation)
                change = stats["first_decode_max_abs_change"]
                if change is not None and not math.isfinite(change):
                    raise RuntimeError(f"Nonfinite activation change for {register} {prompt_id}, alpha={alpha}.")
                response = decode_response(tokenizer, output, encoded.input_ids.shape[1], generation)
                by_prompt.setdefault(prompt_id, {})[str(alpha)] = {**response, **stats}
                save_json(results_path, results)
            write_comparison(comparison_path, results, settings)
    if not pending_registers:
        write_comparison(comparison_path, results, settings)


def main():
    parser = argparse.ArgumentParser(description="Run the 13 Artistic Registers StyleVector experiment.")
    stages = parser.add_subparsers(dest="stage", required=True)
    for name, help_text in (
        ("run", "Generate, extract, and compare with one model load"),
        ("generate", "Generate or resume the 13 register datasets"),
        ("extract", "Extract or reuse the 13 style vectors"),
        ("compare", "Generate or resume the steering comparisons"),
    ):
        stage = stages.add_parser(name, help=help_text)
        stage.add_argument("--run-dir", type=Path, required=True)
        if name in {"run", "generate"}:
            stage.add_argument("--poem-run", type=Path, required=True, help="Source Poem run with 50 pairs")
            stage.add_argument("--model-path", type=Path, required=True, help="Local Qwen3-8B snapshot")
            stage.add_argument("--device", default="cuda:0")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    run_dir = args.run_dir.expanduser().resolve()
    if args.stage in {"run", "generate"}:
        if run_dir == args.poem_run.expanduser().resolve():
            parser.error("Choose a run directory distinct from the source Poem run.")
        run_dir.mkdir(parents=True, exist_ok=True)
    if not run_dir.is_dir():
        parser.error(f"Run directory does not exist: {run_dir}")

    with (run_dir / ".lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.error(f"Another process is writing to {run_dir}.")
        if args.stage in {"run", "generate"}:
            metadata, seeds = prepare_run(args, run_dir)
            generate_datasets(run_dir, metadata["settings"], seeds)
        else:
            metadata = read_run_metadata(run_dir)
        if args.stage in {"run", "extract"}:
            extract_vectors(run_dir, metadata)
        if args.stage in {"run", "compare"}:
            compare_registers(run_dir, metadata)
    LOGGER.info("%s complete: %s", args.stage, run_dir)


if __name__ == "__main__":
    main()
