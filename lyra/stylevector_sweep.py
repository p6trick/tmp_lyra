"""Layer–Alpha sweep stages exposed through the existing StyleVector CLI."""

import re
from datetime import datetime, timezone
from pathlib import Path
from shutil import copyfile

from lyra.stylevector_io import Responses, atomic_path, canonical, digest, read_json, run_lock
from lyra.stylevector_sweep_eval import evaluate_split, frozen_selection, select
from lyra.stylevector_sweep_gpu import construct_vectors, extract_activations, generate_split, verify_vectors
from lyra.stylevector_pilot import pilot_report, prepare_pilot, reuse_generated_outputs
from lyra.stylevector_sweep_plan import (
    DATASET, RUN_ROOT, SPLITS, freeze, load_prompts, make_jobs, make_prompts, setup, sha256_file,
)
from lyra.stylevector_sweep_report import generate_report


def add_parser(stages):
    sweep = stages.add_parser("sweep", help="Extract multi-layer vectors and evaluate a Layer–Alpha sweep")
    sweep.add_argument("--dataset", type=Path, default=DATASET, help="The read-only, completed 1,300-pair all.jsonl")
    sweep.add_argument("--model", default="Qwen/Qwen3-8B", help="Cached model ID or local model directory")
    sweep.add_argument("--revision", default="main", help="Cached Hugging Face model revision")
    sweep.add_argument("--pilot-from", metavar="RUN_ID", help="Run the four-register pilot with this run's Validation prompt")
    substages = sweep.add_subparsers(dest="sweep_stage", required=True)
    substages.add_parser("prompts", help="Generate and freeze distinct Validation and Test prompts with Luna")
    reuse = substages.add_parser("reuse", help="Copy frozen prompts and vectors into a new generation-only run")
    reuse.add_argument("--from-run", required=True, help="Source sweep run ID")
    reuse.add_argument("--max-new-tokens", type=int, default=1024, help="Generation cap for the new run (default: 1024)")
    activation = substages.add_parser("activations", help="Capture five block differences in each pair's two forwards")
    substages.add_parser("vectors", help="Construct unnormalized mean vectors from the activation cache")
    validation = substages.add_parser("validate-generate", help="Generate the Validation sweep with shared baselines")
    substages.add_parser("validate-evaluate", help="Rate Validation outputs without showing Layer or Alpha")
    substages.add_parser("select", help="Freeze optimal settings using Validation scores only")
    test = substages.add_parser("test-generate", help="Generate only the two frozen steering settings and baseline")
    substages.add_parser("test-evaluate", help="Rate the final Test outputs with Luna")
    substages.add_parser("report", help="Render static plots, score tables, and complete qualitative outputs")
    for stage in (activation, validation, test):
        placement = stage.add_mutually_exclusive_group()
        placement.add_argument("--gpu", type=int, default=0, help="Use one visible CUDA device (default: 0)")
        placement.add_argument("--shard", action="store_true", help="Spread a single replica over two visible GPUs")
        if stage in (validation, test):
            placement.add_argument("--replica-gpus", type=int, nargs=2, metavar=("GPU0", "GPU1"),
                                   help="Run two independent replicas with disjoint generation jobs")


def log_stage(run, args, status, **details):
    directory = run / "logs"
    directory.mkdir(exist_ok=True)
    with (directory / "stages.jsonl").open("a", encoding="utf-8") as handle:
        handle.write(canonical({"at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                                "stage": args.sweep_stage, "status": status, **details}) + "\n")


def with_api(run, args, operation):
    api = Responses(run, args.api_model)
    try:
        operation(api)
    finally:
        api.close()


def reuse_generation_inputs(run, source, config):
    if run.resolve() == source.resolve():
        raise ValueError("Reuse requires a different run ID.")
    if not (source / "config.json").is_file():
        raise ValueError(f"Source sweep run not found: {source}")
    with run_lock(source):
        prior = read_json(source / "config.json")
        same_inputs = {**prior, "generation": {**prior["generation"],
                                               "max_new_tokens": config["generation"]["max_new_tokens"]}}
        if same_inputs != config:
            raise ValueError("Reuse requires the same sweep inputs and settings except for max_new_tokens.")
        vectors, backend = verify_vectors(source, prior)
        prompts = {split: load_prompts(source, prior, split) for split in SPLITS}
        provenance = {"source_run": source.name, "source_config_sha256": digest(prior),
                      "source_vectors_sha256": digest(vectors),
                      "source_prompt_manifest_sha256": digest(read_json(source / "prompt_manifest.json")),
                      "source_max_new_tokens": prior["generation"]["max_new_tokens"],
                      "max_new_tokens": config["generation"]["max_new_tokens"]}
        freeze(run / "reused_generation_inputs.json", provenance)
        for split, rows in prompts.items():
            freeze(run / f"{split}_prompts.json", rows)
        freeze(run / "prompt_manifest.json", {split: digest(rows) for split, rows in prompts.items()})
        freeze(run / "model_backend.json", backend)
        for name, checksum in vectors["sha256"].items():
            path = run / "vectors" / name
            if not path.exists():
                with atomic_path(path) as temp:
                    copyfile(source / "vectors" / name, temp)
                    if sha256_file(temp) != checksum:
                        raise ValueError(f"Source vector changed while copying: {name}")
            elif sha256_file(path) != checksum:
                raise ValueError(f"Destination vector differs from source: {name}")
        freeze(run / "vectors" / "manifest.json", {**vectors, "config_sha256": digest(config)})
        print(f"Reused {len(vectors['sha256'])} vectors and {sum(map(len, prompts.values()))} prompts "
              f"from {source.name}; max_new_tokens={config['generation']['max_new_tokens']}", flush=True)


def dispatch(run, args, config, rows, subset, attrs):
    stage = args.sweep_stage
    pilot_source = RUN_ROOT / config["pilot_source"] if config["mode"] == "pilot" else None
    if stage == "prompts":
        if pilot_source is not None:
            prepare_pilot(run, pilot_source, config)
        else:
            with_api(run, args, lambda api: make_prompts(run, api, config, rows))
    elif stage == "reuse":
        reuse_generation_inputs(run, RUN_ROOT / args.from_run, config)
    elif stage == "activations":
        extract_activations(run, config, subset, args)
    elif stage == "vectors":
        construct_vectors(run, config, subset)
    elif stage == "select":
        select(run, config)
    elif stage == "report":
        if pilot_source is not None:
            pilot_report(run, config)
        else:
            generate_report(run, config)
    else:
        split = "test" if stage.startswith("test-") else "validation"
        selected = frozen_selection(run, config) if split == "test" else None
        prompts = load_prompts(run, config, split)
        jobs = make_jobs(config, prompts, selected)
        selection_hash = digest(selected) if selected is not None else None
        if stage.endswith("-generate"):
            print(f"{split}: {len(jobs)} unique output jobs (including {len(prompts)} shared baselines)", flush=True)
            if pilot_source is not None:
                reuse_generated_outputs(run, pilot_source, config, jobs)
            generate_split(run, split, config, jobs, args, selection_hash)
        else:
            def evaluate(api):
                if pilot_source is not None:
                    api.import_cache(pilot_source)
                evaluate_split(run, split, config, attrs, jobs, api, selection_hash)

            with_api(run, args, evaluate)


def run_stage(args):
    if args.pilot_from:
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,79}", args.pilot_from) or args.pilot_from == args.run_id:
            raise ValueError("--pilot-from must name a different sweep run using a simple run ID.")
        if args.smoke or args.sweep_stage in {"reuse", "select", "test-generate", "test-evaluate"}:
            raise ValueError("Pilot mode uses its fixed four-register Validation grid only.")
    if args.sweep_stage == "reuse":
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,79}", args.from_run) or args.from_run == args.run_id:
            raise ValueError("--from-run must name a different run using a simple run ID.")
        if not 1 <= args.max_new_tokens <= 1024:
            raise ValueError("--max-new-tokens must be between 1 and 1024.")
    run = RUN_ROOT / args.run_id
    with run_lock(run):
        log_stage(run, args, "started", gpu=getattr(args, "gpu", None), shard=getattr(args, "shard", False),
                  replica_gpus=getattr(args, "replica_gpus", None))
        try:
            config, rows, subset, attrs = setup(run, args)
            dispatch(run, args, config, rows, subset, attrs)
        except (Exception, KeyboardInterrupt) as error:
            log_stage(run, args, "interrupted" if isinstance(error, KeyboardInterrupt) else "failed",
                      error_type=type(error).__name__)
            raise
        log_stage(run, args, "complete")
    print(f"sweep {args.sweep_stage} complete: {run}")
