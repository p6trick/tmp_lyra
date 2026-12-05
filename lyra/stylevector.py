"""CLI for the attribute-guided creative-writing experiment."""

import argparse
import re
from pathlib import Path
from shutil import copyfile

from lyra import stylevector_data as data
from lyra import stylevector_progress as progress
from lyra import stylevector_qwen as qwen
from lyra import stylevector_quality as quality
from lyra import stylevector_sweep as sweep
from lyra.stylevector_io import Responses, atomic_path, digest, read_json, run_lock, write_json


RUN_ROOT = Path("runs/continuous_style/stylevector/attribute_guided")
RUN_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,79}")


def positive_int(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("must be positive")
    return number


def parser():
    root = argparse.ArgumentParser(description=__doc__)
    root.add_argument("--run-id", required=True, help="Name under runs/continuous_style/stylevector/attribute_guided")
    root.add_argument("--smoke", action="store_true", help="Use a reduced dataset-build or Layer–Alpha smoke configuration")
    root.add_argument("--seed", type=int, default=719)
    root.add_argument("--api-model", default="gpt-6-luna")
    stages = root.add_subparsers(dest="stage", required=True)
    collect = stages.add_parser("collect", help="Sample the original WritingPrompts pairs from the public Parquet mirror")
    stages.add_parser("filter", help="Apply safety and irrelevant-content filtering")
    stages.add_parser("prompts", help="Build three creative prompts from held-out seeds")
    generate = stages.add_parser("generate", help="Synthesize genre queries and Positive Responses")
    generate.add_argument("--candidates", type=positive_int, help="Minimum Positive candidates per register")
    generate.add_argument("--register", action="append", choices=list(data.REGISTER_NAMES), help="Limit a top-up to specific registers")
    stages.add_parser("quality", help="Score saved Positives, apply the cutoff, then generate and validate Negatives")
    build = stages.add_parser("build", help="Build the dataset, adding candidates for registers below target")
    build.add_argument("--reuse-run", help="Import seed and candidate artifacts plus the API cache from this run ID")
    build.add_argument("--batch-chunk", type=positive_int, default=5, help="New batches per top-up round (default: 5)")
    monitor = stages.add_parser("progress", help="Report selected pairs and remaining work without modifying a run")
    monitor.add_argument("--watch", action="store_true", help="Monitor until the target is reached or Ctrl+C is pressed")
    monitor.add_argument("--interval", type=positive_int, default=5, help="Polling interval in seconds (default: 5)")
    for stage in (build, collect):
        stage.add_argument("--source-revision", default=data.SOURCE_REVISION, help="Hugging Face dataset revision")
        stage.add_argument("--seed-limit", type=positive_int, help="Unique training seeds, plus 12 held-out seeds")
    for stage in (build, generate):
        stage.add_argument("--max-batches", type=positive_int,
                           help="Cumulative batch limit per register (default: 80 full, 10 smoke)")
    for name, help_text in (("extract", "Save 13 mean activation differences"), ("steer", "Compare no-steering and register-steered text")):
        stage = stages.add_parser(name, help=help_text)
        stage.add_argument("--reference-backend", action="store_true", required=True,
                           help="Use the new Qwen reference implementation, whose historical parity is unverified")
        stage.add_argument("--token-position", required=True, choices=qwen.TOKEN_POSITIONS)
        stage.add_argument("--model", default="Qwen/Qwen3-8B", help="Local model directory or cached Hugging Face ID")
        stage.add_argument("--revision", default="main", help="Cached Hugging Face model revision")
        placement = stage.add_mutually_exclusive_group()
        placement.add_argument("--gpu", type=int, default=0, help="Visible CUDA ordinal for one-GPU loading")
        placement.add_argument("--shard", action="store_true", help="Balance over exactly two visible GPUs")
        if name == "steer":
            stage.add_argument("--existing-prompts", type=Path, required=True, help="JSON of the three original prompts")
    sweep.add_parser(stages)
    return root


def initialize(run, args):
    attrs = read_json(data.ATTRIBUTE_FILE)
    if set(attrs["registers"]) != set(data.REGISTER_NAMES):
        raise ValueError("The Appendix C.3 configuration must cover exactly the 13 Lyra registers.")
    config = {
        "run_id": args.run_id, "mode": "smoke" if args.smoke else "full", "pairs_per_register": args.target,
        "sampling_seed": args.seed, "api_model": args.api_model, "openai_api": "responses",
        "genre_attributes_sha256": digest(attrs), "seed_source": data.SOURCE,
        "registers": data.REGISTER_NAMES, "quality_gate": list(data.QUALITY_FLAGS),
        "judge_limitation": "The same model generates and judges the pairs, which can introduce self-preference bias.",
        "stylevector_source": "https://aclanthology.org/2025.acl-long.353/",
        "historical_backend_parity": "unverified; reference backend is opt-in",
        "planned_steering": {"backbone": "Qwen/Qwen3-8B", "precision": "bfloat16", "layer_zero_based": qwen.LAYER,
                             "max_new_tokens": qwen.MAX_NEW_TOKENS, "alphas": list(qwen.ALPHAS),
                             "greedy": True, "enable_thinking": False, "use_model_defaults": False},
    }
    metadata = run / "metadata.json"
    if metadata.exists():
        info = read_json(metadata)
        if info["config"] != config:
            raise ValueError("Run configuration changed. Use a new ID or restore the original CLI settings.")
    else:
        info = {"config": config, "completed_stages": []}
        write_json(metadata, info)
    write_json(run / "genre_attributes.json", attrs)
    return attrs, info


def reuse_run(run, api, source, config):
    marker = run / "reused_inputs.json"
    imported = read_json(marker) if marker.exists() else None
    if imported and imported["source_run"] != source.name:
        raise ValueError("This run was initialized from another source run.")
    if imported and imported["complete"]:
        return
    if not (source / "metadata.json").is_file():
        raise ValueError(f"Source run not found: {source}")
    with run_lock(source):
        prior = read_json(source / "metadata.json")["config"]
        for key in ("sampling_seed", "api_model", "genre_attributes_sha256", "seed_source", "registers"):
            if prior[key] != config[key]:
                raise ValueError(f"Source run differs on {key}. Reuse requires identical generation inputs.")
        required = [Path(name) for name in ("seed_source.json", "seeds.jsonl", "filtered_seeds.jsonl", "heldout_prompts.json")]
        missing = [str(path) for path in required if not (source / path).is_file()]
        if missing:
            raise ValueError(f"Source run is missing prerequisite artifacts: {', '.join(missing)}")
        optional = [Path("source_split_counts.json"), Path("seed_filter_results.jsonl")]
        optional.extend(path.relative_to(source) for register in data.REGISTER_NAMES
                        for path in data.candidate_paths(source, register))
        artifacts = required + [path for path in optional if (source / path).is_file()]
        for path in artifacts:
            if (run / path).exists() and (run / path).read_bytes() != (source / path).read_bytes():
                raise ValueError(f"Cannot import {path}: the destination already contains different inputs.")
        write_json(marker, {"source_run": source.name, "complete": False})
        for path in artifacts:
            if (run / path).exists():
                continue
            with atomic_path(run / path) as temp:
                copyfile(source / path, temp)
        api.import_cache(source)
        write_json(marker, {"source_run": source.name, "complete": True})


def build_dataset(run, api, attrs, args, config, display=None):
    marker = run / "reused_inputs.json"
    reuse = args.reuse_run or (read_json(marker)["source_run"] if marker.exists() else None)
    if reuse:
        reuse_run(run, api, RUN_ROOT / reuse, config)
    if not (run / "seeds.jsonl").exists():
        data.collect(run, args)
    if not (run / "filtered_seeds.jsonl").exists():
        data.filter_seeds(run, api)
    if not (run / "heldout_prompts.json").exists():
        data.test_prompts(run, api)
    quality.construct(run, api, attrs, args, top_up=True, display=display)


def main(argv=None):
    cli = parser()
    args = cli.parse_args(argv)
    if not RUN_ID.fullmatch(args.run_id):
        cli.error("--run-id must be a simple run name (1–80 letters, digits, ., _, or -)")
    if args.stage == "sweep":
        try:
            sweep.run_stage(args)
        except (ValueError, OSError, ImportError, RuntimeError) as error:
            cli.exit(1, f"sweep {args.sweep_stage}: {error}\n")
        return
    run = RUN_ROOT / args.run_id
    if args.stage == "progress":
        try:
            progress.report(run, watch=args.watch, interval=args.interval)
        except (OSError, ValueError) as error:
            cli.exit(1, f"progress: {error}\n")
        return
    args.target = 2 if args.smoke else 100
    if args.stage in {"collect", "build"}:
        args.seed_limit = args.seed_limit or (20 if args.smoke else 128)
        if args.seed_limit < 5:
            cli.error("--seed-limit must be at least 5")
    if args.stage == "build" and args.reuse_run:
        if not RUN_ID.fullmatch(args.reuse_run) or args.reuse_run == args.run_id:
            cli.error("--reuse-run must name a different run using a simple run ID")
    if args.stage in {"generate", "build"}:
        args.max_batches = args.max_batches or (10 if args.smoke else 80)
    if args.stage == "generate":
        args.candidates = args.candidates or (4 if args.smoke else 125)
        if args.candidates < args.target:
            cli.error(f"--candidates must be at least {args.target}")
    try:
        with run_lock(run):
            attrs, info = initialize(run, args)
            if args.stage == "collect":
                data.collect(run, args)
            elif args.stage in {"extract", "steer"}:
                getattr(qwen, args.stage)(run, args)
            else:
                api = Responses(run, args.api_model)
                try:
                    if args.stage == "filter":
                        data.filter_seeds(run, api)
                    elif args.stage == "prompts":
                        data.test_prompts(run, api)
                    elif args.stage == "generate":
                        data.generate(run, api, attrs, args)
                    elif args.stage == "build":
                        info["dataset_method"] = quality.METHOD
                        write_json(run / "metadata.json", info)
                        with progress.terminal_display(run) as display:
                            build_dataset(run, api, attrs, args, info["config"], display)
                    else:
                        info["dataset_method"] = quality.METHOD
                        write_json(run / "metadata.json", info)
                        with progress.terminal_display(run) as display:
                            quality.construct(run, api, attrs, args, top_up=False, display=display)
                finally:
                    api.close()
            if args.stage not in info["completed_stages"]:
                info["completed_stages"].append(args.stage)
            write_json(run / "metadata.json", info)
    except (ValueError, OSError, ImportError) as error:
        cli.exit(1, f"{args.stage}: {error}\n")
    print(f"{args.stage} complete: {run}")


if __name__ == "__main__":
    main()
