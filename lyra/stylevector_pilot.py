"""Verified reuse decisions and full-text reports for the four-register pilot."""

from shutil import copyfile

from lyra.stylevector_data import REGISTER_NAMES
from lyra.stylevector_io import atomic_path, digest, read_json, run_lock, write_json, write_jsonl, write_text
from lyra.stylevector_qwen import fenced
from lyra.stylevector_sweep_eval import read_scores, validation_grid
from lyra.stylevector_sweep_gpu import generation_path, read_generated, vector_path, verify_vectors
from lyra.stylevector_sweep_plan import BASELINE, freeze, load_prompts, make_jobs, output_id, sha256_file
from lyra.stylevector_sweep_report import plots, response_block


def extraction_matches(prior, config):
    return (prior["source"]["sha256"] == config["source"]["sha256"]
            and all(prior[key] == config[key] for key in ("pairs_per_register", "layers", "model", "extraction")))


def prepare_pilot(run, source, config):
    if not (source / "config.json").is_file():
        raise ValueError(f"Pilot source run not found: {source}")
    with run_lock(source):
        prior = read_json(source / "config.json")
        prompts = load_prompts(source, prior, "validation")
        if len(prompts) != 1 or any(prior[key] != config[key] for key in ("model", "generation")):
            raise ValueError("Pilot source must have one Validation prompt and exactly the same model and generation settings.")
        freeze(run / "validation_prompts.json", prompts)
        freeze(run / "prompt_manifest.json", {"validation": digest(prompts)})
        reuse = {}
        if extraction_matches(prior, config) and (source / "vectors" / "manifest.json").is_file():
            vectors, backend = verify_vectors(source, prior)
            for register in set(prior["registers"]).intersection(config["registers"]):
                for layer in config["layers"]:
                    target = vector_path(run, register, layer)
                    reuse[target.name] = vectors["sha256"][target.name]
                    if not target.exists():
                        with atomic_path(target) as temp:
                            copyfile(source / "vectors" / target.name, temp)
                            if sha256_file(temp) != reuse[target.name]:
                                raise ValueError(f"Source vector changed: {target.name}")
                    elif sha256_file(target) != reuse[target.name]:
                        raise ValueError(f"Existing pilot vector differs from its reuse source: {target.name}")
            if reuse:
                freeze(run / "model_backend.json", backend)
        freeze(run / "pilot_inputs.json", {
            "source_run": source.name, "source_config_sha256": digest(prior),
            "source_pairs_per_register": prior["pairs_per_register"], "required_pairs_per_register": config["pairs_per_register"],
            "source_validation_sha256": digest(prompts), "reused_vector_sha256": reuse,
        })
    print(f"Reused fixed Validation prompt and {len(reuse)} vectors (source: {prior['pairs_per_register']} pairs/register; "
          f"pilot: {config['pairs_per_register']}).", flush=True)


def reuse_generated_outputs(run, source, config, jobs):
    """Reuse only matching text jobs with the instrumentation needed by the pilot."""
    if not (source / "generations" / "validation" / "plan.json").is_file():
        return
    with run_lock(source):
        prior = read_json(source / "config.json")
        prior_prompts = load_prompts(source, prior, "validation")
        vectors, backend = verify_vectors(run, config)
        prior_vectors, prior_backend = verify_vectors(source, prior)
        if (prior["generation"] != config["generation"] or prior_backend != backend
                or prior_prompts != load_prompts(run, config, "validation")):
            print("Pilot did not reuse generated text: prompt, generation settings or runtime model identity differs.", flush=True)
            return
        prior_jobs = make_jobs(prior, prior_prompts)
        if any(not generation_path(source, "validation", job).is_file() for job in prior_jobs):
            return
        source_rows = {row["id"]: row for row in read_generated(source, "validation", prior_jobs, config=prior)}
        reused = []
        for job in jobs:
            previous = source_rows.get(job["id"])
            if previous is None or any(previous.get(key) != value for key, value in job.items()):
                continue
            if job["alpha"]:
                name = vector_path(run, job["register"], job["layer"]).name
                if (not extraction_matches(prior, config) or vectors["sha256"][name] != prior_vectors["sha256"].get(name)
                        or previous.get("hook_trace") is None or previous.get("intervention_norms") is None):
                    continue
            target = generation_path(run, "validation", job)
            if not target.exists():
                write_json(target, {**previous, "hook_trace": previous.get("hook_trace") or
                           {"prefill_calls": 0, "decode_calls": 0}, "intervention_norms": previous.get("intervention_norms"),
                           "reused_from": source.name})
            if read_json(target).get("reused_from") == source.name:
                reused.append(job["id"])
        write_json(run / "generation_reuse.json", {"source_run": source.name, "reused_outputs": reused})
        print(f"Reused {len(reused)} generation jobs from {source.name}.", flush=True)


INSPECTION = {
    "story": "Look for stronger narrative perspective, scene progression and an arc of events.",
    "poem": "Look for lineation, stanzas or poetic form emerging from prose.",
    "rap": "Look for rhyme, rhythmic phrasing, bars, verses or hooks.",
    "movie_script": "Look for scene headings, action lines, speaker names and dialogue formatting.",
}


def pilot_report(run, config):
    import numpy as np
    from safetensors.numpy import load_file

    prompts = load_prompts(run, config, "validation")
    jobs = make_jobs(config, prompts)
    rows = read_generated(run, "validation", jobs, config=config)
    scores = read_scores(run, "validation", config, jobs)
    baselines, grid = validation_grid(config, prompts, scores)
    out = run / "reports"
    write_json(out / "pilot_scores.json", {"baselines": baselines, "grid": grid})
    write_jsonl(out / "vector_norms.jsonl", (
        {"register": register, "layer": layer, "vector_l2": float(np.linalg.norm(
            load_file(str(vector_path(run, register, layer)))["style_vector"].astype(np.float64)))}
        for register in config["registers"] for layer in config["layers"]
    ))
    write_jsonl(out / "activation_norms.jsonl", (
        {key: row.get(key) for key in ("id", "register", "layer", "alpha", "hook_trace", "intervention_norms")}
        for row in rows
    ))
    prompt = prompts[0]
    by_id = {row["id"]: row for row in rows}
    parts = ["# Four-register pilot · Full-text comparison\n", "## Common prompt\n", fenced(prompt["prompt"]),
             "## Baseline · α=0\n", response_block(by_id[output_id(prompt["id"], BASELINE)])]
    for register in config["registers"]:
        parts.extend([f"## {REGISTER_NAMES[register]}\n", INSPECTION[register] + "\n"])
        for row in rows:
            if row["register"] == register:
                parts.extend([f"### Layer {row['layer']} · α={row['alpha']:g}\n", response_block(row)])
    write_text(out / "qualitative_pilot.md", "\n".join(parts))
    plots(out, config, {"baselines": baselines, "grid": grid})
