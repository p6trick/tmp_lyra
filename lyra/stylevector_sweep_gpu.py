"""Multi-block activation capture and resumable Qwen sweep jobs."""

from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from types import SimpleNamespace

from lyra.stylevector_io import atomic_path, digest, read_json, write_json, write_jsonl
from lyra.stylevector_qwen import QwenReference
from lyra.stylevector_sweep_plan import freeze, sha256_file


HIDDEN_SIZE = 4096


def progress(items, description, *, position=0):
    from tqdm import tqdm

    return tqdm(items, desc=description, position=position, disable=None)


def make_backend(config, gpu, shard):
    return QwenReference(SimpleNamespace(
        model=config["model"]["name"], revision=config["model"]["revision"], gpu=gpu, shard=shard,
        token_position=config["extraction"]["token_position"],
    ))


def model_identity(backend):
    return {key: value for key, value in backend.settings.items() if key != "layer_zero_based"}


def activation_path(run, register, index):
    return run / "activations" / register / f"{index:03d}.safetensors"


def extraction_subset(run, config, subset):
    reused = read_json(run / "pilot_inputs.json")["reused_vector_sha256"] if config["mode"] == "pilot" else {}
    fresh = {register: rows for register, rows in subset.items()
             if vector_path(run, register, config["layers"][0]).name not in reused}
    return fresh, reused


def activation_plan(run, config, subset):
    plan = {
        "layers": config["layers"], "config_sha256": digest(config),
        "sample_ids": {register: [row["id"] for row in rows] for register, rows in subset.items()},
    }
    freeze(run / "activations" / "plan.json", plan)
    return plan


def extract_activations(run, config, subset, args):
    from safetensors.torch import save_file

    subset, _ = extraction_subset(run, config, subset)
    activation_plan(run, config, subset)
    layers = config["layers"]
    jobs = [(activation_path(run, name, index), row)
            for name, rows in subset.items() for index, row in enumerate(rows)]
    todo = [(path, row) for path, row in jobs if not path.is_file()]
    if todo:
        backend = make_backend(config, args.gpu, args.shard)
        freeze(run / "model_backend.json", model_identity(backend))
        for path, row in progress(todo, "Activation pairs"):
            prefix = backend.prompt_ids(row["content_prompt"])
            positive = backend.activations(prefix, row["positive"], layers)
            negative = backend.activations(prefix, row["negative"], layers)
            difference = backend.torch.stack([positive[layer] - negative[layer] for layer in layers]).contiguous()
            if difference.shape != (len(layers), HIDDEN_SIZE) or not backend.torch.isfinite(difference).all():
                raise ValueError(f"Invalid activation difference for {row['id']}.")
            with atomic_path(path) as temp:
                save_file({"difference": difference}, str(temp), metadata={"sample_id": row["id"]})
    freeze(run / "activations" / "complete.json", {"pairs": len(jobs), "forwards": 2 * len(jobs), "layers": layers})


def vector_path(run, register, layer):
    return run / "vectors" / f"{register}__layer_{layer:02d}.safetensors"


def construct_vectors(run, config, subset):
    import numpy as np
    from safetensors import safe_open
    from safetensors.numpy import save_file

    subset, reused = extraction_subset(run, config, subset)
    plan = activation_plan(run, config, subset)
    layers = config["layers"]
    if read_json(run / "activations" / "complete.json")["pairs"] != sum(len(rows) for rows in subset.values()):
        raise ValueError("Activation extraction is incomplete.")
    backend_hash = digest(read_json(run / "model_backend.json"))
    manifest = run / "vectors" / "manifest.json"
    if manifest.exists():
        verify_vectors(run, config)
        return
    checksums = dict(reused)
    if any(sha256_file(run / "vectors" / name) != checksum for name, checksum in checksums.items()):
        raise ValueError("Reused pilot vectors changed after the inputs were prepared.")
    for register, ids in plan["sample_ids"].items():
        samples = []
        for index, expected in enumerate(ids):
            with safe_open(str(activation_path(run, register, index)), framework="np") as handle:
                if handle.metadata().get("sample_id") != expected:
                    raise ValueError(f"Activation sample identity mismatch for {expected}.")
                sample = handle.get_tensor("difference")
                if sample.shape != (len(layers), HIDDEN_SIZE) or not np.isfinite(sample).all():
                    raise ValueError(f"Invalid cached activation for {expected}.")
                samples.append(sample)
        averages = np.mean(np.stack(samples), axis=0, dtype=np.float32)
        for layer, vector in zip(layers, averages):
            if not np.isfinite(vector).all() or not np.any(vector):
                raise ValueError(f"Invalid unnormalized vector for {register}, layer {layer}.")
            path = vector_path(run, register, layer)
            with atomic_path(path) as temp:
                save_file({"style_vector": np.ascontiguousarray(vector)}, str(temp))
            checksums[path.name] = sha256_file(path)
    freeze(manifest, {"sha256": checksums, "model_backend_sha256": backend_hash, "activation_plan_sha256": digest(plan),
                      "config_sha256": digest(config)})


def verify_vectors(run, config):
    info = read_json(run / "vectors" / "manifest.json")
    if info["config_sha256"] != digest(config):
        raise ValueError("Vector manifest belongs to a different experiment configuration.")
    backend = read_json(run / "model_backend.json")
    if info["model_backend_sha256"] != digest(backend):
        raise ValueError("Model backend differs from that used to build the vectors.")
    expected = {vector_path(run, register, layer).name for register in config["registers"] for layer in config["layers"]}
    if set(info["sha256"]) != expected or any(sha256_file(run / "vectors" / name) != checksum
                                               for name, checksum in info["sha256"].items()):
        raise ValueError("Missing or modified StyleVector files.")
    return info, backend


def generation_path(run, split, job):
    return run / "generations" / split / "items" / f"{job['id']}.json"


def generation_plan(run, split, config, jobs, selection_hash=None):
    vectors, _ = verify_vectors(run, config)
    return {"split": split, "config_sha256": digest(config), "jobs_sha256": digest(jobs),
            "vectors_sha256": digest(vectors), "validation_selection_sha256": selection_hash,
            "total_outputs": len(jobs), "baseline_outputs": sum(not job["alpha"] for job in jobs)}


def read_generated(run, split, jobs, *, config, selection_hash=None):
    expected = generation_plan(run, split, config, jobs, selection_hash)
    if read_json(run / "generations" / split / "plan.json") != expected:
        raise ValueError(f"The {split} generation plan does not match the frozen inputs.")
    results = []
    for job in jobs:
        path = generation_path(run, split, job)
        if not path.is_file():
            raise ValueError(f"No generation for {job['id']}. Finish {split} generation first.")
        row = read_json(path)
        if any(row.get(key) != value for key, value in job.items()) or not isinstance(row.get("text"), str):
            raise ValueError(f"Generation cache identity mismatch for {job['id']}.")
        results.append(row)
    return results


def generate_worker(run, split, jobs, config, expected, gpu, shard, position):
    from safetensors.torch import load_file

    backend = make_backend(config, gpu, shard)
    if model_identity(backend) != expected:
        raise ValueError("Generation backend differs from activation extraction. Check the model revision and libraries.")
    vectors = {}
    for job in progress(jobs, f"{split} {'sharded' if shard else f'GPU {gpu}'}", position=position):
        key = (job["register"], job["layer"])
        if job["alpha"] and key not in vectors:
            vectors[key] = load_file(str(vector_path(run, *key)))["style_vector"]
        trace = {"prefill_calls": 0, "decode_calls": 0} if config["mode"] in ("smoke", "pilot") else None
        result = backend.generate(job["prompt"], vectors.get(key), job["alpha"], layer=job["layer"],
                                  max_new_tokens=config["generation"]["max_new_tokens"], trace=trace,
                                  measure_norms=config["mode"] == "pilot")
        if trace is not None:
            expected_trace = {"prefill_calls": int(bool(job["alpha"])),
                              "decode_calls": max(0, result["token_count"] - 1) if job["alpha"] else 0}
            if trace != expected_trace:
                raise RuntimeError(f"Unexpected steering hook calls for {job['id']}: {trace}.")
        write_json(generation_path(run, split, job), {**job, **result, "hook_trace": trace,
                   "placement": {"gpu": None if shard else gpu, "sharded": shard}})


def generate_split(run, split, config, jobs, args, selection_hash=None):
    plan = generation_plan(run, split, config, jobs, selection_hash)
    freeze(run / "generations" / split / "plan.json", plan)
    expected = read_json(run / "model_backend.json")
    todo = [job for job in jobs if not generation_path(run, split, job).is_file()]
    if args.replica_gpus and todo:
        gpus = args.replica_gpus
        if len(set(gpus)) != 2 or min(gpus) < 0:
            raise ValueError("--replica-gpus requires two distinct visible GPU indexes.")
        with ProcessPoolExecutor(max_workers=2, mp_context=get_context("spawn")) as executor:
            futures = [executor.submit(generate_worker, run, split, todo[rank::2], config, expected, gpu, False, rank)
                       for rank, gpu in enumerate(gpus) if todo[rank::2]]
            for future in futures:
                future.result()
    elif todo:
        generate_worker(run, split, todo, config, expected, args.gpu, args.shard, 0)
    results = read_generated(run, split, jobs, config=config, selection_hash=selection_hash)
    if config["mode"] == "smoke":
        used = {row["layer"] for row in results if row["alpha"] and row["hook_trace"]["decode_calls"]}
        expected_layers = {job["layer"] for job in jobs if job["alpha"]}
        if used != expected_layers:
            raise RuntimeError(f"Smoke test did not exercise decode-time hooks on layers {sorted(expected_layers - used)}.")
    write_jsonl(run / "generations" / split / "results.jsonl", results)
