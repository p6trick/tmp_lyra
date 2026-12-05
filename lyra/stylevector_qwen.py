"""Reference Qwen3-8B backend. The historical Lyra backend was not in this checkout."""

from pathlib import Path
from statistics import fmean

from lyra.stylevector_data import REGISTER_NAMES, legacy_prompts, normalized
from lyra.stylevector_io import atomic_path, digest, read_json, read_jsonl, write_json, write_text


LAYER = 17
ALPHAS = (0.0, 0.5, 1.0)
MAX_NEW_TOKENS = 1024
TOKEN_POSITIONS = ("last-response", "mean-response", "assistant-end")


def norm_summary(values):
    return {"count": len(values), "min": min(values), "mean": fmean(values), "max": max(values)} if values else None


def selected_pairs(run, target):
    datasets = run / "datasets"
    manifest = read_json(datasets / "manifest.json")
    if manifest["target"] != target:
        raise ValueError(f"Run quality must select exactly {target} pairs per register first.")
    heldout = read_json(run / "heldout_prompts.json")
    if digest(heldout) != manifest["holdout"]:
        raise ValueError("Holdout prompts changed after quality filtering.")
    forbidden_ids = {p["seed_id"] for p in heldout}
    forbidden_text = {normalized(p["prompt"]) for p in heldout}
    selected = {}
    for name in REGISTER_NAMES:
        rows = read_jsonl(datasets / f"{name}.jsonl")
        if len(rows) != target or digest(rows) != manifest["registers"][name]:
            raise ValueError(f"Selected pairs changed for {name}. Rerun quality.")
        for row in rows:
            texts = {normalized(row[field]) for field in ("content_prompt", "genre_query", "positive", "negative")}
            if texts & forbidden_text or forbidden_ids.intersection(row["seed_ids"]):
                raise ValueError(f"Held-out input leaked into {row['id']}.")
        selected[name] = rows
    return selected


class QwenReference:
    def __init__(self, args):
        import torch
        import transformers
        from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig

        if not torch.cuda.is_available():
            raise ValueError("A CUDA GPU is required. Check the NVIDIA driver and PyTorch wheel.")
        count = torch.cuda.device_count()
        devices = range(count) if args.shard else (args.gpu,)
        if args.shard and count != 2:
            raise ValueError("For --shard, expose exactly two GPUs via CUDA_VISIBLE_DEVICES.")
        for i in devices:
            if not 0 <= i < count:
                raise ValueError(f"CUDA device {i} is not visible.")
            with torch.cuda.device(i):
                if not torch.cuda.is_bf16_supported(including_emulation=False):
                    raise ValueError(f"CUDA device {i} does not support native bfloat16.")
        model_kwargs = {"local_files_only": True, "revision": args.revision}
        self.tokenizer = AutoTokenizer.from_pretrained(args.model, **model_kwargs)
        self.model = AutoModelForCausalLM.from_pretrained(
            args.model, **model_kwargs, torch_dtype=torch.bfloat16, use_safetensors=True,
            device_map="balanced" if args.shard else {"": args.gpu},
        ).eval()
        config = self.model.config
        if (config.model_type, config.num_hidden_layers, config.hidden_size) != ("qwen3", 36, 4096):
            raise ValueError("Expected the Qwen3-8B architecture (36 decoder blocks, width 4096).")
        if any(str(device) in {"cpu", "disk"} for device in self.model.hf_device_map.values()):
            raise ValueError("GPU placement requires CPU/disk offload. Free GPU memory first.")
        self.layers = self.model.model.layers
        self.torch = torch
        self.position = args.token_position
        self.device = self.model.get_input_embeddings().weight.device
        self.eos = self.model.generation_config.eos_token_id
        if self.eos is None:
            self.eos = self.tokenizer.eos_token_id
        self.eos_ids = {self.eos} if isinstance(self.eos, int) else set(self.eos)
        pad = self.tokenizer.pad_token_id
        self.generation = GenerationConfig(
            do_sample=False, num_beams=1, max_new_tokens=MAX_NEW_TOKENS, use_cache=True,
            eos_token_id=self.eos, pad_token_id=min(self.eos_ids) if pad is None else pad,
            bos_token_id=self.tokenizer.bos_token_id,
        )
        local = Path(args.model)
        local_weights = []
        if local.is_dir():
            local_weights = [[p.name, p.stat().st_size, p.stat().st_mtime_ns]
                             for p in sorted(local.glob("*.safetensors"))]
        self.settings = {
            "backend": "qwen3_reference_v1", "model": args.model, "revision": args.revision,
            "resolved_revision": getattr(self.model.config, "_commit_hash", None),
            "local_weights": local_weights, "tokenizer_template": digest(self.tokenizer.chat_template),
            "precision": "bfloat16", "layer_zero_based": LAYER, "token_position": self.position,
            "torch": str(torch.__version__), "transformers": transformers.__version__,
            "enable_thinking": False, "use_model_defaults": False, "steering_position": "after_prompt",
        }

    def prompt_ids(self, prompt):
        rendered = self.tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}], tokenize=False,
            add_generation_prompt=True, enable_thinking=False,
        )
        return self.tokenizer.encode(rendered, add_special_tokens=False)

    def inputs(self, ids):
        return self.torch.tensor([ids], dtype=self.torch.long, device=self.device)

    @staticmethod
    def hidden(output):
        return output[0] if isinstance(output, tuple) else output

    def activation(self, prefix, response):
        return self.activations(prefix, response, (LAYER,))[LAYER]

    def activations(self, prefix, response, layers):
        response_ids = self.tokenizer.encode(response, add_special_tokens=False)
        if not response_ids:
            raise ValueError("Cannot extract an activation for an empty response.")
        ids = prefix + response_ids
        if self.position == "assistant-end":
            ids = ids + [self.tokenizer.convert_tokens_to_ids("<|im_end|>")]
        if len(ids) > self.model.config.max_position_embeddings:
            raise ValueError(f"Pair length {len(ids)} exceeds Qwen context length.")
        captured = {}

        def capture(layer):
            def record(_module, _inputs, output):
                hidden = self.hidden(output)[0]
                captured[layer] = (hidden[len(prefix):].float().mean(dim=0)
                                   if self.position == "mean-response" else hidden[-1].float())
            return record

        hooks = []
        try:
            for layer in layers:
                hooks.append(self.layers[layer].register_forward_hook(capture(layer)))
            with self.torch.inference_mode():
                self.model.model(input_ids=self.inputs(ids), use_cache=False)
        finally:
            for hook in hooks:
                hook.remove()
        if set(captured) != set(layers):
            raise RuntimeError("Not all requested decoder-block hooks fired.")
        return {layer: captured[layer].cpu() for layer in layers}

    def generate(self, prompt, vector=None, alpha=0.0, *, layer=LAYER, max_new_tokens=MAX_NEW_TOKENS, trace=None,
                 measure_norms=False):
        ids = self.prompt_ids(prompt)
        if len(ids) + max_new_tokens > self.model.config.max_position_embeddings:
            raise ValueError("Prompt plus generation budget exceeds Qwen context length.")
        input_ids = self.inputs(ids)
        hook = None
        before = []
        applied_norm = None
        if alpha:
            if vector is None:
                raise ValueError("A nonzero alpha requires a style vector.")
            # With batch size one and KV cache, the first forward is the full prompt.
            # Subsequent forwards receive only newly generated tokens.
            is_prefill = True
            delta = vector * alpha

            def steer(_module, _inputs, output):
                nonlocal is_prefill, delta, applied_norm
                if is_prefill:
                    is_prefill = False
                    if trace is not None:
                        trace["prefill_calls"] += 1
                    return output
                hidden = self.hidden(output)
                delta = delta.to(device=hidden.device, dtype=hidden.dtype)
                if measure_norms:
                    # Keep scalars on device until generation finishes; no per-token CPU sync.
                    before.append(self.torch.linalg.vector_norm(hidden.float(), dim=-1).flatten())
                    if applied_norm is None:
                        applied_norm = self.torch.linalg.vector_norm(delta.float())
                shifted = hidden + delta
                if trace is not None:
                    trace["decode_calls"] += 1
                return (shifted, *output[1:]) if isinstance(output, tuple) else shifted

            hook = self.layers[layer].register_forward_hook(steer)
        try:
            with self.torch.inference_mode():
                result = self.model.generate(
                    input_ids=input_ids, attention_mask=self.torch.ones_like(input_ids),
                    generation_config=self.generation, use_model_defaults=False, max_new_tokens=max_new_tokens,
                )
        finally:
            if hook is not None:
                hook.remove()
        new_ids = result[0, len(ids):].tolist()
        eos = bool(new_ids and new_ids[-1] in self.eos_ids)
        truncated = len(new_ids) == max_new_tokens and not eos
        result = {"text": self.tokenizer.decode(new_ids, skip_special_tokens=True, clean_up_tokenization_spaces=False),
                  "token_count": len(new_ids), "truncated": truncated,
                  "finish_reason": "eos" if eos else "length" if truncated else "other"}
        if measure_norms:
            activation_values = self.torch.cat(before).tolist() if before else []
            applied = applied_norm.item() if applied_norm is not None else None
            ratios = [applied / value for value in activation_values if value > 0] if applied is not None else []
            vector_norm = self.torch.linalg.vector_norm(vector.float()).item() if vector is not None else None
            result["intervention_norms"] = {
                "vector_l2": vector_norm,
                "scaled_vector_l2": abs(alpha) * vector_norm if vector_norm is not None else None,
                "applied_vector_l2": applied,
                "pre_activation_l2": norm_summary(activation_values), "delta_over_activation": norm_summary(ratios),
                "pre_activation_l2_by_decode_token": activation_values,
            }
        return result


def extract(run, args):
    from safetensors.torch import save_file

    selected = selected_pairs(run, args.target)
    backend = QwenReference(args)
    vector_dir = run / "vectors"
    datasets = {name: digest(rows) for name, rows in selected.items()}
    for name, rows in selected.items():
        vector_path = vector_dir / f"{name}.safetensors"
        provenance = {"dataset": datasets[name], "pairs": len(rows), "extraction": backend.settings}
        metadata_path = vector_dir / f"{name}.json"
        if vector_path.exists() and metadata_path.exists() and read_json(metadata_path) == provenance:
            continue
        differences = []
        for row in rows:
            prefix = backend.prompt_ids(row["content_prompt"])
            positive = backend.activation(prefix, row["positive"])
            negative = backend.activation(prefix, row["negative"])
            differences.append(positive - negative)
        vector = backend.torch.stack(differences).mean(dim=0).contiguous()
        if not backend.torch.isfinite(vector).all() or not vector.abs().any():
            raise ValueError(f"Invalid mean activation difference for {name}.")
        with atomic_path(vector_path) as temp:
            save_file({"style_vector": vector}, str(temp))
        write_json(metadata_path, provenance)
        print(f"{name}: saved {len(rows)}-pair vector", flush=True)


def comparison(prompts, results):
    sections = ["# Attribute-guided StyleVector comparison\n",
                "Qwen3 reference backend. Alpha 0 outputs are shared by all registers.\n"]
    for prompt in prompts:
        sections.extend([f"## {prompt['id']} · {prompt['group']}\n", fenced(prompt["prompt"])])
        for row in (r for r in results if r["prompt_id"] == prompt["id"]):
            label = REGISTER_NAMES.get(row["register"], "Baseline (all registers)")
            sections.extend([
                f"### {label} · α={row['alpha']}\n",
                f"Tokens: {row['token_count']} | Truncated: {str(row['truncated']).lower()}\n",
                fenced(row["text"]),
            ])
    return "\n".join(sections)


def fenced(text):
    fence = "`" * 3
    while fence in text:
        fence += "`"
    return f"{fence}text\n{text}\n{fence}\n"


def steer(run, args):
    from safetensors.torch import load_file

    selected = selected_pairs(run, args.target)
    heldout = read_json(run / "heldout_prompts.json")
    legacy = legacy_prompts(args.existing_prompts)
    prompts = legacy + heldout
    keys = {normalized(p["prompt"]) for p in prompts}
    if len(keys) != len(prompts):
        raise ValueError("The six test prompts must be distinct.")
    for rows in selected.values():
        for row in rows:
            if any(normalized(row[field]) in keys for field in ("content_prompt", "genre_query", "positive", "negative")):
                raise ValueError(f"Test text overlaps with training pair {row['id']}.")
    write_json(run / "test_prompts.json", prompts)
    backend = QwenReference(args)
    vectors = {}
    vector_dir = run / "vectors"
    for name, rows in selected.items():
        provenance = read_json(vector_dir / f"{name}.json")
        if provenance != {"dataset": digest(rows), "pairs": args.target, "extraction": backend.settings}:
            raise ValueError(f"Vector settings or selected dataset changed for {name}. Rerun extract first.")
        vector = load_file(str(vector_dir / f"{name}.safetensors"))["style_vector"]
        if vector.shape != (backend.model.config.hidden_size,) or not backend.torch.isfinite(vector).all():
            raise ValueError(f"Invalid steering vector for {name}.")
        vectors[name] = vector
    settings = {**backend.settings, "alphas": ALPHAS, "max_new_tokens": MAX_NEW_TOKENS,
                "decoding": "greedy", "cuda_device_map": backend.model.hf_device_map}
    vector_keys = {name: digest(vector.tolist()) for name, vector in vectors.items()}
    conditions = [("baseline", 0.0)] + [(name, alpha) for name in REGISTER_NAMES for alpha in ALPHAS if alpha]
    results = []
    for prompt in prompts:
        for register, alpha in conditions:
            key = digest([prompt, settings, register, alpha, vector_keys.get(register)])
            cache_path = run / "steering" / f"{key}.json"
            if cache_path.exists():
                row = read_json(cache_path)
            else:
                row = {"prompt_id": prompt["id"], "register": register, "alpha": alpha,
                       **backend.generate(prompt["prompt"], vectors.get(register), alpha)}
                write_json(cache_path, row)
            results.append(row)
        print(f"{prompt['id']}: {len(conditions)} conditions complete", flush=True)
    write_json(run / "results.json", {"settings": settings, "prompts": prompts, "results": results,
                                      "baseline_applies_to": list(REGISTER_NAMES)})
    write_text(run / "comparison.md", comparison(prompts, results))
