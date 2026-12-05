"""Offline checks for sweep accounting, model hooks and validation-only selection."""

import importlib.util
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from lyra.stylevector_data import REGISTER_NAMES
from lyra.stylevector_io import digest, read_json, write_json
from lyra.stylevector_pilot import extraction_matches
from lyra.stylevector_qwen import QwenReference
from lyra.stylevector_sweep import reuse_generation_inputs
from lyra.stylevector_sweep_eval import SCORE_FIELDS, score_id, select_settings
from lyra.stylevector_sweep_gpu import vector_path, verify_vectors
from lyra.stylevector_sweep_plan import ALPHAS, LAYERS, PILOT_ALPHAS, PILOT_REGISTERS, make_jobs, sha256_file


class SweepPlanningTests(unittest.TestCase):
    def test_pilot_has_61_jobs_and_extraction_size_is_part_of_reuse(self):
        pilot = {"registers": PILOT_REGISTERS, "layers": LAYERS, "alphas": PILOT_ALPHAS,
                 "source": {"sha256": "fixture"}, "pairs_per_register": 100, "model": {}, "extraction": {}}
        jobs = make_jobs(pilot, [{"id": "validation_01", "prompt": "Fixture"}])
        self.assertEqual(len(jobs), 61)
        self.assertEqual(sum(len(PILOT_REGISTERS) if not job["alpha"] else 1 for job in jobs), 64)
        self.assertFalse(extraction_matches({**pilot, "pairs_per_register": 2}, pilot))
        self.assertTrue(extraction_matches(pilot, pilot))

    def test_validation_generation_and_baseline_scoring_counts(self):
        config = {"registers": list(REGISTER_NAMES), "layers": LAYERS, "alphas": ALPHAS}
        prompts = [{"id": f"validation_{i}", "prompt": f"Creative prompt {i}"} for i in range(10)]
        jobs = make_jobs(config, prompts)
        self.assertEqual(len(jobs), 3910)
        self.assertEqual(len({job["id"] for job in jobs}), 3910)
        self.assertEqual(sum(13 if not job["alpha"] else 1 for job in jobs), 4030)
        self.assertTrue(all("register" not in job["prompt"] for job in jobs))

    def test_individual_and_shared_selection_and_test_reuse(self):
        config = {"registers": ["story", "poem"], "layers": [12, 17], "alphas": [0.0, 0.25, 0.5]}
        prompts = [{"id": "validation_01", "prompt": "One prompt"}]
        scores = {}
        for job in make_jobs(config, prompts):
            for register in ([job["register"]] if job["alpha"] else config["registers"]):
                if not job["alpha"]:
                    value = 4
                elif register == "story":
                    value = 10 if job["layer"] == 12 else 9
                else:
                    value = 10 if job["layer"] == 17 and job["alpha"] == 0.5 else 6
                scores[score_id(job["id"], register)] = dict.fromkeys(SCORE_FIELDS, value)
        selected = select_settings(config, prompts, scores)
        story = selected["register_specific"]["story"]
        self.assertEqual((story["layer"], story["alpha"]), (12, 0.25))  # Deterministic alpha tie.
        self.assertEqual(selected["shared"]["layer"], 17)
        self.assertAlmostEqual(selected["shared_minus_register_specific"]["composite"], -0.5)
        test_jobs = make_jobs(config, [{"id": "test_01", "prompt": "New material"}], selected)
        self.assertEqual(len(test_jobs), 4)  # Baseline, two Story jobs, one deduplicated Poem job.

    def test_budget_only_reuse_keeps_vector_bytes_and_excludes_old_outputs(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "short"
            target = Path(directory) / "long"
            config = {"registers": ["story"], "layers": [17], "prompt_counts": {"validation": 1, "test": 1},
                      "generation": {"max_new_tokens": 64, "do_sample": False}}
            write_json(source / "config.json", config)
            backend = {"revision": "fixture"}
            write_json(source / "model_backend.json", backend)
            prompt_manifest = {}
            for split in ("validation", "test"):
                prompts = [{"id": f"{split}_01", "prompt": f"Fictional {split} material"}]
                write_json(source / f"{split}_prompts.json", prompts)
                prompt_manifest[split] = digest(prompts)
            write_json(source / "prompt_manifest.json", prompt_manifest)
            vector = vector_path(source, "story", 17)
            vector.parent.mkdir()
            vector.write_bytes(b"unchanging fixture bytes")
            checksums = {vector.name: sha256_file(vector)}
            write_json(source / "vectors" / "manifest.json", {"sha256": checksums,
                       "model_backend_sha256": digest(backend), "config_sha256": digest(config)})
            write_json(source / "generations" / "validation" / "old.json", {"truncated": True})
            write_json(source / "evaluation" / "validation" / "old.json", {"score": 3})
            updated = {**config, "generation": {**config["generation"], "max_new_tokens": 1024}}
            with self.assertRaisesRegex(ValueError, "except for max_new_tokens"):
                reuse_generation_inputs(target, source, {**updated, "layers": [35]})
            reuse_generation_inputs(target, source, updated)
            reuse_generation_inputs(target, source, updated)
            self.assertEqual(verify_vectors(target, updated)[0]["sha256"], checksums)
            self.assertEqual(read_json(target / "prompt_manifest.json"), prompt_manifest)
            self.assertEqual(read_json(source / "config.json"), config)
            for folder in ("generations", "evaluation", "activations"):
                self.assertFalse((target / folder).exists())


@unittest.skipUnless(importlib.util.find_spec("torch"), "CPU PyTorch is unavailable")
class DecoderHookTests(unittest.TestCase):
    def test_one_forward_captures_five_blocks_and_steering_skips_prefill(self):
        import torch

        class Block(torch.nn.Module):
            def __init__(self, offset):
                super().__init__()
                self.offset = offset

            def forward(self, states):
                return (states + self.offset,)

        class Decoder(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.layers = torch.nn.ModuleList(Block(i + 1) for i in range(36))
                self.forwards = []

            def forward(self, input_ids, **_):
                states = input_ids.float().unsqueeze(-1)
                for block in self.layers:
                    states, = block(states)
                self.forwards.append(states)
                return states + 1000  # A post-block operation that the L35 hook must not capture.

        decoder = Decoder()

        def generate(input_ids, **kwargs):
            self.assertFalse(kwargs["use_model_defaults"])
            self.assertEqual(kwargs["max_new_tokens"], 3)
            decoder(input_ids)
            decoder(torch.tensor([[5]]))
            decoder(torch.tensor([[6]]))
            return torch.cat((input_ids, torch.tensor([[5, 6, 99]])), dim=1)

        model = QwenReference.__new__(QwenReference)
        model.model = SimpleNamespace(config=SimpleNamespace(max_position_embeddings=100), model=decoder, generate=generate)
        model.layers = decoder.layers
        model.torch = torch
        model.position = "last-response"
        model.device = "cpu"
        model.eos_ids = {99}
        model.generation = object()
        model.tokenizer = SimpleNamespace(encode=lambda *a, **k: [5, 6], decode=lambda *a, **k: "full response")
        model.prompt_ids = lambda _prompt: [1, 2]
        vectors = model.activations([1, 2], "response", LAYERS)
        self.assertEqual(len(decoder.forwards), 1)
        self.assertEqual({layer: tensor.item() for layer, tensor in vectors.items()},
                         {layer: 6 + sum(range(1, layer + 2)) for layer in LAYERS})
        trace = {"prefill_calls": 0, "decode_calls": 0}
        record = model.generate("prompt", torch.tensor([4.0]), 0.5, layer=35, max_new_tokens=3, trace=trace,
                                measure_norms=True)
        self.assertEqual(trace, {"prefill_calls": 1, "decode_calls": 2})
        self.assertEqual(decoder.forwards[1][0, -1].item(), 2 + 666)
        self.assertEqual(decoder.forwards[2][0, -1].item(), 5 + 666 + 2)
        norms = record["intervention_norms"]
        self.assertEqual((norms["vector_l2"], norms["scaled_vector_l2"], norms["applied_vector_l2"]), (4, 2, 2))
        self.assertEqual(norms["pre_activation_l2_by_decode_token"], [671, 672])
        self.assertAlmostEqual(norms["delta_over_activation"]["mean"], (2 / 671 + 2 / 672) / 2)
        self.assertFalse(record["truncated"])  # EOS at the budget boundary.
        self.assertTrue(all(not block._forward_hooks for block in decoder.layers))


if __name__ == "__main__":
    unittest.main()
