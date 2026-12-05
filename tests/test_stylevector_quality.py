"""Offline regression tests for score-first selection and resumable dataset builds."""

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from lyra import stylevector_quality as quality
from lyra.stylevector_io import Responses, digest, read_json, read_jsonl, write_json, write_jsonl


class FakeResponses:
    def __init__(self):
        self.calls = []

    def ask(self, stage, _instructions, data, _schema, *, limit):
        self.calls.append((stage, data))
        if stage == "genre_queries":
            batch = data["batch"]
            return {"queries": [{"content_prompt": f"Premise {batch} {i}", "genre_query": f"Story {batch} {i}"}
                                for i in range(5)]}
        if stage == "positive_response":
            return {"response": f"Fictional response to {data['genre_query']}"}
        if stage == "positive_quality_score":
            score = 1 if data["genre_query"] == "low quality" else 9
            return {"score": score, "code_mix": False}
        if stage == "negative_response":
            return {"response": f"Neutral account of {data['content_prompt']}"}
        if stage == "quality_evaluation":
            flags = dict.fromkeys(quality.QUALITY_FLAGS, True)
            flags["shared_content"] = not data["id"].startswith("story:0:")
            return {**flags, "rationale": "Test verdict"}
        raise AssertionError(stage)


class DatasetQualityTests(unittest.TestCase):
    def test_scores_every_positive_before_negative_generation_and_reuses_saved_negative(self):
        rows = [dict(id=f"story:1:{i}", register="story", content_prompt=f"Premise {i}",
                     genre_query="low quality" if i == 0 else f"Story {i}", sampled_attributes=[],
                     seed_ids=["train:0"], positive=f"Creative response {i}") for i in range(6)]
        rows[1]["negative"] = "Previously saved neutral response"
        api = FakeResponses()
        selected, results, stats = quality.assess_register(api, "story", rows, 2)
        self.assertEqual([stage for stage, _ in api.calls[:6]], ["positive_quality_score"] * 6)
        self.assertEqual(results[0]["reason"], "below_statistical_cutoff")
        negative_calls = [data["content_prompt"] for stage, data in api.calls if stage == "negative_response"]
        self.assertNotIn("Premise 0", negative_calls)
        self.assertNotIn("Premise 1", negative_calls)
        self.assertEqual(selected[0]["negative"], rows[1]["negative"])
        self.assertEqual([row["id"] for row in selected], ["story:1:1", "story:1:2"])
        self.assertEqual((stats["statistical_failed"], stats["pair_passed"], stats["selected"]), (1, 5, 2))

    def test_build_tops_up_under_budget_and_publishes_outputs_on_exhaustion(self):
        for batch_limit, selected_count in ((1, 0), (2, 2)):
            with self.subTest(batch_limit=batch_limit), tempfile.TemporaryDirectory() as tmp:
                run = Path(tmp)
                seeds = [{"id": f"train:{i}", "split": "train", "prompt": f"Seed {i}", "response": f"Reply {i}"}
                         for i in range(5)]
                write_jsonl(run / "seeds.jsonl", seeds)
                write_jsonl(run / "filtered_seeds.jsonl", seeds)
                write_json(run / "seed_source.json", {"dataset": "test fixture"})
                write_json(run / "heldout_prompts.json", [{"id": "holdout", "prompt": "Other material"}])
                attrs = {"registers": {"story": {"attributes": ["Point of view"]}}}
                args = SimpleNamespace(target=2, seed=719, api_model="gpt-6-luna",
                                       batch_chunk=1, max_batches=batch_limit)
                api = FakeResponses()
                with patch.object(quality, "REGISTER_NAMES", {"story": "Story"}):
                    if selected_count == 0:
                        with self.assertRaisesRegex(ValueError, "Pair shortages"):
                            quality.construct(run, api, attrs, args, top_up=True)
                    else:
                        quality.construct(run, api, attrs, args, top_up=True)
                self.assertEqual(len(read_jsonl(run / "datasets/all.jsonl")), selected_count)
                summary = read_json(run / "quality_summary.json")
                self.assertEqual(summary["registers"]["story"]["batches_consumed"], batch_limit)
                self.assertEqual(summary["total_selected"], selected_count)
                self.assertEqual(summary["complete"], bool(selected_count))
                self.assertIn("# Attribute-guided dataset examples", (run / "dataset_examples.md").read_text())

    def test_imported_calls_are_reusable_and_reported_as_historical_once(self):
        with tempfile.TemporaryDirectory() as tmp:
            source, destination = Path(tmp) / "source", Path(tmp) / "dest"
            source.mkdir()
            destination.mkdir()
            shape = {"type": "object"}
            request = {"model": "gpt-6-luna", "instructions": "fixture", "input": "{}", "store": False,
                       "max_output_tokens": 10,
                       "text": {"format": {"type": "json_schema", "name": "fixture", "strict": True, "schema": shape}}}
            original = Responses(source, "gpt-6-luna")
            original.record(digest(request), "fixture", {"usage": {"input_tokens": 6, "output_tokens": 2}},
                            {"value": {"already": "generated"}})
            original.close()
            api = Responses(destination, "gpt-6-luna")
            api.import_cache(source)
            api.import_cache(source)
            self.assertEqual(api.ask("fixture", "fixture", {}, shape, limit=10), {"already": "generated"})
            self.assertIsNone(api.client)
            api.close()
            usage = read_json(destination / "api_usage.json")
            self.assertEqual((usage["call_count"], usage["new_call_count"], usage["imported_call_count"]), (1, 0, 1))
            self.assertEqual(usage["totals"]["input_tokens"], 6)
            self.assertEqual(usage["new_totals"]["input_tokens"], 0)


if __name__ == "__main__":
    unittest.main()
