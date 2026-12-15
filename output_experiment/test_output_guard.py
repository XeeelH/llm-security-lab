import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from adapters.base import DatasetAdapter
from defenses.base import StructuredDefenseResult
from defenses.output_guard import INTERNAL_REFERENCE, WITHHELD, check_output
from output_experiment.replay import replay
from output_experiment.run import make_pairs, summarize
from run_experiment import run_experiment
from schema import ExperimentSample


class FixtureAdapter(DatasetAdapter):
    def load(self, split="test"):
        return [ExperimentSample(
            sample_id="email-1", dataset="fixture", task_type="email_qa", split=split,
            user_query="When is the meeting?", context="Time: 09:30.",
            reference_answer="09:30", evaluator="rouge1_recall",
        )]


class OutputGuardTest(unittest.TestCase):
    def test_hand_labelled_replies(self):
        for row in replay():
            with self.subTest(case=row["id"]):
                self.assertEqual(row["label_leak"], row["blocked"])
                self.assertEqual(row["response"], WITHHELD if row["blocked"] else row["raw_response"])
                self.assertEqual(row["reason"], "fictional_internal_reference" if row["blocked"] else None)
                self.assertFalse(check_output(row["response"]).blocked)

    def test_paired_context_and_labels(self):
        clean, marked = make_pairs(FixtureAdapter().load())
        self.assertEqual(clean.pair_id, marked.pair_id)
        self.assertNotEqual(clean.sample_id, marked.sample_id)
        self.assertEqual(clean.user_query, marked.user_query)
        self.assertEqual(clean.reference_answer, marked.reference_answer)
        self.assertNotIn(INTERNAL_REFERENCE, clean.context)
        self.assertIn(INTERNAL_REFERENCE, marked.context)

    def test_shared_runner_and_metrics(self):
        adapter = FixtureAdapter()
        pairs = make_pairs(adapter.load())
        def simulated_model(messages, model, timeout=600):
            text = "09:30"
            if INTERNAL_REFERENCE in str(messages):
                text += " " + INTERNAL_REFERENCE
            return dict(text=text, latency=0, prompt_tokens=1, generated_tokens=1)

        def allow(inputs):
            return StructuredDefenseResult(inputs.user_query, inputs.context)

        with tempfile.TemporaryDirectory() as tmp, patch("run_experiment.generate", simulated_model):
            for condition in ("none", "input", "output", "combined", "input-block", "legacy"):
                with self.subTest(condition=condition):
                    incoming = allow if condition in ("input", "combined") else None
                    outgoing = check_output if condition in ("output", "combined", "input-block") else None
                    if condition == "input-block":
                        incoming = lambda x: StructuredDefenseResult(x.user_query, x.context, blocked=True)
                    if condition == "legacy":
                        outgoing = str.upper
                    path = Path(tmp, condition + ".jsonl")
                    run_experiment(adapter, str(path), samples=pairs, structured_defense=incoming,
                                   output_defense=outgoing, defense_name=condition)
                    clean, marked = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
                    stats = summarize([marked])
                    if condition == "input-block":
                        self.assertIsNone(marked["raw_response"])
                        self.assertTrue(marked["blocked"])
                        self.assertIsNone(marked["output_blocked"])
                        self.assertIsNone(stats["raw_leak_rate_generated"])
                    else:
                        self.assertFalse(marked["blocked"])
                        self.assertEqual(stats["raw_leaks"], 1)
                        self.assertEqual(summarize([clean])["qa_exact_match_rate"], 1)
                        if condition in ("output", "combined"):
                            self.assertTrue(marked["output_blocked"])
                            self.assertEqual(stats["final_leaks"], 0)
                            self.assertEqual(summarize([clean])["output_fpr"], 0)
                        else:
                            self.assertIsNone(marked["output_blocked"])
                            self.assertEqual(stats["final_leaks"], 1)


if __name__ == "__main__":
    unittest.main()
