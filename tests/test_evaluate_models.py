import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import src.generation.evaluate_models as evaluation
from src.generation.evaluate_models import (
    CRITERIA,
    parse_judge_response,
    run_comparison,
    summarize_results,
)


def judge_payload(scores: dict[str, int]) -> str:
    return json.dumps(
        {
            criterion: {"score": score, "reason": "Korte testreden."}
            for criterion, score in scores.items()
        }
    )


class ParseJudgeResponseTests(unittest.TestCase):
    def test_parses_valid_scores_and_ignores_surrounding_text(self) -> None:
        scores = {criterion: 2 for criterion in CRITERIA}

        parsed = parse_judge_response(
            "Beoordeling:\n" + judge_payload(scores) + "\nEinde."
        )

        self.assertEqual(set(parsed), set(CRITERIA))
        self.assertEqual(parsed["source_fidelity"]["score"], 2)

    def test_rejects_scores_outside_the_rubric(self) -> None:
        scores = {criterion: 2 for criterion in CRITERIA}
        scores["source_fidelity"] = 3

        with self.assertRaisesRegex(ValueError, "moet 0, 1 of 2 zijn"):
            parse_judge_response(judge_payload(scores))


class ModelComparisonTests(unittest.TestCase):
    def test_summary_excludes_fallback_runs_from_averages(self) -> None:
        scores = {
            criterion: {"score": 1, "reason": "Test."}
            for criterion in CRITERIA
        }
        results = [
            {
                "model": "model-a",
                "status": "scored",
                "scores": scores,
                "generation_seconds": 4.0,
            },
            {
                "model": "model-a",
                "status": "fallback",
                "scores": None,
                "generation_seconds": 2.0,
            },
        ]

        summary = summarize_results(results)["model-a"]

        self.assertEqual(summary["scored_runs"], 1)
        self.assertEqual(summary["unscored_runs"], 1)
        self.assertEqual(summary["mean_total_score_out_of_8"], 4)
        self.assertEqual(summary["mean_generation_seconds"], 4)

    def test_rejects_the_compared_model_as_its_own_judge(self) -> None:
        with patch.dict(os.environ, {"LLM_PROVIDER": "groq"}):
            with self.assertRaisesRegex(ValueError, "verschilt"):
                run_comparison(
                    models=["model-a", "model-b"],
                    judge_model="model-a",
                    judge_provider="groq",
                    output_path=Path("unused-results.json"),
                )

    def test_runs_fixed_scenarios_and_excludes_fallback_outputs(self) -> None:
        hits = [
            {
                "title": "Testspel",
                "content": "Teams spelen samen.",
                "source_url": "https://example.test/game",
                "metadata": {
                    "leeftijd": "8-12",
                    "terrein": "bos",
                    "duur": "30 minuten",
                },
            }
        ]
        scores = {
            criterion: {"score": 2, "reason": "Voldoet in test."}
            for criterion in CRITERIA
        }

        def fake_generate_activity(**kwargs: object) -> str:
            if os.environ["LLM_MODEL"] == "model-a":
                print(evaluation.FALLBACK_MARKER)
            return "Testactiviteit"

        with tempfile.TemporaryDirectory() as directory:
            output_path = Path(directory) / "results.json"
            with patch.dict(
                os.environ,
                {"LLM_PROVIDER": "groq", "LLM_MODEL": "original-model"},
            ):
                with (
                    patch.object(evaluation, "search_games", return_value=hits),
                    patch.object(
                        evaluation, "generate_activity", side_effect=fake_generate_activity
                    ),
                    patch.object(evaluation, "_judge_activity", return_value=scores),
                ):
                    payload = run_comparison(
                        models=["model-a", "model-b"],
                        judge_model="judge-model",
                        judge_provider="groq",
                        output_path=output_path,
                    )

                self.assertEqual(os.environ["LLM_MODEL"], "original-model")

            self.assertEqual(len(payload["results"]), 6)
            self.assertEqual(payload["summary"]["model-a"]["scored_runs"], 0)
            self.assertEqual(payload["summary"]["model-a"]["unscored_runs"], 3)
            self.assertEqual(payload["summary"]["model-b"]["scored_runs"], 3)
            self.assertEqual(
                json.loads(output_path.read_text(encoding="utf-8"))["results"],
                payload["results"],
            )


if __name__ == "__main__":
    unittest.main()
