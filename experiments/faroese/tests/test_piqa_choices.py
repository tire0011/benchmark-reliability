"""Offline regression: exercise real evaluator paths with deterministic scorer stubs."""
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
import eval_public
import eval_piqa_lmeval
from piqa_choices import validate_choices, valid_parallel_result, winner


def row(n=4, label=3):
    return {'prompt': 'test?', 'label': label, **{f'solution{i}': str(i) for i in range(n)}}


class PIQARegression(unittest.TestCase):
    def test_public_scores_four_choices(self):
        for normalized in (False, True):
            with patch.object(eval_public, 'log_likelihood', side_effect=[-5, -4, -3, -1]) as score:
                result, = eval_public.evaluate_piqa(None, None, [row()], 'cpu', normalized, expected_choices=4)
                self.assertEqual(score.call_count, 4)
                self.assertEqual(result.choice_logliks, [-5, -4, -3, -1])
                self.assertEqual(result.prediction, 3)
                self.assertTrue(result.correct)

    def test_continuation_scores_four_choices_and_all_metrics(self):
        with patch.object(eval_piqa_lmeval, 'loglikelihood_continuation',
                          side_effect=[(-5, 1), (-4, 1), (-3, 1), (-1, 1)]) as score:
            results = eval_piqa_lmeval.evaluate_piqa_lmeval_style(None, None, [row()], 'cpu', expected_choices=4)
            self.assertEqual(score.call_count, 4)
            self.assertEqual(results[0].prediction, 3)
            self.assertEqual(results[0].choice_logliks, [-5, -4, -3, -1])
            self.assertEqual(eval_piqa_lmeval.compute_accuracies(results), (100, 100, 100))

    def test_binary_legacy_behavior(self):
        for scores, label in (([-3, -2], 1), ([-2, -2], 1), ([-2, -3], 0)):
            with patch.object(eval_public, 'log_likelihood', side_effect=scores):
                result, = eval_public.evaluate_piqa(None, None, [row(2, label)], 'cpu', expected_choices=2)
                self.assertEqual(result.prediction, label)
            with patch.object(eval_piqa_lmeval, 'loglikelihood_continuation', side_effect=[(v, 1) for v in scores]):
                results = eval_piqa_lmeval.evaluate_piqa_lmeval_style(None, None, [row(2, label)], 'cpu', expected_choices=2)
                self.assertEqual(eval_piqa_lmeval.compute_accuracies(results), (100, 100, 100))

    def test_invalid_inputs_fail_before_scoring(self):
        bad_rows = [row(3, 2), row(4, 4), row(4, -1), row(4, True)]
        for bad in bad_rows:
            with patch.object(eval_public, 'log_likelihood') as score:
                with self.assertRaises(ValueError):
                    eval_public.evaluate_piqa(None, None, [row(), bad], 'cpu', expected_choices=4)
                score.assert_not_called()
            with patch.object(eval_piqa_lmeval, 'loglikelihood_continuation') as score:
                with self.assertRaises(ValueError):
                    eval_piqa_lmeval.evaluate_piqa_lmeval_style(None, None, [row(), bad], 'cpu', expected_choices=4)
                score.assert_not_called()
        with self.assertRaises(ValueError):
            validate_choices(row(), 2)
        with self.assertRaises(ValueError):
            winner([0, float('nan')])

    def test_archived_results_rejected_and_complete_result_accepted(self):
        for path in (ROOT / 'results').glob('*_piqa_parallel*.json'):
            with self.subTest(path=path.name):
                data = json.loads(path.read_text())
                if '_4choice' in path.name:
                    # Corrected four-choice re-evaluation: valid and accepted.
                    self.assertTrue(data['evaluation_valid'])
                    self.assertTrue(valid_parallel_result(data))
                else:
                    # Historical two-of-four-choice runs: invalid and rejected.
                    self.assertFalse(data['evaluation_valid'])
                    self.assertFalse(valid_parallel_result(data))
        self.assertTrue(valid_parallel_result({
            'num_choices': 4,
            'predictions': [{'choice_logliks': [-4, -3, -2, -1], 'reference': 3, 'prediction': 3}],
        }))


if __name__ == '__main__':
    unittest.main()
