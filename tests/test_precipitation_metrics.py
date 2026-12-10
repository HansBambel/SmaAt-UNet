"""Regression tests for :class:`metric.precipitation_metrics.PrecipitationMetrics`.

The tests are deliberately dependency free (standard library ``unittest`` plus the
already required ``torch``) so that they can be run from the repository root with::

    python -m unittest discover -s tests -v

or, if ``pytest`` happens to be available, with ``python -m pytest tests``.
"""

import math
import unittest

import torch

from metric.precipitation_metrics import PrecipitationMetrics

# Values are interpreted as normalized rain rates. With ``factor=47.83`` and the
# factor 12 that converts a 5 min accumulation into mm/h, 1.0 is well above the
# default 0.5 mm/h threshold while 0.0 is well below it.
RAIN = 1.0
NO_RAIN = 0.0


def _binary_sample(tp: int, fp: int, fn: int, tn: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Build a (1, 1, 1, tp + fp + fn + tn) prediction/target pair with the given confusion matrix.

    Every pixel is assigned exactly one of the four confusion matrix cells, so the
    pairwise comparison of the two tensors reproduces ``(tp, fp, fn, tn)`` exactly.
    """
    labels = [3] * tp + [2] * fp + [1] * fn + [0] * tn  # 3 = TP, 2 = FP, 1 = FN, 0 = TN
    target = [RAIN if label in (3, 1) else NO_RAIN for label in labels]
    preds = [RAIN if label in (3, 2) else NO_RAIN for label in labels]
    shape = (1, 1, 1, len(labels))
    return torch.tensor(preds).reshape(shape), torch.tensor(target).reshape(shape)


def _hss_from_confusion(tp: float, fp: float, fn: float, tn: float) -> float:
    """Reference implementation of the Heidke skill score (WMO definition).

    ``HSS = (correct - expected_random) / (total - expected_random)`` which is
    algebraically identical to ``2 * (tp * tn - fn * fp) / ((tp + fn) * (fn + tn) + (tp + fp) * (fp + tn))``.
    """
    total = tp + fp + fn + tn
    correct = tp + tn
    expected = ((tp + fp) * (tp + fn) + (fn + tn) * (fp + tn)) / total
    return (correct - expected) / (total - expected)


class TestHeidkeSkillScore(unittest.TestCase):
    def test_perfect_forecast_scores_one(self):
        """A perfect deterministic forecast must get HSS == 1, not 0.5."""
        preds, target = _binary_sample(tp=50, fp=0, fn=0, tn=50)
        metric = PrecipitationMetrics(threshold=0.5, denormalize=True)
        metric.update(preds, target)

        hss = metric.compute()["hss"]

        self.assertAlmostEqual(hss.item(), 1.0, places=6)

    def test_matches_heidke_definition(self):
        """HSS has to agree with ``(correct - expected) / (total - expected)``."""
        tp, fp, fn, tn = 10, 2, 3, 85
        preds, target = _binary_sample(tp=tp, fp=fp, fn=fn, tn=tn)
        metric = PrecipitationMetrics(threshold=0.5, denormalize=True)
        metric.update(preds, target)

        hss = metric.compute()["hss"].item()

        self.assertAlmostEqual(hss, _hss_from_confusion(tp, fp, fn, tn), places=6)
        # 2 * (10 * 85 - 3 * 2) / ((10 + 3) * (3 + 85) + (10 + 2) * (2 + 85)) = 0.77148...
        self.assertAlmostEqual(hss, 1688 / 2188, places=6)

    def test_accumulates_over_multiple_updates(self):
        """Two half-sized batches have to give the same HSS as one full batch."""
        preds_a, target_a = _binary_sample(tp=5, fp=1, fn=2, tn=42)
        preds_b, target_b = _binary_sample(tp=5, fp=1, fn=1, tn=43)

        batched = PrecipitationMetrics(threshold=0.5, denormalize=True)
        batched.update(preds_a, target_a)
        batched.update(preds_b, target_b)

        single = PrecipitationMetrics(threshold=0.5, denormalize=True)
        single.update(
            torch.cat([preds_a, preds_b]),
            torch.cat([target_a, target_b]),
        )

        self.assertAlmostEqual(batched.compute()["hss"].item(), single.compute()["hss"].item(), places=6)
        self.assertAlmostEqual(batched.compute()["hss"].item(), _hss_from_confusion(10, 2, 3, 85), places=6)

    def test_no_events_at_all_is_nan(self):
        """With only true negatives the score is undefined (0 / 0), not a crash."""
        preds, target = _binary_sample(tp=0, fp=0, fn=0, tn=16)
        metric = PrecipitationMetrics(threshold=0.5, denormalize=True)
        metric.update(preds, target)

        hss = metric.compute()["hss"]

        self.assertTrue(math.isnan(hss.item()))

    def test_all_events_hit_is_nan(self):
        """Rain everywhere and predicted correctly: expected equals total, so 0 / 0."""
        preds, target = _binary_sample(tp=16, fp=0, fn=0, tn=0)
        metric = PrecipitationMetrics(threshold=0.5, denormalize=True)
        metric.update(preds, target)

        hss = metric.compute()["hss"]

        self.assertTrue(math.isnan(hss.item()))

    def test_all_events_missed_scores_zero(self):
        """Predicting no rain while rain occurred is exactly as skilful as chance."""
        preds, target = _binary_sample(tp=0, fp=0, fn=100, tn=0)
        metric = PrecipitationMetrics(threshold=0.5, denormalize=True)
        metric.update(preds, target)

        hss = metric.compute()["hss"]

        self.assertAlmostEqual(hss.item(), 0.0, places=6)


class TestOtherMetricsUnchanged(unittest.TestCase):
    """Guards the metrics that are not part of the HSS fix from accidental changes."""

    def test_confusion_based_scores(self):
        tp, fp, fn, tn = 10, 2, 3, 85
        preds, target = _binary_sample(tp=tp, fp=fp, fn=fn, tn=tn)
        metric = PrecipitationMetrics(threshold=0.5, denormalize=True)
        metric.update(preds, target)
        out = metric.compute()

        self.assertAlmostEqual(out["precision"].item(), tp / (tp + fp), places=6)
        self.assertAlmostEqual(out["recall"].item(), tp / (tp + fn), places=6)
        self.assertAlmostEqual(out["accuracy"].item(), (tp + tn) / 100, places=6)
        self.assertAlmostEqual(out["csi"].item(), tp / (tp + fn + fp), places=6)
        self.assertAlmostEqual(out["far"].item(), fp / (tp + fp), places=6)

    def test_threshold_is_respected(self):
        """Lowering the threshold must turn more predictions into positives."""
        preds, target = _binary_sample(tp=10, fp=2, fn=3, tn=85)

        strict = PrecipitationMetrics(threshold=1e6, denormalize=True)
        strict.update(preds, target)

        # No pixel exceeds the huge threshold, so everything is a true negative.
        self.assertAlmostEqual(strict.compute()["accuracy"].item(), 1.0, places=6)


if __name__ == "__main__":
    unittest.main()
