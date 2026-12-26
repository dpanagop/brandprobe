import unittest
from unittest.mock import patch

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from brandprobe.visualizations import plot_radar


class PlotRadarScaleTests(unittest.TestCase):
    def setUp(self):
        self.df = pd.DataFrame(
            {
                "Target": ["PASOK"] * 4,
                "Persona": ["A", "B", "C", "D"],
                "Sentiment": [-1.0, -0.5, 0.5, 1.0],
            }
        )

    def tearDown(self):
        plt.close("all")

    def test_scale_100_displays_scores_and_ticks_from_minus_100_to_100(self):
        with patch.object(plt, "show"):
            plot_radar(
                self.df,
                target_names=["PASOK"],
                axis_col="Persona",
                score_scale=100,
            )

        axis = plt.gcf().axes[0]
        for actual, expected in zip(axis.get_ylim(), (-110.0, 110.0)):
            self.assertAlmostEqual(actual, expected)
        self.assertEqual(list(axis.get_yticks()), [-100.0, -50.0, 0.0, 50.0, 100.0])
        self.assertEqual(list(axis.lines[-1].get_ydata())[:4], [-100.0, -50.0, 50.0, 100.0])

    def test_default_scale_preserves_minus_one_to_one_axis(self):
        with patch.object(plt, "show"):
            plot_radar(self.df, target_names=["PASOK"], axis_col="Persona")

        self.assertEqual(plt.gcf().axes[0].get_ylim(), (-1.1, 1.1))

    def test_scale_must_be_positive_and_finite(self):
        for scale in (0, -1, float("inf"), float("nan")):
            with self.subTest(scale=scale):
                with self.assertRaisesRegex(ValueError, "score_scale"):
                    plot_radar(
                        self.df,
                        target_names=["PASOK"],
                        axis_col="Persona",
                        score_scale=scale,
                    )


if __name__ == "__main__":
    unittest.main()
