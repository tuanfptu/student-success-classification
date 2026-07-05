import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from student_success import NearestCentroidClassifier, classification_report, stratified_split


class StudentSuccessTests(unittest.TestCase):
    def test_classifier(self):
        x = pd.DataFrame({"id": range(6), "x": [0, 0.1, 5, 5.1, 10, 10.1]})
        y = pd.Series(["a", "a", "b", "b", "c", "c"])
        prediction = NearestCentroidClassifier().fit(x, y).predict(x)
        self.assertTrue(np.array_equal(prediction, y.to_numpy()))

    def test_stratified_split(self):
        target = pd.Series(["a"] * 10 + ["b"] * 10 + ["c"] * 10)
        train, validation = stratified_split(target)
        self.assertEqual(len(set(train) & set(validation)), 0)
        self.assertEqual(len(train) + len(validation), 30)

    def test_report(self):
        report = classification_report(np.array(["a", "b"]), np.array(["a", "b"]))
        self.assertEqual(report["accuracy"], 1.0)


if __name__ == "__main__":
    unittest.main()
