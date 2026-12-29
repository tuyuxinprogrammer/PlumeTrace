"""Exercise the installed CLI on a lossless excerpt and a stationary control."""

import csv
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import cv2 as cv

SAMPLE = Path(__file__).resolve().parents[1] / "examples/plume.avi"


def run_module(module, *args):
    subprocess.run([sys.executable, "-m", module, *args], check=True)


class DemoTest(unittest.TestCase):
    def analyze(self, source, output):
        run_module("plumetrace", "--input", source, "--out", output, "--no-video", "--review")
        run_module("plumetrace.verify_results", output)
        html = (output / "review.html").read_text(encoding="utf-8")
        self.assertNotIn("__TRACE__", html)
        self.assertIn("data:image/jpeg;base64,", html)
        with (output / "frames/input.csv").open(encoding="utf-8-sig", newline="") as stream:
            return list(csv.DictReader(stream))

    def test_excerpt(self):
        with tempfile.TemporaryDirectory() as folder:
            trace = self.analyze(SAMPLE, Path(folder))
        self.assertEqual(len(trace), 36)
        triggers = [(int(r["frame"]), float(r["time_s"])) for r in trace if r["alarm"] == "1"]
        self.assertEqual(triggers, [(13, 0.48), (27, 1.04)])
        self.assertEqual([r["frame"] for r in trace if r["notify"] == "1"], ["13"])
        self.assertEqual([int(r["state"]) for r in trace[8:13]], [1, 2, 3, 4, 5])
        self.assertEqual(trace[10]["path_parents"], "1 1")

    def test_frozen_image(self):
        with tempfile.TemporaryDirectory() as folder:
            video = Path(folder) / "still.avi"
            reader = cv.VideoCapture(str(SAMPLE))
            ok, frame = reader.read()
            reader.release()
            self.assertTrue(ok)
            writer = cv.VideoWriter(str(video), cv.VideoWriter_fourcc(*"FFV1"), 25, (640, 360))
            self.assertTrue(writer.isOpened())
            try:
                for _ in range(12):
                    writer.write(frame)
            finally:
                writer.release()
            trace = self.analyze(video, Path(folder) / "run")
        self.assertEqual(len(trace), 12)
        self.assertTrue(all(row["alarm"] == row["notify"] == "0" for row in trace))


if __name__ == "__main__":
    unittest.main()
