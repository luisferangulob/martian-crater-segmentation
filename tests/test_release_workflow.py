import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np
from rasterio.io import MemoryFile
from rasterio.transform import from_origin

from martian_craters.analysis import overlap_ecdf, residual_rows, score_table
from martian_craters.ctx import native_crop
from martian_craters.geometry import CTX_CRS
from martian_craters.evaluation import Instance, repeatability_pairs


class ReleaseWorkflowTests(unittest.TestCase):
    def test_georeferenced_native_crop_preserves_data_mask_and_edges(self):
        array = np.arange(20, dtype=np.uint8).reshape((4, 5))
        with MemoryFile() as memory:
            with memory.open(driver="GTiff", width=5, height=4, count=1, dtype="uint8",
                             transform=from_origin(100, 200, 5, 5), crs=CTX_CRS, nodata=7) as writer:
                writer.write(array, 1)
            with memory.open() as source:
                image, valid, grid = native_crop(source, col=1, row=1, width=3, height=2)
                np.testing.assert_array_equal(image, array[1:3, 1:4])
                self.assertFalse(valid[0, 1])
                self.assertEqual(grid.xy(0, 0, center=False), (105, 195))
                self.assertEqual(grid.xy(0, 0, center=True), (107.5, 192.5))
                with self.assertRaises(ValueError):
                    native_crop(source, col=4, row=1, width=2, height=2)
                with self.assertRaises(ValueError):
                    native_crop(source, col=1.5, row=1, width=2, height=2)

    def test_score_ties_and_score_floor(self):
        result = score_table([[.9, 0], [.85, 0], [0, .9]],
                             [.5, .5, .20], minimum_score=.25)
        self.assertEqual(len(result["curve"]), 1)
        self.assertEqual(result["curve"][0]["precision"], .5)
        self.assertEqual(result["curve"][0]["recall"], .5)
        self.assertIsNone(result["predictions"][1]["assigned_iou"])
        self.assertEqual(residual_rows([20], [18])[0]["relative"], -.1)
        self.assertEqual(overlap_ecdf([0, .5, .5])[1]["cumulative_fraction"], 1)

    def test_window_pairing_recovers_translation_and_is_one_to_one(self):
        p = Instance(np.ones((3, 3), dtype=bool), 2, 4)
        result = repeatability_pairs([p, p], [p], origins=((0, 0), (160, 96)))
        self.assertEqual(result["window"],
                         [{"first": 0, "second": 0, "iou": 1, "displacement_px": [160, 96]}])
        self.assertEqual(result["geographic"], [])

    def test_synthetic_cli_and_receipt(self):
        root = Path(__file__).resolve().parents[1]
        fixture = root / "fixtures" / "synthetic_statistics.json"
        with tempfile.TemporaryDirectory() as temp:
            out = Path(temp) / "stats"
            command = [sys.executable, str(root / "scripts" / "analyze.py"), str(fixture), str(out)]
            subprocess.run(command, check=True, cwd=root)
            subprocess.run([sys.executable, str(root / "scripts" / "validate_analysis.py"),
                            str(out), str(fixture)], check=True, cwd=root)
            values = json.loads((out / "metrics.json").read_text())
            self.assertEqual(values["catalog_objects"], 3)
            self.assertEqual(values["precision"], .5)
            self.assertAlmostEqual(values["recall"], 2/3)
