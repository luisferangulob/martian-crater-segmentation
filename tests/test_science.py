import json
from math import pi
from pathlib import Path
import tempfile
import unittest

import numpy as np
from pyogrio.raw import read
from pyproj import CRS
from shapely import from_wkb

from martian_craters.evaluation import (Instance, catalog_match, deduplicate_october, diameter_recall,
                                       mask_average_precision, overlap, shifted_overlap)
from martian_craters.export import write_mask_geopackage
from martian_craters.geometry import (CTX_RADIUS_M, Grid, equivalent_diameter, mars_eqc,
                                     november_surface_area, rasterize_footprint, validity_mask,
                                     window_starts)


class ScientificChecks(unittest.TestCase):
    def setUp(self):
        fixture_path = Path(__file__).resolve().parents[1] / "fixtures/native_footprint.json"
        self.fixture = json.loads(fixture_path.read_text())
        self.grid = Grid(**self.fixture["grid"])

    def footprint(self):
        return rasterize_footprint(self.fixture["polygon"], self.fixture["shape"], self.grid)

    def test_coordinate_transform_and_latitude_type(self):
        x, y = mars_eqc(90, -45, latitude_type="planetocentric")
        self.assertAlmostEqual(x, CTX_RADIUS_M * pi / 2)
        self.assertAlmostEqual(y, -CTX_RADIUS_M * pi / 4)
        self.assertGreater(mars_eqc(90, -45, latitude_type="planetographic")[1], y)
        with self.assertRaises(ValueError):
            mars_eqc(90, -45, latitude_type="unknown")

    def test_pixel_edges_centers_and_inverse(self):
        self.assertEqual(self.grid.xy(2, 1, center=False), (110, 195))
        self.assertEqual(self.grid.xy(2, 1, center=True), (112.5, 192.5))
        self.assertEqual(self.grid.pixel(112.5, 192.5, center=True), (2, 1))

    def test_edge_anchored_windows(self):
        self.assertEqual(window_starts(2048, 640, 480), [0, 480, 960, 1408])
        self.assertEqual(window_starts(640, 640, 480), [0])

    def test_center_rasterization_and_hole(self):
        expected = np.zeros((6, 6), bool)
        expected[1:4, 1:4] = True
        expected[2, 2] = False
        np.testing.assert_array_equal(self.footprint(), expected)

    def test_excluded_and_nonowned_pixels(self):
        base = np.ones((6, 6), bool)
        owned = base.copy()
        owned[:, 3:] = False
        excluded = np.zeros_like(base)
        excluded[1, 1] = True
        self.assertEqual((self.footprint() & validity_mask(base, base, owned, excluded)).sum(), 4)
        with self.assertRaises(ValueError):
            validity_mask(base, base[:, :3], owned, excluded)

    def test_geographic_iou(self):
        a = Instance(np.ones((3, 3)), 0, 0)
        b = Instance(np.ones((3, 3)), 1, 0)
        self.assertEqual(overlap(a, b), (0.5, 2 / 3))
        self.assertEqual(overlap(a, b.translated(30, 30)), (0, 0))

    def test_one_to_one_matching_ap_and_size_bins(self):
        ious = [[0.8, 0], [0.9, 0], [0, 0.6]]
        pairs, hits = catalog_match(ious, [0.9, 0.8, 0.7])
        self.assertEqual(pairs, [(0, 0), (2, 1)])
        self.assertEqual(hits.tolist(), [True, False, True])
        self.assertAlmostEqual(mask_average_precision(ious, [0.9, 0.8, 0.7]), (51 + 50 * 2 / 3) / 101)
        self.assertEqual(list(diameter_recall([100, 149, 150], [1], [100, 150, 200, 250])),
                         [(100, 150, 2, 1, 0.5), (150, 200, 1, 0, 0), (200, 250, 0, 0, None)])

    def test_dedup_prefers_complete_observation(self):
        full = Instance(np.ones((4, 4)), 2, 2, score=0.6)
        crop = Instance(np.ones((2, 2)), 3, 3, score=0.98, clipped=True)
        other = full.translated(15, 0)
        kept = deduplicate_october([crop, other, full])
        self.assertEqual(len(kept), 2)
        self.assertIs(kept[0], full)

    def test_distinguish_window_and_world_stability(self):
        p = Instance(np.ones((3, 3)), 10, 10)
        self.assertEqual(shifted_overlap(p, p, first_origin=(0, 0), second_origin=(8, 0)),
                         {"window_iou": 1, "geographic_iou": 0})
        self.assertEqual(shifted_overlap(p, p.translated(-8, 0), first_origin=(0, 0), second_origin=(8, 0)),
                         {"window_iou": 0, "geographic_iou": 1})

    def test_diameter_units(self):
        self.assertAlmostEqual(equivalent_diameter(pi * 25), 10)
        grid = Grid(0, -CTX_RADIUS_M * pi / 3, 5)
        mask = self.footprint()
        projected = mask.sum() * grid.pixel_m**2
        self.assertTrue(0.49 < november_surface_area(mask, grid) / projected < 0.52)

    def test_geopackage_round_trip_uses_edges_and_mars_crs(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "synthetic.gpkg"
            write_mask_geopackage(path, self.footprint(), self.grid)
            metadata, _, geometry, fields = read(path, layer="footprint")
            polygon = from_wkb(geometry[0])
            self.assertEqual(polygon.bounds, (105, 180, 120, 195))
            self.assertEqual(polygon.area, 200)
            self.assertEqual(fields[0][0], 200)
            self.assertAlmostEqual(CRS.from_user_input(metadata["crs"]).ellipsoid.semi_major_metre,
                                   CTX_RADIUS_M)
            with self.assertRaises(FileExistsError):
                write_mask_geopackage(path, self.footprint(), self.grid)
