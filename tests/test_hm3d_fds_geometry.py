import unittest

import numpy as np

from utils.fire_world.fds_geometry import (
    _raster_batch, box_xb, fixture_and_probes, obstruction_boxes, world_to_fds,
)


class RegisteredGeometryTest(unittest.TestCase):
    def test_handedness_and_cell_center(self):
        origin = np.array([-2., 4., .125])
        shape = (11, 12, 13)
        dx = .25
        transform = world_to_fds(origin + np.eye(3), origin, shape, dx) - world_to_fds(origin, origin, shape, dx)
        self.assertAlmostEqual(np.linalg.det(transform), 1.)
        w = (3, 5, 2)
        f = world_to_fds(origin + (np.array(w) + .5)*dx, origin, shape, dx)
        np.testing.assert_allclose(f, (np.array([3, 10, 5]) + .5) * dx)
        xb = box_xb(w, np.array(w)+1, shape, dx)
        np.testing.assert_allclose(.5*(xb[::2] + xb[1::2]), f)

    def test_triangle_not_bounding_box_or_just_vertices(self):
        mask = np.zeros((7,5,7),bool)
        tri = [[[.1,1.5,.1],[6.7,1.5,.1],[.1,1.5,6.7]]]
        _raster_batch(np.array(tri), mask)
        self.assertTrue(mask[2,1,2])  # Interior (far from the three vertices).
        self.assertFalse(mask[5,1,5])  # Within AABB but outside diagonal edge.
        self.assertFalse(mask[:,0].any() or mask[:,2:].any())
        # Room-crop clipping must not wrap negative indices.
        mask[:] = False
        _raster_batch(np.array(tri)-[4,0,4], mask)
        self.assertFalse(mask.any())

    def test_boxes_reproduce_scan_without_overlap(self):
        src = np.random.default_rng(8101).random((17,9,10)) > .72
        counts = np.zeros(src.shape, int)
        for lo,hi in obstruction_boxes(src):
            counts[tuple(slice(a,b) for a,b in zip(lo,hi))] += 1
        np.testing.assert_array_equal(counts, src.astype(int))

    def test_standard_fixture_and_axis_aligned_beam(self):
        shell = np.zeros((22,14,23),bool)
        shell[:,1,:] = True
        shell[2:5,2:7,10:13] = True
        (x,y,z), start,end = fixture_and_probes(shell,.25)
        self.assertTrue(shell[x:x+2,y-1,z:z+2].all())
        self.assertFalse(shell[x:x+2,y:y+2,z:z+2].any())
        diff = np.array(end)-start
        self.assertEqual(np.count_nonzero(diff), 1)
        for s in range(int(np.abs(diff).sum()+1)):
            idx = np.array(start) + s*np.sign(diff)
            self.assertFalse(shell[tuple(idx)])


if __name__ == "__main__":
    unittest.main()
