"""Validate the single-variable boundary, including the unknown-only case."""
import unittest

import numpy as np
from PIL import Image

from utils.semantic_ablation import PALETTE
from utils.semantic_text_ablation import add_labels, plan_labels


class SemanticTextTests(unittest.TestCase):
    def test_text_is_additive_and_never_changes_input_or_reserved_marks(self):
        semantic = np.broadcast_to(PALETTE[0], (100, 100, 3)).copy()
        semantic[30:60, 30:60] = PALETTE[1]
        original = semantic.copy()
        meta = {'crop': [0, 100, 0, 100], 'frontiers': [{'cell': [80, 80]}],
                'agent_cells': [[10, 10], [12, 12]]}
        plan = plan_labels(semantic, meta)
        self.assertEqual([x['category'] for x in plan['labels']], ['chair'])
        a = Image.new('RGB', (720, 540), (95, 110, 130))
        before = np.array(a)
        b, mask = add_labels(a, plan)
        self.assertTrue(mask.any())
        np.testing.assert_array_equal(np.array(b)[~mask], before[~mask])
        np.testing.assert_array_equal(np.array(a), before)
        np.testing.assert_array_equal(semantic, original)
        self.assertFalse(mask[:40].any())
        self.assertFalse(mask[:, 490:].any())

    def test_unknown_and_tiny_regions_do_not_get_invented_categories(self):
        semantic = np.broadcast_to(PALETTE[0], (100, 100, 3)).copy()
        semantic[40:42, 40:42] = PALETTE[1]
        meta = {'crop': [0, 100, 0, 100], 'frontiers': [], 'agent_cells': []}
        plan = plan_labels(semantic, meta)
        self.assertEqual(plan['labels'], [])
        a = Image.new('RGB', (720, 540), 'gray')
        b, mask = add_labels(a, plan)
        self.assertFalse(mask.any())
        np.testing.assert_array_equal(a, b)


if __name__ == '__main__':
    unittest.main()
