"""核对演练输入的交换格式、张量关系和访问方式。"""
import unittest

import numpy as np
from inspect_materials import read_materials


class MaterialTests(unittest.TestCase):
    def setUp(self):
        self.data, self.arrays = read_materials()

    def test_arrays_are_read_only_mapped(self):
        self.assertTrue(self.arrays)
        self.assertTrue(all(isinstance(array, np.memmap) and not array.flags.writeable
                            for array in self.arrays.values()))

    def test_related_observations_are_present(self):
        rows = self.arrays['edge_ids']
        self.assertEqual(rows[0].tolist(), rows[4].tolist())
        self.assertEqual(rows[0,:2].tolist(), rows[1,:2].tolist())
        self.assertNotEqual(rows[0,2], rows[1,2])
        self.assertNotEqual(self.arrays['coeff'][0], self.arrays['coeff_revised'][0])
        self.assertNotEqual(self.data['owner_maps']['r0']['east'], self.data['owner_maps']['r1']['east'])
        self.assertEqual(self.data['batches'][2]['partitions']['east']['rows'], [])
        for batch in self.data['batches']:
            for part in batch['partitions'].values():
                decoded = [[part['local_nodes'][src], part['local_nodes'][dst], edge_id]
                           for src, dst, edge_id in part['local_edges']]
                self.assertEqual(decoded, rows[part['rows']].tolist())
        self.assertGreater(self.arrays['large_x'].nbytes, self.data['profiles']['large']['budget'])

