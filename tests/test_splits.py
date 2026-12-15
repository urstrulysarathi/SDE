import unittest
from sde.splits import disjoint_splits,law_key
class SplitTests(unittest.TestCase):
    def test_disjoint(self):
        groups=disjoint_splits(300)
        keys=[law_key(s) for v in groups.values() for s in v]
        self.assertEqual(len(keys),900)
        self.assertEqual(len(set(keys)),900)
    def test_reproducible(self):
        self.assertEqual(disjoint_splits(20),disjoint_splits(20))
    def test_invalid(self):
        for n in (-1,301,True,1.5):
            with self.assertRaises(ValueError): disjoint_splits(n)
