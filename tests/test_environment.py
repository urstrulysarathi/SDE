import unittest
from sde import Laboratory

class LaboratoryTests(unittest.TestCase):
    def test_reproducibility(self):
        a, b = Laboratory(42, noise=.1), Laboratory(42, noise=.1)
        self.assertEqual([a.experiment(x) for x in range(5)], [b.experiment(x) for x in range(5)])
    def test_budget(self):
        lab = Laboratory(budget=1)
        lab.experiment(1)
        with self.assertRaises(RuntimeError): lab.experiment(2)
    def test_invalid_input(self):
        lab = Laboratory()
        with self.assertRaises(ValueError): lab.experiment(float('nan'))
        self.assertEqual(lab.remaining, 10)
    def test_discovery(self):
        lab = Laboratory()
        c = lab.experiment(0)
        p, m = lab.experiment(1), lab.experiment(-1)
        a, b = (p+m)/2-c, (p-m)/2
        self.assertAlmostEqual(lab.verify(lambda x:a*x*x+b*x+c), 0)
    def test_history(self):
        lab = Laboratory()
        y = lab.experiment(2)
        self.assertEqual(lab.history, ((2., y),))
