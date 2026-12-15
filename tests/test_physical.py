import unittest, math
from sde.physical import DOMAINS, PhysicalWorld, run_physical
class PhysicalTests(unittest.TestCase):
    def test_mechanics(self): self.assertEqual(DOMAINS['mechanics'].formula((10,),2),5)
    def test_thermal(self): self.assertEqual(DOMAINS['thermodynamics'].formula((1000,2),500),1)
    def test_orbit(self): self.assertAlmostEqual(DOMAINS['orbital'].formula((1e7,),4e14),2*math.pi*math.sqrt(1e21/4e14))
    def test_kinetics(self): self.assertAlmostEqual(DOMAINS['kinetics'].formula((10,2),.1),2/math.e)
    def test_recovery(self):
        for d in DOMAINS:
            for seed in range(10): self.assertTrue(run_physical(PhysicalWorld(d,seed))['result']['success'])
    def test_reproducibility(self): self.assertEqual(run_physical(PhysicalWorld('kinetics',3,noise=.1)),run_physical(PhysicalWorld('kinetics',3,noise=.1)))
    def test_budget(self):
        w=PhysicalWorld('mechanics',1,budget=1); w.observe([5]); self.assertRaises(RuntimeError,w.observe,[5])
    def test_invalid(self):
        w=PhysicalWorld('mechanics',1); self.assertRaises(ValueError,w.observe,[float('nan')]); self.assertRaises(ValueError,w.observe,[0]); self.assertEqual(w.state()['remaining'],12)
    def test_submission(self):
        w=PhysicalWorld('mechanics',1); self.assertRaises(ValueError,w.submit,float('nan')); w.submit(2); self.assertRaises(RuntimeError,w.submit,2); self.assertRaises(RuntimeError,w.observe,[5])
    def test_state(self): self.assertNotIn('_parameter',PhysicalWorld('mechanics',1).state())
