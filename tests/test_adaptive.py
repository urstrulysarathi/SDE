import unittest
from sde.discovery import World,run_episode,FAMILIES
from sde.adaptive import adaptive,assess
class AdaptiveTests(unittest.TestCase):
    def test_clean_families(self):
        for f in FAMILIES:
            r=run_episode(World(42,family=f),adaptive)
            self.assertTrue(r['result']['success'],f)
    def test_budget(self):
        for b in range(1,13):
            self.assertLessEqual(run_episode(World(7,budget=b),adaptive)['result']['experiments'],b)
    def test_reproducible(self):
        self.assertEqual(run_episode(World(9,noise=.1),adaptive),run_episode(World(9,noise=.1),adaptive))
    def test_weights(self):
        w=World(5,noise=.1)
        for x in [-2,-1,0,1,2]: w.observe(x)
        self.assertAlmostEqual(sum(m['weight'] for m in assess(w.state())),1)
    def test_falsification(self):
        w=World(5,family='cubic')
        for x in [-2,-1,0,1,2]: w.observe(x)
        self.assertTrue(next(m for m in assess(w.state()) if m['hypothesis'].family=='linear')['inconsistent'])
    def test_adapts(self):
        actions=set()
        for f in FAMILIES:
            w=World(5,noise=.1,family=f)
            for x in [-2,2,0,-1,1]: w.observe(x)
            actions.add(adaptive(w.state())['experiment'])
        self.assertGreater(len(actions),1)
