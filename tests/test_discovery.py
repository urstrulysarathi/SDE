import unittest, tempfile, json, os
from sde.discovery import *
class DiscoveryTests(unittest.TestCase):
    def test_families(self):
        for f in FAMILIES:
            for seed in range(10):
                self.assertTrue(run_episode(World(seed,family=f))['result']['success'],(f,seed))
    def test_reproducible(self): self.assertEqual(run_episode(World(5,noise=.1)),run_episode(World(5,noise=.1)))
    def test_state(self): self.assertEqual(set(World(1).state()),{'domain','families','remaining','noise','observations'})
    def test_budget(self):
        w=World(1,budget=1); w.observe(0)
        with self.assertRaises(RuntimeError): w.observe(0)
    def test_invalid(self):
        w=World(1)
        for x in [float('nan'),float('inf'),3]:
            with self.assertRaises(ValueError): w.observe(x)
        self.assertEqual(w.remaining,12)
    def test_single_submission(self):
        w=World(1); w.submit(Hypothesis('linear',(0,0)))
        with self.assertRaises(RuntimeError): w.submit(Hypothesis('linear',(0,0)))
        with self.assertRaises(RuntimeError): w.observe(0)
    def test_wrong_hypothesis(self): self.assertFalse(World(1,family='quadratic').submit(Hypothesis('linear',(0,0)))['success'])
    def test_bad_hypothesis(self):
        for c in [(float('nan'),0),(0,), (1e8,0)]:
            with self.assertRaises(ValueError): World(1).submit(Hypothesis('linear',c))
    def test_export(self):
        with tempfile.TemporaryDirectory() as d:
            path=os.path.join(d,'data.jsonl'); export_jsonl([run_episode(World(2))],path)
            with open(path) as f: self.assertEqual(json.loads(f.readline())['schema_version'],1)
    def test_invalid_action(self):
        with self.assertRaises(ValueError): run_episode(World(1),lambda s:{'cheat':1})
