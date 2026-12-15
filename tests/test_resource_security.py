import unittest
import json
from sde.environment import Laboratory
from sde.discovery import World
from sde.physical import PhysicalWorld
from sde.hypothesis import AdaptiveHypothesisEngine
from sde.noise_verification import NoiseAwareVerificationEngine

class ResourceSecurityTests(unittest.TestCase):
    def test_invalid_budgets(self):
        for factory in (Laboratory, World, lambda **kw: PhysicalWorld('mechanics', **kw)):
            for budget in (0, -1, 1.5, True, 1025):
                with self.subTest(factory=factory, budget=budget):
                    with self.assertRaises(ValueError):
                        factory(seed=1, budget=budget)

    def test_maximum_budget(self):
        self.assertEqual(Laboratory(budget=1024).remaining, 1024)
        self.assertEqual(World(1, budget=1024).remaining, 1024)
        self.assertEqual(PhysicalWorld('mechanics', 1, budget=1024).state()['remaining'], 1024)

    def test_oversized_expression(self):
        engine = AdaptiveHypothesisEngine()
        result = engine.propose('1' + ' '*300, [{'x': 1}])
        self.assertEqual(result['status'], 'invalid_expression')
        self.assertEqual(engine.remaining, 4)

    def test_tiny_measurement(self):
        result = NoiseAwareVerificationEngine().verify('mechanics', 2, [{'inputs':[10], 'output':5e-324}]*3, 0)
        self.assertEqual(result['status'], 'rejected')
        json.dumps(result, allow_nan=False)

    def test_large_finite_residual(self):
        result = NoiseAwareVerificationEngine().verify('mechanics', 2, [{'inputs':[10], 'output':1e-200}]*3, 0)
        self.assertEqual(result['status'], 'inconsistent')
        json.dumps(result, allow_nan=False)

    def test_tiny_noise(self):
        result = NoiseAwareVerificationEngine().verify('mechanics', 2, [{'inputs':[10], 'output':1}]*3, 5e-324)
        self.assertEqual(result['status'], 'rejected')
        json.dumps(result, allow_nan=False)
