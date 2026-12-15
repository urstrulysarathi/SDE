"""A reproducible, budget-limited mathematical discovery laboratory."""
import math
import random

class Laboratory:
    def __init__(self, seed=0, budget=10, noise=0.0):
        if type(budget) is not int or not 1 <= budget <= 1024 or noise < 0 or not math.isfinite(noise):
            raise ValueError('Invalid budget or noise')
        rng = random.Random(seed)
        self._coefficients = (rng.randint(1, 5), rng.randint(-5, 5), rng.randint(-5, 5))
        self._noise_rng = random.Random(seed + 1)
        self._noise = noise
        self._remaining = budget
        self._history = []

    @property
    def remaining(self):
        return self._remaining

    @property
    def history(self):
        return tuple(self._history)

    def _truth(self, x):
        a, b, c = self._coefficients
        return a*x*x + b*x + c

    def experiment(self, x):
        x = float(x)
        if not math.isfinite(x) or not -10 <= x <= 10:
            raise ValueError('Input must be between -10 and 10')
        if self._remaining == 0:
            raise RuntimeError('Experiment budget exhausted')
        y = self._truth(x) + self._noise_rng.gauss(0, self._noise)
        self._remaining -= 1
        self._history.append((x, y))
        return y

    def verify(self, hypothesis):
        """Evaluator-only: measure prediction RMSE on fixed held-out inputs."""
        points = (-9.5, -4.25, 0.75, 3.5, 8.25)
        errors = [(float(hypothesis(x)) - self._truth(x))**2 for x in points]
        return math.sqrt(sum(errors)/len(errors))
