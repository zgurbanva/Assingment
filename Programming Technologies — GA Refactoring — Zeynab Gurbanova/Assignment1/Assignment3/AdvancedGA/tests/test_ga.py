import unittest
import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../src')))

from fitness import FitnessEvaluator
from mutation import MutationStrategy
from crossover import CrossoverStrategy

class TestAdvancedGA(unittest.TestCase):
    def test_fitness(self):
        evaluator = FitnessEvaluator("HELLO")
        self.assertEqual(evaluator.evaluate_single("HELLO"), 5)
        self.assertEqual(evaluator.evaluate_single("HELXX"), 3)

    def test_mutation(self):
        mutator = MutationStrategy(charset="A")
        res = mutator.mutate("ZZZ", 1.0)
        self.assertEqual(res, "AAA")

    def test_crossover(self):
        cross = CrossoverStrategy(method="single")
        p1, p2 = "AAAA", "BBBB"
        child = cross.crossover(p1, p2)
        self.assertEqual(len(child), 4)

if __name__ == '__main__':
    unittest.main()
