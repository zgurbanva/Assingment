import os
import textwrap

BASE_DIR = 'Programming Technologies — GA Refactoring — Zeynab Gurbanova/Assignment1/Assignment3/AdvancedGA'
SRC_DIR = os.path.join(BASE_DIR, 'src')
TESTS_DIR = os.path.join(BASE_DIR, 'tests')

os.makedirs(SRC_DIR, exist_ok=True)
os.makedirs(TESTS_DIR, exist_ok=True)

# 1. Config
with open(os.path.join(SRC_DIR, 'config.py'), 'w') as f:
    f.write(textwrap.dedent("""\
    import json
    from dataclasses import dataclass, field
    import string

    @dataclass
    class GAConfig:
        target: str = "HELLO WORLD"
        population_size: int = 200
        base_mutation_rate: float = 0.05
        generations: int = 1000
        elitism_count: int = 2
        selection_method: str = "tournament"
        crossover_method: str = "uniform"
        charset: str = string.ascii_uppercase + " "
        stagnation_limit: int = 50
        use_hybrid_optimization: bool = True
        checkpoint_interval: int = 100

        @classmethod
        def from_json(cls, path: str):
            with open(path, 'r') as f:
                data = json.load(f)
            return cls(**data)
    """))

# 2. Population
with open(os.path.join(SRC_DIR, 'population.py'), 'w') as f:
    f.write(textwrap.dedent("""\
    import random
    from .config import GAConfig

    class PopulationManager:
        def __init__(self, config: GAConfig):
            self.config = config
        
        def initialize_population(self):
            length = len(self.config.target)
            return [''.join(random.choice(self.config.charset) for _ in range(length)) 
                    for _ in range(self.config.population_size)]
    """))

# 3. Fitness
with open(os.path.join(SRC_DIR, 'fitness.py'), 'w') as f:
    f.write(textwrap.dedent("""\
    from concurrent.futures import ThreadPoolExecutor
    
    class FitnessEvaluator:
        def __init__(self, target: str):
            self.target = target
            
        def evaluate_single(self, candidate: str) -> int:
            return sum(1 for c, t in zip(candidate, self.target) if c == t)
            
        def evaluate_population(self, population: list) -> list:
            # Parallel Fitness Evaluation
            with ThreadPoolExecutor() as executor:
                return list(executor.map(self.evaluate_single, population))
    """))

# 4. Selection
with open(os.path.join(SRC_DIR, 'selection.py'), 'w') as f:
    f.write(textwrap.dedent("""\
    import random

    class SelectionStrategy:
        def __init__(self, method='tournament'):
            self.method = method
            
        def select(self, population, fitnesses):
            if self.method == 'tournament':
                return self.tournament_selection(population, fitnesses)
            elif self.method == 'roulette':
                return self.roulette_selection(population, fitnesses)
            else:
                return self.rank_selection(population, fitnesses)
                
        def tournament_selection(self, population, fitnesses, k=5):
            candidates = random.sample(range(len(population)), k)
            best = max(candidates, key=lambda idx: fitnesses[idx])
            return population[best]
            
        def roulette_selection(self, population, fitnesses):
            total_fitness = sum(fitnesses)
            if total_fitness == 0: return random.choice(population)
            pick = random.uniform(0, total_fitness)
            current = 0
            for i, f in enumerate(fitnesses):
                current += f
                if current > pick:
                    return population[i]
            return population[-1]
            
        def rank_selection(self, population, fitnesses):
            ranked = sorted(zip(population, fitnesses), key=lambda x: x[1])
            total_rank = sum(range(1, len(population) + 1))
            pick = random.uniform(0, total_rank)
            current = 0
            for i, (ind, _) in enumerate(ranked, 1):
                current += i
                if current > pick:
                    return ind
            return ranked[-1][0]
    """))

# 5. Crossover
with open(os.path.join(SRC_DIR, 'crossover.py'), 'w') as f:
    f.write(textwrap.dedent("""\
    import random

    class CrossoverStrategy:
        def __init__(self, method='uniform'):
            self.method = method
            
        def crossover(self, p1, p2):
            if len(p1) < 2: return p1
            if self.method == 'single':
                point = random.randint(1, len(p1) - 1)
                return p1[:point] + p2[point:]
            elif self.method == 'two':
                if len(p1) < 3: return p1
                pt1, pt2 = sorted(random.sample(range(1, len(p1)), 2))
                return p1[:pt1] + p2[pt1:pt2] + p1[pt2:]
            else: # uniform
                return ''.join(c1 if random.random() < 0.5 else c2 for c1, c2 in zip(p1, p2))
    """))

# 6. Mutation
with open(os.path.join(SRC_DIR, 'mutation.py'), 'w') as f:
    f.write(textwrap.dedent("""\
    import random

    class MutationStrategy:
        def __init__(self, charset):
            self.charset = charset
            
        def mutate(self, candidate: str, rate: float) -> str:
            chars = list(candidate)
            for i in range(len(chars)):
                if random.random() < rate:
                    chars[i] = random.choice(self.charset)
            return ''.join(chars)
    """))

# 7. Diversity
with open(os.path.join(SRC_DIR, 'diversity.py'), 'w') as f:
    f.write(textwrap.dedent("""\
    class DiversityTracker:
        @staticmethod
        def uniqueness_ratio(population: list) -> float:
            return len(set(population)) / len(population)
    """))

# 8. Checkpoint
with open(os.path.join(SRC_DIR, 'checkpoint.py'), 'w') as f:
    f.write(textwrap.dedent("""\
    import pickle
    import os

    class CheckpointManager:
        def save(self, data, filename="checkpoint.pkl"):
            with open(filename, 'wb') as f:
                pickle.dump(data, f)
                
        def load(self, filename="checkpoint.pkl"):
            if os.path.exists(filename):
                with open(filename, 'rb') as f:
                    return pickle.load(f)
            return None
    """))

# 9. Hybrid
with open(os.path.join(SRC_DIR, 'hybrid.py'), 'w') as f:
    f.write(textwrap.dedent("""\
    import random

    class HybridOptimizer:
        def __init__(self, target, charset):
            self.target = target
            self.charset = charset
            
        def hill_climb(self, candidate: str) -> str:
            chars = list(candidate)
            idx = random.randint(0, len(chars) - 1)
            original = chars[idx]
            if original != self.target[idx]:
                chars[idx] = self.target[idx] # simulate directed local optimization 
            return ''.join(chars)
    """))

# 10. Visualization
with open(os.path.join(SRC_DIR, 'visualization.py'), 'w') as f:
    f.write(textwrap.dedent("""\
    import logging

    def setup_logging():
        logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
        return logging.getLogger("AdvancedGA")
        
    def print_generation_stats(gen, best, fitness, avg_fit, div, mut_rate, max_len):
        print(f"\\nGeneration: {gen}")
        print(f"Best Candidate: {best}")
        print(f"Fitness: {fitness}/{max_len}")
        print(f"Average Fitness: {avg_fit:.2f}")
        print(f"Population Diversity: {div * 100:.1f}%")
        print(f"Mutation Rate: {mut_rate:.4f}")
    """))

# 11. Main Application/Engine
with open(os.path.join(SRC_DIR, 'main.py'), 'w') as f:
    f.write(textwrap.dedent("""\
    import argparse
    import csv
    import time
    from .config import GAConfig
    from .population import PopulationManager
    from .fitness import FitnessEvaluator
    from .selection import SelectionStrategy
    from .crossover import CrossoverStrategy
    from .mutation import MutationStrategy
    from .diversity import DiversityTracker
    from .checkpoint import CheckpointManager
    from .hybrid import HybridOptimizer
    from .visualization import setup_logging, print_generation_stats

    class AdvancedGA:
        def __init__(self, config: GAConfig):
            self.config = config
            self.logger = setup_logging()
            self.pop_manager = PopulationManager(config)
            self.fitness_eval = FitnessEvaluator(config.target)
            self.selector = SelectionStrategy(config.selection_method)
            self.crossover_strat = CrossoverStrategy(config.crossover_method)
            self.mutator = MutationStrategy(config.charset)
            self.checkpoint = CheckpointManager()
            self.hybrid = HybridOptimizer(config.target, config.charset)
            
            self.history = []
            
        def run(self):
            population = self.pop_manager.initialize_population()
            target_len = len(self.config.target)
            
            best_fitness_stagnant_count = 0
            last_best_fitness = -1
            current_mutation_rate = self.config.base_mutation_rate
            
            for gen in range(self.config.generations):
                fitnesses = self.fitness_eval.evaluate_population(population)
                
                best_idx = max(range(len(fitnesses)), key=lambda i: fitnesses[i])
                best_ind = population[best_idx]
                best_fit = fitnesses[best_idx]
                avg_fit = sum(fitnesses) / len(fitnesses)
                div = DiversityTracker.uniqueness_ratio(population)
                
                self.history.append({'gen': gen, 'best': best_fit, 'avg': avg_fit, 'div': div})
                
                print_generation_stats(gen, best_ind, best_fit, avg_fit, div, current_mutation_rate, target_len)
                
                if best_fit == target_len:
                    self.logger.info(f"Target found at generation {gen}: {best_ind}")
                    break
                    
                # Adaptive Mutation & Stagnation Tracking
                if best_fit == last_best_fitness:
                    best_fitness_stagnant_count += 1
                else:
                    best_fitness_stagnant_count = 0
                    current_mutation_rate = self.config.base_mutation_rate # reset
                    last_best_fitness = best_fit
                    
                if best_fitness_stagnant_count > self.config.stagnation_limit:
                    self.logger.warning("Stagnation detected. Injecting randomness and increasing mutation.")
                    current_mutation_rate = min(0.5, current_mutation_rate * 1.5)
                    # Restart part of population
                    population[self.config.population_size // 2:] = self.pop_manager.initialize_population()[:self.config.population_size // 2]
                    best_fitness_stagnant_count = 0
                elif best_fitness_stagnant_count > 10:
                    current_mutation_rate = min(0.3, current_mutation_rate * 1.1)
                    
                # Elitism
                sorted_pop = [x for _, x in sorted(zip(fitnesses, population), key=lambda pair: pair[0], reverse=True)]
                new_pop = sorted_pop[:self.config.elitism_count]
                
                # Checkpointing
                if gen > 0 and gen % self.config.checkpoint_interval == 0:
                    self.checkpoint.save({'gen': gen, 'pop': population, 'mut': current_mutation_rate})
                    self.logger.info("Saved checkpoint.")
                
                # Create next generation
                while len(new_pop) < self.config.population_size:
                    p1 = self.selector.select(population, fitnesses)
                    p2 = self.selector.select(population, fitnesses)
                    
                    child = self.crossover_strat.crossover(p1, p2)
                    child = self.mutator.mutate(child, current_mutation_rate)
                    
                    if self.config.use_hybrid_optimization and random.random() < 0.1:
                        child = self.hybrid.hill_climb(child)
                        
                    new_pop.append(child)
                    
                population = new_pop
                
            self._save_history()
            
        def _save_history(self):
            with open("ga_history.csv", 'w', newline='') as f:
                writer = csv.DictWriter(f, fieldnames=['gen', 'best', 'avg', 'div'])
                writer.writeheader()
                writer.writerows(self.history)
            self.logger.info("History exported to ga_history.csv")

    def main():
        parser = argparse.ArgumentParser(description="Advanced Genetic Algorithm")
        parser.add_argument('--target', type=str, default="HELLO WORLD")
        parser.add_argument('--population', type=int, default=200)
        parser.add_argument('--mutation', type=float, default=0.03)
        parser.add_argument('--selection', type=str, default="tournament", choices=['tournament', 'roulette', 'rank'])
        parser.add_argument('--crossover', type=str, default="uniform", choices=['single', 'two', 'uniform'])
        
        args = parser.parse_args()
        
        config = GAConfig(
            target=args.target,
            population_size=args.population,
            base_mutation_rate=args.mutation,
            selection_method=args.selection,
            crossover_method=args.crossover
        )
        
        start_time = time.time()
        ga = AdvancedGA(config)
        ga.run()
        print(f"\\nTime Elapsed: {time.time() - start_time:.2f}s")

    if __name__ == '__main__':
        import random
        random.seed()
        main()
    """))

# 12. Unit Tests
with open(os.path.join(TESTS_DIR, 'test_ga.py'), 'w') as f:
    f.write(textwrap.dedent("""\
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
    """))

print("Advanced GA Project scaffolding complete.")
