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
    print(f"\nTime Elapsed: {time.time() - start_time:.2f}s")

if __name__ == '__main__':
    import random
    random.seed()
    main()
