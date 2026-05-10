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
