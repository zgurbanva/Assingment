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
