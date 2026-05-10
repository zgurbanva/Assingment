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
