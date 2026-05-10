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
