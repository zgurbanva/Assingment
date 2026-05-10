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
