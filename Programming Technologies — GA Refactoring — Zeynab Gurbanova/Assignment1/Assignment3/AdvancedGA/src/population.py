import random
from .config import GAConfig

class PopulationManager:
    def __init__(self, config: GAConfig):
        self.config = config

    def initialize_population(self):
        length = len(self.config.target)
        return [''.join(random.choice(self.config.charset) for _ in range(length)) 
                for _ in range(self.config.population_size)]
