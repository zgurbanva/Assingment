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
