# Assignment 3: Genetic Algorithms for String Matching

This repository contains two main implementations of a Genetic Algorithm (GA) specifically designed for string matching:
1. **Basic Genetic Algorithm**: A simple, single-file script (`GA_String_Matching.py`) serving as an introduction to Evolutionary Computing concepts.
2. **Advanced Genetic Algorithm**: A highly scalable, modular enterprise-grade implementation located in the `AdvancedGA/` folder, incorporating multiple advanced features of optimization.

---

## 1. Basic Genetic Algorithm

### Overview
This algorithm mimics biological evolution to guess a target string iteratively. We generate a population of random strings and continuously "breed" the best candidates over generations until the exact target phrase is formulated. 

### Quick Start
```bash
python GA_String_Matching.py
```
**Features of the Basic Implementation:**
- **Random Population Initialization:** Initializes arrays of pseudo-random alphabetic and punctuation strings.
- **Fitness Evaluation:** An individual's fitness is evaluated based simply on the number of character matches against the target string at the correct index.
- **Parent Selection (Tournament Style):** We randomly pick `k` individuals and the fittest one wins the chance to pass on their genetic data (string chars). 
- **Crossover mechanism:** Single-Point crossover splitting two parent strings sequentially to form an offspring.
- **Mutation:** Occurs sequentially across the string elements substituting characters probabilistically depending on a configured `Mutation Rate`.
- **Elitism:** The best-performing individual of any generation is guaranteed a slot in the next generation securely avoiding regression of local maxima.

---

## 2. Advanced Genetic Algorithm (`AdvancedGA`)

### Overview
Located inside the `AdvancedGA` directory is a multi-file framework utilizing best practices in architecture and Python design patterns (`@dataclasses`, Threading, argparse constraints) to yield rapid string approximations with advanced evolutionary safeguards against population stagnation matching senior-level software designs.

### Quick Start
You can run this project using the Command Line Interface (CLI):
```bash
cd AdvancedGA
python -m src.main \
  --target "INTELLIGENT COMPUTING" \
  --population 500 \
  --mutation 0.04 \
  --selection tournament \
  --crossover uniform
```

### Advanced Features Highlight
This modular project encapsulates 18 distinct advanced GA structures:
* **Parallel Fitness Evaluation**: Utilizes `ThreadPoolExecutor` (built-in OpenMP/Threading parity) to drastically accelerate heavy population calculations asynchronously.
* **Hybrid Enhancements (Hill Climbing / Simulated Annealing)**: Overlaps standard chromosomal edits with intelligent local-search hill climbing optimization targeting stubborn sub-mutations.
* **Adaptive Mutation Rates**: Stagnation Detection evaluates when a population fails to improve fitness over successive generations. It mitigates this convergence trapping by automatically spiking mutations temporarily, and repopulating 50% of the candidate pool with fresh genetic variants randomly. 
* **Dynamic Config & Checkpoints**: `pickle`-powered state saving preserving active matrices across extended epochs seamlessly resumable based on set iteration capacities defined in configurations loaded functionally.
* **Diversity Tracking**: Monitors overall matrix uniqueness mapping generational entropy, preventing over-cloning or inbred populations. 
* **Professional CLI and Logging Tools**: Python `logging` streams progress bars reliably, and CSV `DictWriter` exports metric dashboards documenting success ratios analytically.

### Project Structure (Advanced)
```
AdvancedGA/
 ├── src/
 │   ├── main.py           # Application Entrypoint
 │   ├── config.py         # App Config Dataclasses / JSON parsing 
 │   ├── population.py     # Chromosome Bootstraps 
 │   ├── fitness.py        # Asynchronous parallel evaluations
 │   ├── mutation.py       # Algorithmic string manipulators 
 │   ├── crossover.py      # Uniform, Single, and Dual pivot strategies 
 │   ├── selection.py      # Rank, Roulette and Tournament methodologies 
 │   ├── hybrid.py         # Advanced Hill-Climbing injection
 │   ├── diversity.py      # Population Entropy 
 │   ├── checkpoint.py     # Session State Save/Load 
 │   └── visualization.py  # Logging configuration handlers
 └── tests/
     └── test_ga.py        # Complete testing suite
```

### Running Tests
To test mutation matrices and selection behaviors on the Advanced architecture:
```bash
cd AdvancedGA
python -m unittest tests/test_ga.py
```
