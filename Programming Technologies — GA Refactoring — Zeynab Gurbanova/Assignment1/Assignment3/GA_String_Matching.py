import random
import string
import time

# ==========================================
# Parameters & Configuration
# ==========================================
# The optimal string we want the genetic algorithm to arrive at.
TARGET = "To be or not to be, that is the question."

# Number of string candidates in each generation (the population).
POPULATION_SIZE = 200

# The probability (0.0 to 1.0) that a character might arbitrarily mutate.
MUTATION_RATE = 0.02

# The maximum number of evolutionary loops permitted before quitting.
GENERATIONS = 5000

# Character set pool containing all accepted standard inputs (letters, punctuations, and spaces).
GENES = string.ascii_letters + string.punctuation + " "

def generate_random_string(length):
    """
    Generates a completely randomized string from the permitted character pool.
    This acts as the 'Genesis' step for producing original chromosome templates.
    """
    return ''.join(random.choice(GENES) for _ in range(length))

def calculate_fitness(candidate, target):
    """
    Evaluates the 'health' of a string.
    Fitness is fundamentally scored sequentially: character matching exactly 
    at the equivalent index increments the score by exactly +1.
    """
    return sum(1 for c, t in zip(candidate, target) if c == t)

def create_population(size, length):
    """
    Initializes the Genesis generation by generating `size` instances 
    of randomized target-length strings.
    """
    return [generate_random_string(length) for _ in range(size)]

def select_parent(population, fitnesses):
    """
    Tournament Selection mechanism.
    Instead of calculating strict percentage probabilities (like Roulette selection), 
    we take a random sub-segment of 'k' contestants. The healthiest contestant 
    among those specifically wins the tournament and becomes a parent.
    """
    tournament_size = 5
    # Grab indexes of contestants blindly
    selected_indices = random.sample(range(len(population)), tournament_size)
    # Select the champion of the tournament (the index possessing maximal fitness)
    best_index = max(selected_indices, key=lambda idx: fitnesses[idx])
    return population[best_index]

def crossover(parent1, parent2):
    """
    Single-point crossover merges two parent strings sequentially.
    It selects a random pivot index 'point'. It takes the first half of string 
    attributes from parent1, and slices the remaining secondary half from parent2.
    """
    if len(parent1) <= 1:
        return parent1
    
    # Establish cut-off partition index
    point = random.randint(1, len(parent1) - 1)
    
    # Concatenate halves
    child = parent1[:point] + parent2[point:]
    return child

def mutate(candidate, mutation_rate):
    """
    Random mutations imitate natural radiation/flaws in biological genetic passing.
    We iterate over every letter sequentially; upon triggering the randomized 
    rate probability, that individual character gets re-rolled blindly.
    """
    candidate_chars = list(candidate)  # Break string to arrays for mutability
    for i in range(len(candidate_chars)):
        # Trigger percentage chance gate check
        if random.random() < mutation_rate:
            candidate_chars[i] = random.choice(GENES)
            
    # Relink arrays back to strings
    return ''.join(candidate_chars)

def genetic_algorithm(target, pop_size, mutation_rate, max_generations):
    """
    Core Execution Loop combining Population initialization, parent selection,
    crossovers, sequence mutations, generation logging, and success convergence.
    """
    target_length = len(target)
    
    # 1. INITIALIZATION
    population = create_population(pop_size, target_length)
    
    # 2. GENERATIONAL PROGRESSION
    for generation in range(max_generations):
        
        # Calculate fitness properties once for tracking iteration
        fitnesses = [calculate_fitness(ind, target) for ind in population]
        
        # 3. LEADER TRACKING 
        # Isolate the leading string from the population
        best_fitness = max(fitnesses)
        best_candidate = population[fitnesses.index(best_fitness)]
        
        print(f"Generation {generation:4}: {best_candidate} (Fitness: {best_fitness}/{target_length})")
        
        # 4. CONVERGENCE / TERMINATION 
        # Check against pure target length to conclude execution early upon success
        if best_fitness == target_length:
            print(f"\nTarget reached at Generation {generation}!")
            print(f"Final Result: {best_candidate}")
            break
            
        # 5. ELITISM
        # Protect algorithms from "un-learning" the perfect candidates by forcing 
        # extreme performers to always inhabit the next generation directly 
        new_population = [best_candidate]
        
        # 6. BREEDING NEXT GENERATION
        # Continually repeat matching cycles filling up the remaining array spaces
        while len(new_population) < pop_size:
            
            # Select strong parents
            parent1 = select_parent(population, fitnesses)
            parent2 = select_parent(population, fitnesses)
            
            # Sub-divide arrays sharing offspring components
            child = crossover(parent1, parent2)
            
            # Apply slight randomized perturbations
            child = mutate(child, mutation_rate)
            
            new_population.append(child)
            
        # 7. COMMIT GENERATION
        population = new_population
    else:
        # Failsafe loop breakdown reporting output closest match
        print("\nMax generations reached without finding the exact target.")
        best_fitness = max([calculate_fitness(ind, target) for ind in population])
        best_candidate = population[fitnesses.index(best_fitness)]
        print(f"Closest match: {best_candidate} (Fitness: {best_fitness})")

if __name__ == "__main__":
    print("--- Genetic Algorithm for String Matching ---")
    print(f"Target String: '{TARGET}'")
    print(f"Population Size: {POPULATION_SIZE}")
    print(f"Mutation Rate: {MUTATION_RATE}")
    print(f"Max Generations: {GENERATIONS}\n")
    
    start_time = time.time()
    
    # Fire off optimization block sequence
    genetic_algorithm(TARGET, POPULATION_SIZE, MUTATION_RATE, GENERATIONS)
    
    end_time = time.time()
    print(f"\nExecution Time: {end_time - start_time:.2f} seconds")
