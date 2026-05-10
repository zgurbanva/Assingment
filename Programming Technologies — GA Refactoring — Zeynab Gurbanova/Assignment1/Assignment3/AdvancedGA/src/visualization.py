import logging

def setup_logging():
    logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
    return logging.getLogger("AdvancedGA")

def print_generation_stats(gen, best, fitness, avg_fit, div, mut_rate, max_len):
    print(f"\nGeneration: {gen}")
    print(f"Best Candidate: {best}")
    print(f"Fitness: {fitness}/{max_len}")
    print(f"Average Fitness: {avg_fit:.2f}")
    print(f"Population Diversity: {div * 100:.1f}%")
    print(f"Mutation Rate: {mut_rate:.4f}")
