class DiversityTracker:
    @staticmethod
    def uniqueness_ratio(population: list) -> float:
        return len(set(population)) / len(population)
