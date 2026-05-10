import pickle
import os

class CheckpointManager:
    def save(self, data, filename="checkpoint.pkl"):
        with open(filename, 'wb') as f:
            pickle.dump(data, f)

    def load(self, filename="checkpoint.pkl"):
        if os.path.exists(filename):
            with open(filename, 'rb') as f:
                return pickle.load(f)
        return None
