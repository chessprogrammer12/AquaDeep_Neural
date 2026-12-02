from config import INPUT_SIZE, HIDDEN_SIZE, WEIGHTS_DIR
from neural.mlp import MLP
from pathlib import Path

class AquaEval:
    def __init__(self):
        self.net = MLP(INPUT_SIZE, HIDDEN_SIZE, 1, seed=11)
        path = WEIGHTS_DIR / "aqua_eval.npz"
        if path.exists():
            self.net.load(path)
            self.trained = True
        else:
            self.trained = False

    def evaluate_white(self, features):
        if not self.trained:
            return None
        return float(self.net.predict(features.reshape(1, -1))[0, 0])
