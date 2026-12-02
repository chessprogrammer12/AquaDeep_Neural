from config import INPUT_SIZE, HIDDEN_SIZE, POLICY_SIZE, WEIGHTS_DIR
from neural.mlp import MLP

class AquaPolicy:
    def __init__(self):
        self.net = MLP(INPUT_SIZE, HIDDEN_SIZE, POLICY_SIZE, seed=19)
        path = WEIGHTS_DIR / "aqua_policy.npz"
        if path.exists():
            self.net.load(path)
            self.trained = True
        else:
            self.trained = False

    def move_scores(self, features):
        if not self.trained:
            return None
        return self.net.predict(features.reshape(1, -1))[0]
