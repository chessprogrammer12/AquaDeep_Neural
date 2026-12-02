
import numpy as np

class MLP:
    """One-hidden-layer NumPy neural network with ReLU."""

    def __init__(self, input_size, hidden_size, output_size, seed=7):
        rng = np.random.default_rng(seed)

        self.W1 = (
            rng.standard_normal((input_size, hidden_size))
            * np.sqrt(2.0 / input_size)
        ).astype(np.float32)

        self.b1 = np.zeros(hidden_size, dtype=np.float32)

        self.W2 = (
            rng.standard_normal((hidden_size, output_size))
            * np.sqrt(2.0 / hidden_size)
        ).astype(np.float32)

        self.b2 = np.zeros(output_size, dtype=np.float32)

    def forward(self, x):
        x = np.asarray(x, dtype=np.float32)

        z1 = x @ self.W1 + self.b1
        h = np.maximum(z1, 0.0)
        out = h @ self.W2 + self.b2

        return out, (x, z1, h)

    def predict(self, x):
        out, _ = self.forward(x)
        return out

    @staticmethod
    def clip_gradients(gradients, max_norm=5.0):
        """Prevent excessively large gradients."""
        squared_norm = sum(
            float(np.sum(g * g)) for g in gradients
        )

        norm = np.sqrt(squared_norm)

        if norm > max_norm:
            scale = max_norm / (norm + 1e-12)
            return [g * scale for g in gradients]

        return gradients

    def train_regression(
        self,
        x,
        y,
        epochs=5,
        batch_size=32,
        lr=0.001
    ):
        x = np.asarray(x, dtype=np.float32)
        y = np.asarray(y, dtype=np.float32).reshape(-1, 1)

        if len(x) != len(y):
            raise ValueError("Input and target lengths do not match.")

        n = len(x)

        for epoch in range(epochs):
            order = np.random.permutation(n)
            losses = []

            for start in range(0, n, batch_size):
                ids = order[start:start + batch_size]

                xb = x[ids]
                yb = y[ids]

                pred, cache = self.forward(xb)
                xb0, z1, h = cache

                err = pred - yb
                loss = float(np.mean(err ** 2))
                losses.append(loss)

                d_out = (2.0 / len(xb)) * err

                dW2 = h.T @ d_out
                db2 = d_out.sum(axis=0)

                dh = d_out @ self.W2.T
                dz1 = dh * (z1 > 0)

                dW1 = xb0.T @ dz1
                db1 = dz1.sum(axis=0)

                gradients = self.clip_gradients([
                    dW1, db1, dW2, db2
                ])

                dW1, db1, dW2, db2 = gradients

                self.W1 -= lr * dW1
                self.b1 -= lr * db1
                self.W2 -= lr * dW2
                self.b2 -= lr * db2

            print(
                f"Epoch {epoch + 1}/{epochs} "
                f"- MSE: {np.mean(losses):.6f}"
            )

    def train_policy(
        self,
        x,
        labels,
        epochs=5,
        batch_size=32,
        lr=0.0005
    ):
        """Train move prediction using softmax cross-entropy."""

        x = np.asarray(x, dtype=np.float32)
        labels = np.asarray(labels, dtype=np.int64)

        if len(x) != len(labels):
            raise ValueError("Input and label lengths do not match.")

        if np.any(labels < 0) or np.any(labels >= self.W2.shape[1]):
            raise ValueError("Policy label is outside the output range.")

        n = len(x)

        for epoch in range(epochs):
            order = np.random.permutation(n)
            losses = []

            for start in range(0, n, batch_size):
                ids = order[start:start + batch_size]

                xb = x[ids]
                yb = labels[ids]

                logits, cache = self.forward(xb)
                xb0, z1, h = cache

                # Numerically stable softmax.
                shifted = logits - np.max(
                    logits,
                    axis=1,
                    keepdims=True
                )

                exp_values = np.exp(shifted)
                probs = exp_values / (
                    np.sum(exp_values, axis=1, keepdims=True) + 1e-12
                )

                chosen = probs[np.arange(len(yb)), yb]
                loss = -np.log(chosen + 1e-12).mean()
                losses.append(float(loss))

                probs[np.arange(len(yb)), yb] -= 1.0
                probs /= len(yb)

                dW2 = h.T @ probs
                db2 = probs.sum(axis=0)

                dh = probs @ self.W2.T
                dz1 = dh * (z1 > 0)

                dW1 = xb0.T @ dz1
                db1 = dz1.sum(axis=0)

                gradients = self.clip_gradients([
                    dW1, db1, dW2, db2
                ])

                dW1, db1, dW2, db2 = gradients

                self.W1 -= lr * dW1
                self.b1 -= lr * db1
                self.W2 -= lr * dW2
                self.b2 -= lr * db2

            print(
                f"Policy epoch {epoch + 1}/{epochs} "
                f"- loss: {np.mean(losses):.6f}"
            )

    def save(self, path):
        np.savez_compressed(
            path,
            W1=self.W1,
            b1=self.b1,
            W2=self.W2,
            b2=self.b2
        )

    def load(self, path):
        data = np.load(path, allow_pickle=False)

        self.W1 = data["W1"].astype(np.float32)
        self.b1 = data["b1"].astype(np.float32)
        self.W2 = data["W2"].astype(np.float32)
        self.b2 = data["b2"].astype(np.float32)