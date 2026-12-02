
import argparse
import numpy as np

from config import (
    INPUT_SIZE,
    HIDDEN_SIZE,
    POLICY_SIZE,
    WEIGHTS_DIR
)
from neural.mlp import MLP

def main():
    parser = argparse.ArgumentParser(
        description="Train AquaDeep Neural."
    )

    parser.add_argument("--data", default="data/training.npz")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--seed", type=int, default=42)

    args = parser.parse_args()

    if args.epochs < 1 or args.batch_size < 1:
        raise SystemExit("Epochs and batch size must be positive.")

    data = np.load(args.data, allow_pickle=False)

    x = data["x"].astype(np.float32)
    y_eval = data["y_eval"].astype(np.float32)
    y_policy = data["y_policy"].astype(np.int64)

    if len(x) < 2:
        raise SystemExit("Need at least two training samples.")

    if len(x) != len(y_eval) or len(x) != len(y_policy):
        raise SystemExit("Dataset arrays have different lengths.")

    if x.ndim != 2 or x.shape[1] != INPUT_SIZE:
        raise SystemExit(
            f"Expected input shape (*, {INPUT_SIZE}), got {x.shape}."
        )

    if np.any(y_policy < 0) or np.any(y_policy >= POLICY_SIZE):
        raise SystemExit("Dataset contains an invalid policy label.")

    # Shuffle before splitting to avoid ordering bias.
    rng = np.random.default_rng(args.seed)
    indices = rng.permutation(len(x))

    split = int(len(x) * 0.9)
    split = min(max(split, 1), len(x) - 1)

    train_ids = indices[:split]
    val_ids = indices[split:]

    train_x = x[train_ids]
    val_x = x[val_ids]

    train_eval = y_eval[train_ids]
    val_eval = y_eval[val_ids]

    train_policy = y_policy[train_ids]
    val_policy = y_policy[val_ids]

    print(f"Total positions: {len(x)}")
    print(f"Training positions: {len(train_x)}")
    print(f"Validation positions: {len(val_x)}")

    WEIGHTS_DIR.mkdir(parents=True, exist_ok=True)

    print("\nTraining AquaEval...")

    evaluator = MLP(
        INPUT_SIZE,
        HIDDEN_SIZE,
        1,
        seed=11
    )

    evaluator.train_regression(
        train_x,
        train_eval,
        epochs=args.epochs,
        batch_size=args.batch_size
    )

    eval_predictions = evaluator.predict(val_x).reshape(-1)

    eval_mae = np.mean(np.abs(eval_predictions - val_eval))
    eval_mse = np.mean((eval_predictions - val_eval) ** 2)

    print(f"\nAquaEval validation MAE: {eval_mae:.4f} pawns")
    print(f"AquaEval validation MSE: {eval_mse:.6f}")

    evaluator.save(WEIGHTS_DIR / "aqua_eval.npz")

    print("\nTraining AquaPolicy...")

    policy = MLP(
        INPUT_SIZE,
        HIDDEN_SIZE,
        POLICY_SIZE,
        seed=19
    )

    policy.train_policy(
        train_x,
        train_policy,
        epochs=args.epochs,
        batch_size=args.batch_size
    )

    predictions = policy.predict(val_x).argmax(axis=1)
    accuracy = np.mean(predictions == val_policy)

    print(f"\nAquaPolicy validation top-1 accuracy: {accuracy * 100:.2f}%")

    policy.save(WEIGHTS_DIR / "aqua_policy.npz")

    print("\nSaved AquaEval and AquaPolicy weights.")

if __name__ == "__main__":
    main()