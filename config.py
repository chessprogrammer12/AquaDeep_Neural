from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
WEIGHTS_DIR = ROOT / "neural" / "weights"
TRAINING_FILE = DATA_DIR / "training.npz"

INPUT_SIZE = 18 * 64 + 1
HIDDEN_SIZE = 128
POLICY_SIZE = 64 * 64 * 5
