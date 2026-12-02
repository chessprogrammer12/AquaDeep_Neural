# AquaDeep Neural — starter project

A runnable Python/NumPy chess-engine research project. It includes:

- PGN reading with `python-chess`
- Stockfish analysis as a training teacher (MultiPV)
- An 18-plane NumPy board encoder
- Two NumPy MLPs: position evaluation and move policy
- Dataset generation and training scripts
- A simple alpha-beta search engine and UCI interface

This is a **starter implementation**, not a strong engine. The neural networks begin untrained.
Stockfish is used for data generation only; the playing engine does not require Stockfish.

## 1. Requirements

- Python 3.10+
- NumPy
- python-chess
- A local Stockfish executable for dataset generation

Install Python dependencies:

```bash
python -m pip install -r requirements.txt
```

Download Stockfish from the official site: https://stockfishchess.org/download/

Copy your Lichess PGN file to `data/games.pgn` (or use another path with `--pgn`).

## 2. Generate training data

Windows example:

```powershell
python -m trainer.make_dataset --pgn data/games.pgn --stockfish "C:\path\to\stockfish.exe" --positions 5000 --multipv 3
```

Linux example:

```bash
python -m trainer.make_dataset --pgn data/games.pgn --stockfish /usr/games/stockfish --positions 5000 --multipv 3
```

The script writes `data/training.npz`. It samples positions across games and asks Stockfish for MultiPV analysis.
The policy target is the top Stockfish move; MultiPV scores are also used to produce a soft target weight
for the candidate moves in the saved data. This first version trains policy on the best move only.

For a quick smoke test, use `--positions 50`. Deep analysis and large PGN collections can take a long time.
Do not run several Stockfish instances at once on a small laptop.

## 3. Train the two networks

```bash
python -m trainer.train --data data/training.npz --epochs 5
```

The trained weights are saved in `neural/weights/`:
- `aqua_eval.npz`
- `aqua_policy.npz`

These are small starter MLPs. Increase the dataset and training epochs gradually.

## 4. Play / UCI

Run the engine:

```bash
python main.py
```

It starts a UCI loop. You can connect it to a chess GUI that supports UCI.
The engine uses the trained networks if weight files exist; otherwise it falls back to material evaluation.
Search is deliberately simple and intended for learning/testing.

## 5. Project structure

```text
AquaDeep_Neural/
├── main.py
├── config.py
├── requirements.txt
├── README.md
├── data/
│   └── .gitkeep
├── neural/
│   ├── __init__.py
│   ├── encoder.py
│   ├── mlp.py
│   ├── aqua_eval.py
│   ├── aqua_policy.py
│   └── weights/
│       └── .gitkeep
├── trainer/
│   ├── __init__.py
│   ├── make_dataset.py
│   └── train.py
└── engine/
    ├── __init__.py
    ├── evaluation.py
    ├── search.py
    └── uci.py
```

## Notes and limitations

- The encoder has 18 planes (12 piece planes, side to move, four castling-right planes, en-passant plane)
  plus a normalized halfmove-clock feature.
- The evaluation target is converted to White's point of view and clipped to +/- 10 pawns.
- The policy head predicts one of 20,480 move classes: from-square, to-square, and promotion type.
- The engine uses `python-chess` for fully legal move generation. This is intentional for this learning prototype.
- The search has no transposition table, repetition handling beyond python-chess's game state, or advanced pruning yet.
- Neural evaluation quality depends on training data and Stockfish analysis settings. Training on Stockfish labels
  does not automatically make AquaDeep as strong as Stockfish.
