
import argparse
import random
from pathlib import Path

import numpy as np
import chess
import chess.pgn
import chess.engine

from neural.encoder import encode_board
from config import TRAINING_FILE


def move_to_index(move):
    promo = {
        None: 0,
        chess.QUEEN: 1,
        chess.ROOK: 2,
        chess.BISHOP: 3,
        chess.KNIGHT: 4
    }[move.promotion]

    return move.from_square * 320 + move.to_square * 5 + promo


def position_key(board):
    return (
        board.board_fen(),
        board.turn,
        board.castling_xfen(),
        board.ep_square
    )


def collect_positions(path, target, seed, min_ply):
    rng = random.Random(seed)

    reservoir = []
    seen = set()
    candidates = 0
    games = 0

    with path.open("r", encoding="utf-8", errors="replace") as pgn:
        while True:
            game = chess.pgn.read_game(pgn)

            if game is None:
                break

            games += 1
            board = game.board()
            ply = 0

            for move in game.mainline_moves():
                if ply >= min_ply and not board.is_game_over():
                    # Sample approximately 12% of eligible positions.
                    if rng.random() < 0.12:
                        key = position_key(board)

                        if key not in seen:
                            seen.add(key)
                            candidates += 1

                            item = board.copy()

                            if len(reservoir) < target:
                                reservoir.append(item)
                            else:
                                slot = rng.randrange(candidates)

                                if slot < target:
                                    reservoir[slot] = item

                board.push(move)
                ply += 1

            if games % 100 == 0:
                print(
                    f"Scanned {games} games | "
                    f"Unique candidates: {candidates} | "
                    f"Selected: {len(reservoir)}"
                )

    rng.shuffle(reservoir)

    print(f"Finished scanning {games} games.")
    print(f"Unique sampled positions: {candidates}")

    return reservoir


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--pgn", required=True)
    parser.add_argument("--stockfish", required=True)
    parser.add_argument("--positions", type=int, default=100000)
    parser.add_argument("--depth", type=int, default=12)
    parser.add_argument("--min-ply", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", default=str(TRAINING_FILE))

    args = parser.parse_args()

    if args.positions < 2 or args.depth < 1:
        raise SystemExit("Positions must be at least 2 and depth positive.")

    pgn_path = Path(args.pgn)

    if not pgn_path.exists():
        raise SystemExit(f"PGN not found: {pgn_path}")

    print("Scanning PGN and selecting unique positions...")

    boards = collect_positions(
        pgn_path,
        args.positions,
        args.seed,
        args.min_ply
    )

    if len(boards) < 2:
        raise SystemExit("Not enough unique positions in the PGN.")

    print(f"\nSelected {len(boards)} positions.")
    print("Starting Stockfish labelling...")

    engine = chess.engine.SimpleEngine.popen_uci(args.stockfish)

    xs = []
    evals = []
    policies = []

    try:
        for i, board in enumerate(boards, 1):
            try:
                info = engine.analyse(
                    board,
                    chess.engine.Limit(depth=args.depth)
                )

                score = info["score"].white().score(mate_score=10000)

                if score is None or not info.get("pv"):
                    continue

                best_move = info["pv"][0]

                if best_move not in board.legal_moves:
                    continue

                score = float(np.clip(score / 100.0, -10.0, 10.0))

                xs.append(encode_board(board))
                evals.append(score)
                policies.append(move_to_index(best_move))

            except (
                KeyError,
                IndexError,
                ValueError,
                chess.engine.EngineError
            ) as exc:
                print(f"Skipping position {i}: {exc}")

            if i % 100 == 0 or i == len(boards):
                print(
                    f"Stockfish analysed {i}/{len(boards)} | "
                    f"Usable: {len(xs)}"
                )

    finally:
        engine.quit()

    if len(xs) < 2:
        raise SystemExit("Not enough usable Stockfish evaluations.")

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)

    np.savez_compressed(
        output,
        x=np.asarray(xs, dtype=np.float32),
        y_eval=np.asarray(evals, dtype=np.float32),
        y_policy=np.asarray(policies, dtype=np.int64)
    )

    print("\nMASTER DATASET CREATED")
    print(f"Positions: {len(xs)}")
    print(f"Output: {output}")


if __name__ == "__main__":
    main()
