import sys
import chess
from engine.search import Searcher

class UCIEngine:
    def __init__(self):
        self.board = chess.Board()
        self.searcher = Searcher()
        self.name = "AquaDeep Neural 0.1"

    def send(self, message):
        print(message, flush=True)

    def go(self, tokens):
        depth = 3
        if "depth" in tokens:
            try:
                depth = max(1, min(5, int(tokens[tokens.index("depth") + 1])))
            except (ValueError, IndexError):
                pass
        move = self.searcher.best_move(self.board, depth)
        if move is None:
            self.send("bestmove 0000")
        else:
            self.send(
    f"info depth {depth} nodes {self.searcher.nodes} "
    f"tthits {self.searcher.tt_hits}"
)
            self.send(f"bestmove {move.uci()}")

    def loop(self):
        for raw in sys.stdin:
            line = raw.strip()
            if not line:
                continue
            tokens = line.split()
            command = tokens[0]
            if command == "uci":
                self.send(f"id name {self.name}")
                self.send("id author Praise-God")
                self.send("uciok")
            elif command == "isready":
                self.send("readyok")
            elif command == "ucinewgame":
                self.board = chess.Board()
                self.searcher = Searcher()
            elif command == "position":
                try:
                    if len(tokens) >= 2 and tokens[1] == "startpos":
                        self.board = chess.Board()
                        moves_at = 2
                    elif len(tokens) >= 2 and tokens[1] == "fen":
                        moves_at = tokens.index("moves") if "moves" in tokens else len(tokens)
                        fen = " ".join(tokens[2:moves_at])
                        self.board = chess.Board(fen)
                    else:
                        continue
                    if "moves" in tokens:
                        start = tokens.index("moves") + 1
                        for uci in tokens[start:]:
                            self.board.push_uci(uci)
                except (ValueError, IndexError):
                    self.send("info string Invalid position command")
            elif command == "go":
                self.go(tokens)
            elif command == "stop":
                pass
            elif command == "quit":
                break
            elif command == "setoption":
                self.send("info string No configurable options yet")
