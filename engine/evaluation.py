import chess
from neural.encoder import encode_board
from neural.aqua_eval import AquaEval

PIECE_VALUES = {
    chess.PAWN: 1.0, chess.KNIGHT: 3.2, chess.BISHOP: 3.3,
    chess.ROOK: 5.0, chess.QUEEN: 9.0, chess.KING: 0.0
}

class Evaluator:
    def __init__(self):
        self.neural = AquaEval()

    def white_score(self, board):
        learned = self.neural.evaluate_white(encode_board(board))
        if learned is not None:
            return learned
        score = 0.0
        for piece_type, value in PIECE_VALUES.items():
            score += len(board.pieces(piece_type, chess.WHITE)) * value
            score -= len(board.pieces(piece_type, chess.BLACK)) * value
        return score

    def side_score(self, board):
        score = self.white_score(board)
        return score if board.turn == chess.WHITE else -score
