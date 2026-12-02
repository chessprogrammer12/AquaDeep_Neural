import numpy as np
import chess

PIECES = [
    (chess.WHITE, chess.PAWN), (chess.WHITE, chess.KNIGHT),
    (chess.WHITE, chess.BISHOP), (chess.WHITE, chess.ROOK),
    (chess.WHITE, chess.QUEEN), (chess.WHITE, chess.KING),
    (chess.BLACK, chess.PAWN), (chess.BLACK, chess.KNIGHT),
    (chess.BLACK, chess.BISHOP), (chess.BLACK, chess.ROOK),
    (chess.BLACK, chess.QUEEN), (chess.BLACK, chess.KING),
]

def encode_board(board: chess.Board) -> np.ndarray:
    """Return 1153 float32 features: 18*64 board features + halfmove clock."""
    planes = np.zeros((18, 8, 8), dtype=np.float32)

    for plane, (color, piece_type) in enumerate(PIECES):
        for square in board.pieces(piece_type, color):
            row = 7 - chess.square_rank(square)
            col = chess.square_file(square)
            planes[plane, row, col] = 1.0

    planes[12, :, :] = 1.0 if board.turn == chess.WHITE else 0.0
    for idx, right in enumerate((
        chess.BB_H1, chess.BB_A1, chess.BB_H8, chess.BB_A8
    )):
        planes[13 + idx, :, :] = 1.0 if board.castling_rights & right else 0.0

    if board.ep_square is not None:
        row = 7 - chess.square_rank(board.ep_square)
        col = chess.square_file(board.ep_square)
        planes[17, row, col] = 1.0

    halfmove = np.array([min(board.halfmove_clock, 100) / 100.0], dtype=np.float32)
    return np.concatenate((planes.reshape(-1), halfmove))
