
import math
import chess
import chess.polyglot

from engine.evaluation import Evaluator
from neural.encoder import encode_board
from neural.aqua_policy import AquaPolicy

MATE = 100000

EXACT = 0
LOWER = 1
UPPER = 2

MAX_TT_ENTRIES = 100000

class TTEntry:
    def __init__(self, depth, score, flag, best_move):
        self.depth = depth
        self.score = score
        self.flag = flag
        self.best_move = best_move

class Searcher:
    def __init__(self):
        self.evaluator = Evaluator()
        self.policy = AquaPolicy()

        self.nodes = 0
        self.tt_hits = 0

        # Transposition table
        self.tt = {}

    def _key(self, board):
        # Include the halfmove clock because draw rules depend on it.
        zobrist = chess.polyglot.zobrist_hash(board)
        return (zobrist, board.halfmove_clock)

    def clear_table(self):
        self.tt.clear()
        self.tt_hits = 0

    def _ordered_moves(self, board, tt_move=None):
        moves = list(board.legal_moves)

        if not moves:
            return moves

        policy_scores = None

        if self.policy.trained:
            policy_scores = self.policy.move_scores(
                encode_board(board)
            )

        def move_score(move):
            score = 0

            # Transposition table move gets highest priority.
            if move == tt_move:
                score += 1000000

            if board.is_capture(move):
                victim = board.piece_at(move.to_square)

                if victim:
                    score += 100 + victim.piece_type * 10

                attacker = board.piece_at(move.from_square)

                if attacker:
                    score -= attacker.piece_type

            if move.promotion:
                score += 800

            # Neural policy move ordering.
            if policy_scores is not None:
                promo = {
                    None: 0,
                    chess.QUEEN: 1,
                    chess.ROOK: 2,
                    chess.BISHOP: 3,
                    chess.KNIGHT: 4
                }[move.promotion]

                index = (
                    move.from_square * 320
                    + move.to_square * 5
                    + promo
                )

                if index < len(policy_scores):
                    score += float(policy_scores[index])

            return score

        moves.sort(key=move_score, reverse=True)
        return moves

    def _quiescence(self, board, alpha, beta, ply):
        self.nodes += 1

        if board.is_checkmate():
            return -MATE + ply

        if (
            board.is_stalemate()
            or board.is_insufficient_material()
            or board.can_claim_draw()
        ):
            return 0

        in_check = board.is_check()

        if in_check:
            stand = -math.inf
        else:
            stand = self.evaluator.side_score(board)

            if stand >= beta:
                return beta

            alpha = max(alpha, stand)

        if ply <= 0:
            return stand if not in_check else alpha

        # If in check, search all legal evasions.
        moves = (
            list(board.legal_moves)
            if in_check
            else list(board.generate_legal_captures())
        )

        for move in moves:
            board.push(move)

            score = -self._quiescence(
                board, -beta, -alpha, ply - 1
            )

            board.pop()

            if score >= beta:
                return beta

            alpha = max(alpha, score)

        return alpha

    def _negamax(self, board, depth, alpha, beta, ply):
        self.nodes += 1

        if board.is_checkmate():
            return -MATE + ply

        if (
            board.is_stalemate()
            or board.is_insufficient_material()
            or board.can_claim_draw()
        ):
            return 0

        if depth <= 0:
            return self._quiescence(board, alpha, beta, 6)

        original_alpha = alpha
        key = self._key(board)

        tt_move = None

        # Avoid using history-dependent repetition positions.
        use_tt = not board.is_repetition()

        if use_tt:
            entry = self.tt.get(key)

            if entry is not None:
                tt_move = entry.best_move

                if entry.depth >= depth:
                    self.tt_hits += 1

                    if entry.flag == EXACT:
                        return entry.score

                    if entry.flag == LOWER:
                        alpha = max(alpha, entry.score)

                    elif entry.flag == UPPER:
                        beta = min(beta, entry.score)

                    if alpha >= beta:
                        return entry.score

        best_score = -math.inf
        best_move = None

        moves = self._ordered_moves(board, tt_move)

        for move in moves:
            board.push(move)

            score = -self._negamax(
                board,
                depth - 1,
                -beta,
                -alpha,
                ply + 1
            )

            board.pop()

            if score > best_score:
                best_score = score
                best_move = move

            alpha = max(alpha, score)

            if alpha >= beta:
                break

        if best_move is None:
            return self.evaluator.side_score(board)

        # Determine the transposition table bound.
        if best_score <= original_alpha:
            flag = UPPER
        elif best_score >= beta:
            flag = LOWER
        else:
            flag = EXACT

        if use_tt:
            if (
                len(self.tt) >= MAX_TT_ENTRIES
                and key not in self.tt
            ):
                self.tt.clear()

            self.tt[key] = TTEntry(
                depth,
                best_score,
                flag,
                best_move
            )

        return best_score

    def best_move(self, board, depth=3):
        self.nodes = 0
        self.tt_hits = 0

        if board.is_game_over():
            return None

        best_move = None
        best_score = -math.inf

        root_key = self._key(board)
        root_entry = self.tt.get(root_key)
        tt_move = root_entry.best_move if root_entry else None

        moves = self._ordered_moves(board, tt_move)

        alpha = -math.inf
        beta = math.inf

        for move in moves:
            board.push(move)

            score = -self._negamax(
                board,
                depth - 1,
                -beta,
                -alpha,
                1
            )

            board.pop()

            if score > best_score:
                best_score = score
                best_move = move

            alpha = max(alpha, score)

        # Store the root result.
        if best_move is not None:
            self.tt[root_key] = TTEntry(
                depth,
                best_score,
                EXACT,
                best_move
            )

        return best_move