import json
import random
import sys
from pathlib import Path

import chess
import numpy as np
from sklearn.model_selection import train_test_split

sys.path.insert(0, str(Path(__file__).parent))
from ball_trap import BallTrapBrain, CaseMatrix, ContinuousBallTrainer

OUT = Path(__file__).parent / "results.json"
SIDE = 64
MAX_PLIES = 70
SEED = 2026
RADIUS = 15
LOCAL_D = 2048

# One private-use Unicode character per input category.
piece_symbols = list(" PNBRQKpnbrqk")
meta_symbols = [chr(0xE100 + i) for i in range(1 + 16 + 65)]
alphabet = [chr(0xE000 + i) for i in range(len(piece_symbols))] + meta_symbols
piece_token = {symbol: alphabet[i] for i, symbol in enumerate(piece_symbols)}
meta_token = {index: alphabet[len(piece_symbols) + index] for index in range(len(meta_symbols))}

VALUES = {chess.PAWN: 1, chess.KNIGHT: 3, chess.BISHOP: 3, chess.ROOK: 5, chess.QUEEN: 9, chess.KING: 0}

def encode(board):
    squares = []
    for square in chess.SQUARES:
        piece = board.piece_at(square)
        squares.append(piece_token[piece.symbol() if piece else " "])
    castle = 0
    if board.has_kingside_castling_rights(chess.WHITE): castle |= 1
    if board.has_queenside_castling_rights(chess.WHITE): castle |= 2
    if board.has_kingside_castling_rights(chess.BLACK): castle |= 4
    if board.has_queenside_castling_rights(chess.BLACK): castle |= 8
    ep = 64 if board.ep_square is None else board.ep_square
    return "".join(squares + [meta_token[int(board.turn)], meta_token[1 + castle], meta_token[17 + ep]])

def move_score(board, move):
    score = 0
    if board.is_capture(move):
        victim = board.piece_at(move.to_square)
        if board.is_en_passant(move):
            victim_value = VALUES[chess.PAWN]
        else:
            victim_value = VALUES[victim.piece_type]
        attacker = board.piece_at(move.from_square)
        score += 10 * victim_value - VALUES[attacker.piece_type]
    if move.promotion:
        score += 10 * VALUES[move.promotion]
    board.push(move)
    if board.is_check():
        score += 2
    # Mild preference for occupying the four central squares.
    file, rank = chess.square_file(move.to_square), chess.square_rank(move.to_square)
    score += 0.2 * (3.5 - abs(file - 3.5) + 3.5 - abs(rank - 3.5))
    board.pop()
    return score

def choose_move(board, rng):
    moves = list(board.legal_moves)
    scores = np.array([move_score(board, m) for m in moves])
    best = scores.max()
    candidates = [m for m, s in zip(moves, scores) if s == best]
    return rng.choice(candidates)

def make_games(n_games=160):
    rng = random.Random(SEED)
    rows = []
    for game_id in range(n_games):
        board = chess.Board()
        for ply in range(MAX_PLIES):
            if board.is_game_over():
                break
            prompt = encode(board)
            move = choose_move(board, rng)
            rows.append((game_id, prompt, move.uci(), board.fen()))
            board.push(move)
    return rows

def main():
    rows = make_games()
    by_game = {}
    for row in rows:
        by_game.setdefault(row[0], []).append(row)
    game_ids = sorted(by_game)
    train_ids, test_ids = train_test_split(game_ids, test_size=0.2, random_state=SEED)
    train_ids, val_ids = train_test_split(train_ids, test_size=0.2, random_state=SEED)
    split = lambda ids: [r for gid in ids for r in by_game[gid]]
    train, val, test = split(train_ids), split(val_ids), split(test_ids)
    labels = sorted({r[2] for r in rows})
    random.seed(SEED)
    np.random.seed(SEED)
    brain = BallTrapBrain(alphabet, list("abcdefgh12345678qrbn"), local_D=LOCAL_D,
                          max_input_len=67, hash_radius=RADIUS, cap=1,
                          direction_range=LOCAL_D)
    cases_train = [(row[1], row[2]) for row in train]
    cases_val = [(row[1], row[2]) for row in val]
    cases_test = [(row[1], row[2]) for row in test]
    trainer = ContinuousBallTrainer(brain, cases_train)
    val_matrix = CaseMatrix(trainer.brain, cases_val, encode_targets=False)
    trainer.fit(warmup=35, hard_steps=45, check_every=5, learning_rate=0.22,
                validation=val_matrix, verbose=True)
    compiled = trainer.compile()
    test_matrix = CaseMatrix(trainer.brain, cases_test, encode_targets=False)
    preds = trainer.hard_predict(test_matrix)
    exact = legal = wellformed = 0
    for row, pred in zip(test, preds):
        board = chess.Board(row[3])
        try:
            move = chess.Move.from_uci(pred)
            wellformed += 1
            if move in board.legal_moves:
                legal += 1
            if pred == row[2]:
                exact += 1
        except ValueError:
            pass
    report = dict(
        task="predict a heuristic-selected legal move from a chess position",
        policy="prefer captures, promotions, checks, and central squares; seeded tie-break",
        games=len(game_ids), positions=len(rows), train_positions=len(train), validation_positions=len(val),
        test_positions=len(test), radius=RADIUS, local_D=LOCAL_D, best_step=trainer.best_step,
        hard_train_accuracy=trainer.accuracy(trainer.hard_predict(trainer.train), trainer.train),
        exact_test_move_accuracy=exact / len(test),
        legal_move_rate=legal / len(test), well_formed_move_rate=wellformed / len(test),
        distinct_test_games=len(test_ids), predicted_moves=preds[:20], targets=[r[2] for r in test[:20]],
    )
    OUT.write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))

if __name__ == "__main__":
    main()
