from __future__ import annotations

import chess
import numpy as np

from .grid import changed_square_names
from .models import MoveDecision, VideoConfig


def _changed_by_move(board: chess.Board, move: chess.Move) -> set[chess.Square]:
    before = board.copy(stack=False)
    after = board.copy(stack=False)
    after.push(move)
    changed: set[chess.Square] = set()
    for square in chess.SQUARES:
        if before.piece_at(square) != after.piece_at(square):
            changed.add(square)
    return changed


def _candidate_square_set(changed_names: tuple[str, ...]) -> set[chess.Square]:
    return {chess.parse_square(name) for name in changed_names}


def _score_expected_change(
    diff_scores: dict[chess.Square, float],
    expected: set[chess.Square],
    observed: set[chess.Square],
) -> float:
    values = np.array(list(diff_scores.values()), dtype=np.float32)
    baseline = float(np.median(values))
    expected_score = float(np.mean([diff_scores[sq] for sq in expected])) if expected else 0.0
    missed = expected - observed
    unexpected = observed - expected
    missed_penalty = float(np.mean([diff_scores[sq] for sq in missed])) if missed else 0.0
    unexpected_penalty = float(np.mean([diff_scores[sq] for sq in unexpected])) if unexpected else 0.0
    coverage = len(expected & observed) / max(len(expected), 1)
    return (expected_score - baseline) * coverage - 0.45 * unexpected_penalty - 0.25 * missed_penalty


def _candidate_moves_for_observation(
    board: chess.Board,
    diff_scores: dict[chess.Square, float],
    observed: set[chess.Square],
) -> list[tuple[float, chess.Move, set[chess.Square]]]:
    candidates: list[tuple[float, chess.Move, set[chess.Square]]] = []
    for move in board.legal_moves:
        expected = _changed_by_move(board, move)
        if len(expected & observed) < min(2, len(expected)):
            continue
        score = _score_expected_change(diff_scores, expected, observed)
        candidates.append((score, move, expected))
    candidates.sort(key=lambda item: item[0], reverse=True)
    return candidates


def detect_castling_move(
    board: chess.Board,
    diff_scores: dict[chess.Square, float],
    changed_names: tuple[str, ...],
    config: VideoConfig,
) -> MoveDecision | None:
    """Handle castling first because it changes four squares in a known pattern."""
    observed = _candidate_square_set(changed_names)
    castle_patterns = {
        chess.Move.from_uci("e1g1"): {"e1", "g1", "h1", "f1"},
        chess.Move.from_uci("e1c1"): {"e1", "c1", "a1", "d1"},
        chess.Move.from_uci("e8g8"): {"e8", "g8", "h8", "f8"},
        chess.Move.from_uci("e8c8"): {"e8", "c8", "a8", "d8"},
    }

    legal_castles = {move for move in board.legal_moves if board.is_castling(move)}
    for move, names in castle_patterns.items():
        if move not in legal_castles:
            continue
        expected = {chess.parse_square(name) for name in names}
        if len(expected & observed) < 3:
            continue
        score = _score_expected_change(diff_scores, expected, observed)
        if score >= config.min_move_score:
            return MoveDecision(
                status="accepted",
                message="Accepted explicit castling pattern with valid castling rights.",
                move_uci=move.uci(),
                san=board.san(move),
                score=score,
                margin=score,
                changed_squares=changed_names,
                candidate_squares=tuple(sorted(names)),
                candidate_moves=(move.uci(),),
            )
    return None


def _resolve_promotion_group(
    board: chess.Board,
    candidates: list[tuple[float, chess.Move, set[chess.Square]]],
    changed_names: tuple[str, ...],
) -> MoveDecision | None:
    promotions = [(score, move, expected) for score, move, expected in candidates if move.promotion]
    if not promotions:
        return None
    top_score = promotions[0][0]
    near_top = [(score, move, expected) for score, move, expected in promotions if top_score - score < 3.0]
    from_to = {(move.from_square, move.to_square) for _, move, _ in near_top}
    if len(from_to) != 1:
        return None

    queen = [item for item in near_top if item[1].promotion == chess.QUEEN]
    if not queen:
        return None
    score, move, _ = queen[0]
    return MoveDecision(
        status="accepted",
        message="Accepted legal promotion; queen chosen from same from/to promotion group.",
        move_uci=move.uci(),
        san=board.san(move),
        score=score,
        margin=0.0,
        changed_squares=changed_names,
        candidate_squares=changed_names,
        candidate_moves=tuple(move.uci() for _, move, _ in near_top),
    )


def infer_legal_move(
    board: chess.Board,
    diff_scores: dict[chess.Square, float],
    config: VideoConfig,
    threshold_multiplier: float = 3.0,
    pass_name: str = "pass3",
) -> MoveDecision:
    changed_names = changed_square_names(
        diff_scores,
        config.min_changed_squares,
        threshold_multiplier=threshold_multiplier,
    )
    if not changed_names:
        return MoveDecision(
            status="no_change",
            message="No confident board-state change detected.",
            pass_name=pass_name,
            rejection_reason="below_square_change_threshold",
        )

    castle = detect_castling_move(board, diff_scores, changed_names, config)
    if castle:
        return MoveDecision(**{**castle.__dict__, "pass_name": pass_name})

    changed_squares = _candidate_square_set(changed_names)
    candidates = _candidate_moves_for_observation(board, diff_scores, changed_squares)
    candidate_uci = tuple(move.uci() for _, move, _ in candidates[:8])

    if not candidates:
        return MoveDecision(
            status="unresolved",
            message="Visual changes did not match any legal move from the current board.",
            changed_squares=changed_names,
            candidate_squares=changed_names,
            candidate_moves=(),
            pass_name=pass_name,
            rejection_reason="no_legal_candidate",
        )

    promotion = _resolve_promotion_group(board, candidates, changed_names)
    if promotion:
        return MoveDecision(**{**promotion.__dict__, "pass_name": pass_name})

    best_score, best_move, _ = candidates[0]
    second_score = candidates[1][0] if len(candidates) > 1 else float("-inf")
    margin = best_score - second_score if np.isfinite(second_score) else best_score

    if best_score < config.min_move_score:
        return MoveDecision(
            status="unresolved",
            message=f"Best legal move score was too weak: {best_score:.2f}.",
            score=best_score,
            margin=margin,
            changed_squares=changed_names,
            candidate_squares=changed_names,
            candidate_moves=candidate_uci,
            pass_name=pass_name,
            rejection_reason="weak_score",
        )
    if len(candidates) > 1 and margin < config.confidence_margin:
        top = ", ".join(move.uci() for _, move, _ in candidates[:4])
        return MoveDecision(
            status="ambiguous",
            message=f"Multiple legal moves fit the change pattern: {top}.",
            score=best_score,
            margin=margin,
            changed_squares=changed_names,
            candidate_squares=changed_names,
            candidate_moves=candidate_uci,
            pass_name=pass_name,
            rejection_reason="multiple_legal_candidates",
        )

    san = board.san(best_move)
    return MoveDecision(
        status="accepted",
        message="Accepted legal move.",
        move_uci=best_move.uci(),
        san=san,
        score=best_score,
        margin=margin,
        changed_squares=changed_names,
        candidate_squares=changed_names,
        candidate_moves=candidate_uci,
        pass_name=pass_name,
    )
