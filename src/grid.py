from __future__ import annotations

import cv2
import numpy as np
import chess

from .models import BoardGrid


def detect_board_grid(crop, white_bottom: bool = True) -> BoardGrid:
    """Find a square board inside the crop; fall back to the largest centered square."""
    height, width = crop.shape[:2]
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blurred, 50, 150)
    contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    best: tuple[int, int, int] | None = None
    best_area = 0
    for contour in contours:
        x, y, w, h = cv2.boundingRect(contour)
        if w < min(width, height) * 0.35 or h < min(width, height) * 0.35:
            continue
        ratio = w / float(h)
        if not 0.85 <= ratio <= 1.15:
            continue
        area = w * h
        if area > best_area:
            size = min(w, h)
            best = (x, y, size)
            best_area = area

    if best is None:
        size = min(width, height)
        return BoardGrid((width - size) // 2, (height - size) // 2, size, white_bottom)

    return BoardGrid(best[0], best[1], best[2], white_bottom)


def extract_board(crop, grid: BoardGrid):
    return crop[grid.y : grid.y + grid.size, grid.x : grid.x + grid.size].copy()


def square_to_cell(square: chess.Square, white_bottom: bool) -> tuple[int, int]:
    file_idx = chess.square_file(square)
    rank_idx = chess.square_rank(square)
    if white_bottom:
        return 7 - rank_idx, file_idx
    return rank_idx, 7 - file_idx


def cell_to_square(row: int, col: int, white_bottom: bool) -> chess.Square:
    if white_bottom:
        return chess.square(col, 7 - row)
    return chess.square(7 - col, row)


def split_squares(board_img) -> list[np.ndarray]:
    height, width = board_img.shape[:2]
    square_h = height / 8.0
    square_w = width / 8.0
    squares = []
    for row in range(8):
        for col in range(8):
            y0 = int(round(row * square_h))
            y1 = int(round((row + 1) * square_h))
            x0 = int(round(col * square_w))
            x1 = int(round((col + 1) * square_w))
            squares.append(board_img[y0:y1, x0:x1])
    return squares


def square_diff_scores(previous_board, current_board, white_bottom: bool) -> dict[chess.Square, float]:
    prev_squares = split_squares(previous_board)
    curr_squares = split_squares(current_board)
    scores: dict[chess.Square, float] = {}
    for row in range(8):
        for col in range(8):
            idx = row * 8 + col
            prev = cv2.resize(prev_squares[idx], (40, 40), interpolation=cv2.INTER_AREA)
            curr = cv2.resize(curr_squares[idx], (40, 40), interpolation=cv2.INTER_AREA)
            diff = cv2.absdiff(
                cv2.cvtColor(prev, cv2.COLOR_BGR2GRAY),
                cv2.cvtColor(curr, cv2.COLOR_BGR2GRAY),
            )
            square = cell_to_square(row, col, white_bottom)
            scores[square] = float(np.mean(diff))
    return scores


def changed_square_names(
    scores: dict[chess.Square, float],
    min_count: int,
    threshold_multiplier: float = 3.0,
) -> tuple[str, ...]:
    """Return the strongest changed squares using a robust median/MAD threshold."""
    values = np.array(list(scores.values()), dtype=np.float32)
    median = float(np.median(values))
    mad = float(np.median(np.abs(values - median)))
    threshold = max(8.0, median + threshold_multiplier * max(mad, 1.0))
    changed = [sq for sq, score in scores.items() if score >= threshold]
    changed.sort(key=lambda sq: scores[sq], reverse=True)
    if len(changed) < min_count:
        return ()
    return tuple(chess.square_name(sq) for sq in changed[:8])


def board_change_score(previous_board, current_board, white_bottom: bool) -> float:
    scores = square_diff_scores(previous_board, current_board, white_bottom)
    values = np.array(list(scores.values()), dtype=np.float32)
    # A normal move changes two squares; castling/en-passant can change more.
    # Mean of the top four square diffs catches local moves without letting one
    # cursor/compression artifact dominate the detector.
    top_count = min(4, len(values))
    return float(np.mean(np.sort(values)[-top_count:]))


def median_board_image(board_images: list[np.ndarray]) -> np.ndarray:
    """Build a deterministic smoothed board image from neighboring frames."""
    if not board_images:
        raise ValueError("Cannot smooth an empty board image list.")
    stack = np.stack(board_images, axis=0).astype(np.float32)
    return np.median(stack, axis=0).astype(np.uint8)
