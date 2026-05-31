from __future__ import annotations

import cv2
import numpy as np

from .models import BoardLocalization


def _order_points(points: np.ndarray) -> np.ndarray:
    pts = points.reshape(4, 2).astype(np.float32)
    sums = pts.sum(axis=1)
    diffs = np.diff(pts, axis=1).reshape(4)
    ordered = np.zeros((4, 2), dtype=np.float32)
    ordered[0] = pts[np.argmin(sums)]
    ordered[2] = pts[np.argmax(sums)]
    ordered[1] = pts[np.argmin(diffs)]
    ordered[3] = pts[np.argmax(diffs)]
    return ordered


def _warp_board(frame, corners: np.ndarray, output_size: int) -> tuple[np.ndarray, np.ndarray]:
    ordered = _order_points(corners)
    target = np.array(
        [
            [0, 0],
            [output_size - 1, 0],
            [output_size - 1, output_size - 1],
            [0, output_size - 1],
        ],
        dtype=np.float32,
    )
    transform = cv2.getPerspectiveTransform(ordered, target)
    warped = cv2.warpPerspective(frame, transform, (output_size, output_size))
    return warped, transform


def apply_localization_transform(frame, transform, output_size: int) -> np.ndarray:
    """Reuse a previously detected perspective transform on another frame."""
    return cv2.warpPerspective(frame, transform, (output_size, output_size))


def _grid_score(board_img) -> float:
    """Score repeated grid lines in a rectified board candidate."""
    gray = cv2.cvtColor(board_img, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(cv2.GaussianBlur(gray, (3, 3), 0), 40, 120)
    h, w = edges.shape
    vertical = edges.mean(axis=0)
    horizontal = edges.mean(axis=1)

    hits = 0
    total = 0
    band = max(2, w // 160)
    for i in range(1, 8):
        x = int(round(i * w / 8))
        y = int(round(i * h / 8))
        v0, v1 = max(0, x - band), min(w, x + band + 1)
        h0, h1 = max(0, y - band), min(h, y + band + 1)
        total += 2
        if float(np.max(vertical[v0:v1])) > float(np.percentile(vertical, 75)):
            hits += 1
        if float(np.max(horizontal[h0:h1])) > float(np.percentile(horizontal, 75)):
            hits += 1
    return hits / max(total, 1)


def _candidate_confidence(frame_shape, corners: np.ndarray, board_img) -> float:
    height, width = frame_shape[:2]
    area = abs(cv2.contourArea(corners.astype(np.float32)))
    frame_area = max(1.0, float(width * height))
    area_score = min(1.0, area / (frame_area * 0.18))

    ordered = _order_points(corners)
    lengths = [
        np.linalg.norm(ordered[1] - ordered[0]),
        np.linalg.norm(ordered[2] - ordered[1]),
        np.linalg.norm(ordered[2] - ordered[3]),
        np.linalg.norm(ordered[3] - ordered[0]),
    ]
    min_len = max(1.0, min(lengths))
    square_score = min_len / max(lengths)
    grid = _grid_score(board_img)
    return float(0.35 * area_score + 0.30 * square_score + 0.35 * grid)


def _annotate(frame, corners: np.ndarray | None, confidence: float, reason: str) -> np.ndarray:
    annotated = frame.copy()
    color = (0, 255, 0) if confidence >= 0.45 else (0, 165, 255)
    if corners is not None:
        pts = _order_points(corners).astype(np.int32)
        cv2.polylines(annotated, [pts], isClosed=True, color=color, thickness=3)
    label = f"auto board confidence={confidence:.3f} {reason}"
    cv2.putText(annotated, label, (12, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2, cv2.LINE_AA)
    return annotated


def _annotate_candidates(frame, candidates: list[tuple[float, np.ndarray]]) -> np.ndarray:
    """Draw top board candidates so localization choices are auditable."""
    annotated = frame.copy()
    for rank, (confidence, corners) in enumerate(sorted(candidates, key=lambda item: item[0], reverse=True)[:12], 1):
        color = (0, 255, 0) if rank == 1 else (0, 180, 255)
        pts = _order_points(corners).astype(np.int32)
        cv2.polylines(annotated, [pts], isClosed=True, color=color, thickness=2 if rank > 1 else 4)
        x, y = pts[0]
        cv2.putText(
            annotated,
            f"{rank}:{confidence:.2f}",
            (int(x) + 4, int(y) + 22),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            color,
            2,
            cv2.LINE_AA,
        )
    return annotated


def localize_board(frame, output_size: int = 720) -> BoardLocalization:
    """Deterministically find and rectify the most board-like square region."""
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blurred, 50, 150)
    edges = cv2.dilate(edges, np.ones((3, 3), dtype=np.uint8), iterations=1)
    contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    best: tuple[float, np.ndarray, np.ndarray, np.ndarray] | None = None
    candidates: list[tuple[float, np.ndarray]] = []
    frame_area = frame.shape[0] * frame.shape[1]

    def consider(corners: np.ndarray) -> None:
        nonlocal best
        warped, transform = _warp_board(frame, corners, output_size)
        confidence = _candidate_confidence(frame.shape, corners.reshape(4, 2), warped)
        candidates.append((confidence, corners.reshape(4, 2)))
        if best is None or confidence > best[0]:
            best = (confidence, corners.reshape(4, 2), warped, transform)

    for contour in contours:
        area = cv2.contourArea(contour)
        if area < frame_area * 0.03:
            continue
        perimeter = cv2.arcLength(contour, True)
        approx = cv2.approxPolyDP(contour, 0.03 * perimeter, True)
        if len(approx) != 4 or not cv2.isContourConvex(approx):
            continue

        x, y, w, h = cv2.boundingRect(approx)
        ratio = w / float(max(1, h))
        if not 0.65 <= ratio <= 1.45:
            continue

        consider(approx.reshape(4, 2))

    # Some 2D board panels touch the frame edge, so their outer border is not a
    # closed contour. Scan large axis-aligned squares and let grid cues choose.
    height, width = frame.shape[:2]
    max_size = min(width, height)
    for scale in (1.0, 0.9, 0.8, 0.7):
        size = int(max_size * scale)
        if size < max_size * 0.45:
            continue
        step = max(16, size // 12)
        for y in range(0, max(1, height - size + 1), step):
            for x in range(0, max(1, width - size + 1), step):
                corners = np.array(
                    [[x, y], [x + size - 1, y], [x + size - 1, y + size - 1], [x, y + size - 1]],
                    dtype=np.float32,
                )
                consider(corners)
        if height >= size and width >= size:
            y = height - size
            x = width - size
            corners = np.array(
                [[x, y], [x + size - 1, y], [x + size - 1, y + size - 1], [x, y + size - 1]],
                dtype=np.float32,
            )
            consider(corners)

    if best is None:
        reason = "no_quadrilateral_candidate"
        size = min(frame.shape[:2])
        x = (frame.shape[1] - size) // 2
        y = (frame.shape[0] - size) // 2
        board_img = frame[y : y + size, x : x + size].copy()
        board_img = cv2.resize(board_img, (output_size, output_size), interpolation=cv2.INTER_AREA)
        return BoardLocalization(
            board_img=board_img,
            confidence=0.0,
            annotated_frame=_annotate(frame, None, 0.0, reason),
            candidate_frame=_annotate_candidates(frame, candidates),
            candidate_scores=tuple((score, corners.tolist()) for score, corners in candidates[:12]),
            reason=reason,
        )

    confidence, corners, board_img, transform = best
    reason = "ok" if confidence >= 0.45 else "low_confidence"
    return BoardLocalization(
        board_img=board_img,
        confidence=confidence,
        corners=corners,
        transform=transform,
        annotated_frame=_annotate(frame, corners, confidence, reason),
        candidate_frame=_annotate_candidates(frame, candidates),
        candidate_scores=tuple((score, candidate.tolist()) for score, candidate in sorted(candidates, key=lambda item: item[0], reverse=True)[:12]),
        reason=reason,
    )
