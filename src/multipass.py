from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path

import chess

from .grid import (
    board_change_score,
    detect_board_grid,
    extract_board,
    median_board_image,
    square_diff_scores,
)
from .inference import infer_legal_move
from .localization import apply_localization_transform, localize_board
from .models import BoardExtractionState, BoardGrid, BoardSample, Transition, VideoConfig
from .video import crop_frame, iter_frames_by_stride, read_frame_window, video_fps


def _default_coarse_stride(video_path: Path, config: VideoConfig) -> int:
    if config.coarse_frame_stride:
        return max(1, config.coarse_frame_stride)
    fps = video_fps(video_path)
    return max(1, int(round(fps * config.sample_interval_seconds)))


def extract_board_samples(
    frames: Iterable,
    config: VideoConfig,
    state: BoardExtractionState | None = None,
) -> tuple[list[BoardSample], BoardExtractionState]:
    samples: list[BoardSample] = []
    current_state = state
    for sample_index, frame in enumerate(frames):
        if config.crop is not None:
            crop = crop_frame(frame.frame, config.crop)
            current_grid = current_state.grid if current_state else None
            if current_grid is None or not config.stable_grid:
                current_grid = detect_board_grid(crop, config.white_bottom)
            board_img = extract_board(crop, current_grid)
            current_state = BoardExtractionState(
                mode="configured_crop",
                confidence=1.0,
                grid=current_grid,
                output_size=current_grid.size,
                reason="configured crop",
            )
        else:
            can_reuse_transform = (
                current_state is not None
                and current_state.transform is not None
                and config.stable_grid
            )
            if can_reuse_transform:
                board_img = apply_localization_transform(
                    frame.frame,
                    current_state.transform,
                    current_state.output_size,
                )
            else:
                localization = localize_board(frame.frame, config.auto_localization_output_size)
                board_img = localization.board_img
                current_state = BoardExtractionState(
                    mode="automatic",
                    confidence=localization.confidence,
                    transform=localization.transform,
                    output_size=config.auto_localization_output_size,
                    reason=localization.reason,
                    debug_image=localization.annotated_frame,
                    original_frame=frame.frame.copy(),
                    candidate_debug_image=localization.candidate_frame,
                    rectified_debug_image=localization.board_img,
                )
        samples.append(BoardSample(sample_index, frame.index, frame.timestamp_seconds, board_img))

    if current_state is None:
        raise RuntimeError("No board samples could be extracted.")
    return samples, current_state


def find_stable_transitions(samples: list[BoardSample], config: VideoConfig, pass_name: str) -> list[Transition]:
    """Pass 1 detector: find board changes that remain stable afterward."""
    transitions: list[Transition] = []
    stable_needed = max(1, config.stable_frames_required)
    i = 1
    while i < len(samples):
        before = samples[i - 1]
        after = samples[i]
        score = board_change_score(before.board_img, after.board_img, config.white_bottom)
        if score < config.change_threshold:
            i += 1
            continue

        stable_count = 0
        for j in range(i + 1, min(len(samples), i + 1 + stable_needed)):
            next_score = board_change_score(after.board_img, samples[j].board_img, config.white_bottom)
            if next_score < config.change_threshold:
                stable_count += 1

        if stable_count >= stable_needed or i + stable_needed >= len(samples):
            transitions.append(Transition(before, after, pass_name, stable_count))
            i += stable_needed + 1
        else:
            # Single-frame flicker or cursor/overlay noise; skip it.
            i += 1
    return transitions


def coarse_scan(video_path: Path, config: VideoConfig) -> tuple[list[BoardSample], list[Transition], BoardExtractionState]:
    stride = _default_coarse_stride(video_path, config)
    samples, state = extract_board_samples(iter_frames_by_stride(video_path, stride), config)
    return samples, find_stable_transitions(samples, config, "pass1_coarse"), state


def refine_transition(video_path: Path, transition: Transition, config: VideoConfig, state: BoardExtractionState) -> Transition:
    """Pass 2 detector: search a tighter window at a smaller stride."""
    fps = video_fps(video_path)
    radius = int(round(fps * config.refine_window_seconds))
    raw_frames = read_frame_window(video_path, transition.end.frame_index, radius, config.refine_frame_stride)
    if len(raw_frames) < 2:
        return transition
    samples, _ = extract_board_samples(raw_frames, config, state)
    refined = find_stable_transitions(samples, config, "pass2_refined")
    if not refined:
        return transition

    # Choose the strongest local transition in the window.
    return max(
        refined,
        key=lambda item: board_change_score(item.start.board_img, item.end.board_img, config.white_bottom),
    )


def resolve_transition(board: chess.Board, transition: Transition, config: VideoConfig) -> object:
    """Pass 3 resolver: compare observed changed squares with all legal moves."""
    diff_scores = square_diff_scores(transition.start.board_img, transition.end.board_img, config.white_bottom)
    return infer_legal_move(board, diff_scores, config, pass_name=transition.pass_name)


def repair_transition(
    video_path: Path,
    board: chess.Board,
    transition: Transition,
    config: VideoConfig,
    state: BoardExtractionState,
) -> object:
    """Repair pass: smooth nearby frames and retry several thresholds."""
    fps = video_fps(video_path)
    radius = int(round(fps * config.repair_window_seconds))
    raw_frames = read_frame_window(video_path, transition.end.frame_index, radius, config.refine_frame_stride)
    if len(raw_frames) < 4:
        return None

    samples, _ = extract_board_samples(raw_frames, config, state)
    best = None
    best_score = float("-inf")

    split_scores = []
    for i in range(1, len(samples) - 1):
        split_scores.append(
            (
                board_change_score(samples[i - 1].board_img, samples[i].board_img, config.white_bottom),
                i,
            )
        )
    split_scores.sort(reverse=True)

    for _, i in split_scores[: max(1, config.max_repair_splits)]:
        before_imgs = [sample.board_img for sample in samples[max(0, i - 3) : i]]
        after_imgs = [sample.board_img for sample in samples[i : min(len(samples), i + 3)]]
        if len(before_imgs) < 2 or len(after_imgs) < 2:
            continue
        before = median_board_image(before_imgs)
        after = median_board_image(after_imgs)
        diff_scores = square_diff_scores(before, after, config.white_bottom)
        for multiplier in config.threshold_multipliers:
            decision = infer_legal_move(
                board,
                diff_scores,
                config,
                threshold_multiplier=multiplier,
                pass_name="repair",
            )
            score = decision.score if decision.score is not None else float("-inf")
            if decision.status == "accepted" and score > best_score:
                best = decision
                best_score = score

    if best is None:
        return None

    return type(best)(
        **{
            **best.__dict__,
            "message": f"Repaired after temporal smoothing and threshold search. {best.message}",
            "repaired": True,
        }
    )
