from __future__ import annotations

import time
from pathlib import Path

import chess
import chess.pgn

from .debug import MoveLogger, UnresolvedLogger, prepare_output_paths, save_annotated, save_crop, write_summary
from .multipass import coarse_scan, refine_transition, repair_transition, resolve_transition
from .models import VideoConfig


def _write_pgn(path: Path, game: chess.pgn.Game) -> None:
    with path.open("w", encoding="utf-8") as handle:
        print(game, file=handle, end="\n\n")


def process_video(video_path: Path, output_dir: Path, debug_dir: Path, config: VideoConfig) -> Path:
    started_at = time.perf_counter()
    paths = prepare_output_paths(output_dir, debug_dir, video_path.stem)
    logger = MoveLogger(paths.logs_dir / "moves.csv")
    unresolved_logger = UnresolvedLogger(paths.logs_dir / "unresolved.json")
    board = chess.Board()
    game = chess.pgn.Game()
    game.headers["Event"] = "Chess video conversion"
    game.headers["Site"] = video_path.name
    game.headers["Result"] = "*"
    node = game

    pgn_path = paths.output_dir / f"{video_path.stem}.pgn"
    unresolved_count = 0
    accepted_count = 0
    castling_count = 0
    promotion_count = 0
    repair_pass_resolutions = 0
    transition_count = 0
    localization_confidence = 1.0
    board_detection_mode = "configured_crop" if config.crop is not None else "automatic"
    localization_reason = "configured crop"

    try:
        coarse_samples, transitions, extraction_state = coarse_scan(video_path, config)
        transition_count = len(transitions)
        board_detection_mode = extraction_state.mode
        localization_confidence = extraction_state.confidence
        localization_reason = extraction_state.reason

        if extraction_state.mode == "automatic" and extraction_state.debug_image is not None:
            name = "auto_localization.jpg"
            if localization_confidence < config.auto_localization_min_confidence:
                name = "auto_localization_low_confidence.jpg"
            if extraction_state.original_frame is not None:
                save_crop(paths.localization_dir / "original_frame.jpg", extraction_state.original_frame)
            if extraction_state.candidate_debug_image is not None:
                save_crop(paths.localization_dir / "candidate_board_boxes.jpg", extraction_state.candidate_debug_image)
            save_crop(paths.localization_dir / name, extraction_state.debug_image)
            if extraction_state.rectified_debug_image is not None:
                save_crop(paths.localization_dir / "rectified_board.jpg", extraction_state.rectified_debug_image)
            with (paths.localization_dir / "localization_score.txt").open("w", encoding="utf-8") as handle:
                handle.write(
                    f"mode={extraction_state.mode}\n"
                    f"confidence={localization_confidence:.6f}\n"
                    f"reason={localization_reason}\n"
                )

        for sample in coarse_samples[:: max(1, config.debug_sample_stride)]:
            save_crop(paths.crops_dir / f"frame_{sample.frame_index:07d}.jpg", sample.board_img)

        for idx, transition in enumerate(transitions):
            refined = refine_transition(video_path, transition, config, extraction_state)
            coarse_decision = resolve_transition(board, transition, config)
            refined_decision = resolve_transition(board, refined, config)

            if refined_decision.status == "accepted" and coarse_decision.status != "accepted":
                decision = refined_decision
                decision_transition = refined
            elif coarse_decision.status == "accepted" and refined_decision.status != "accepted":
                decision = coarse_decision
                decision_transition = transition
            elif refined_decision.status == "accepted" and coarse_decision.status == "accepted":
                refined_score = refined_decision.score or 0.0
                coarse_score = coarse_decision.score or 0.0
                decision = refined_decision if refined_score >= coarse_score else coarse_decision
                decision_transition = refined if refined_score >= coarse_score else transition
            elif refined_decision.status == "no_change":
                decision = coarse_decision
                decision_transition = transition
            else:
                decision = refined_decision
                decision_transition = refined

            if decision.status in {"ambiguous", "unresolved"}:
                repaired = repair_transition(video_path, board, decision_transition, config, extraction_state)
                if repaired is not None:
                    decision = repaired

            logger.write(idx, decision_transition.end.frame_index, decision_transition.end.timestamp_seconds, decision)

            if decision.status in {"accepted", "ambiguous", "unresolved"}:
                save_annotated(
                    paths.annotated_dir / f"frame_{decision_transition.end.frame_index:07d}_{decision.status}.jpg",
                    decision_transition.end.board_img,
                    decision,
                    config.white_bottom,
                )

            if decision.status == "accepted" and decision.move_uci:
                move = chess.Move.from_uci(decision.move_uci)
                if board.is_castling(move):
                    castling_count += 1
                if move.promotion:
                    promotion_count += 1
                if decision.repaired:
                    repair_pass_resolutions += 1
                node = node.add_variation(move)
                board.push(move)
                accepted_count += 1
            elif decision.status in {"ambiguous", "unresolved"}:
                unresolved_count += 1
                unresolved_logger.add(idx, decision_transition.end.frame_index, decision_transition.end.timestamp_seconds, decision)

        if unresolved_count:
            game.headers["ConversionStatus"] = f"Partial legal PGN; {unresolved_count} unresolved transition(s) omitted"
        else:
            game.headers["ConversionStatus"] = "Complete legal PGN from accepted transitions"
        game.headers["AcceptedMoves"] = str(accepted_count)

        _write_pgn(pgn_path, game)
        unresolved_logger.write()
        write_summary(
            paths,
            {
                "video": video_path.name,
                "board_detection_mode": board_detection_mode,
                "localization_confidence": round(localization_confidence, 6),
                "localization_reason": localization_reason,
                "moves_detected": transition_count,
                "legal_moves": accepted_count,
                "unresolved_count": unresolved_count,
                "castling_count": castling_count,
                "promotion_count": promotion_count,
                "repair_pass_resolutions": repair_pass_resolutions,
                "processing_time_seconds": round(time.perf_counter() - started_at, 3),
            },
        )
        return pgn_path
    finally:
        logger.close()
