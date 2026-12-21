"""
ファイル名: goban_recorder/processing/game_loop_worker.py
説明: カメラ等のフレームを受け取り、YOLO/CNN推論を経て GameLoopManager へ繋ぐパイプラインワーカー
      （手番 next_turn_color 最優先・1手一本化の検証と安全通知へ fix-up）
"""

import logging
from typing import List, Tuple, Dict, Any, Optional
import numpy as np
from PySide6.QtCore import QObject, Signal, Slot

from goban_recorder.processing.game_loop_manager import (
    evaluate_and_validate_move as _manager_evaluate_and_validate_move,
)

logger = logging.getLogger(__name__)


def evaluate_and_validate_move(
    prev_board: List[List[int]],
    curr_board: List[List[int]],
    expected_color: int,
    board_size: int = 19,
) -> Tuple[str, Dict[str, Any]]:
    """
    手番（expected_color）を最上位条件として、前後の盤面が正常な1手進行であるかを検証する。
    """
    return _manager_evaluate_and_validate_move(
        prev_board=prev_board,
        curr_board=curr_board,
        expected_color=expected_color,
        board_size=board_size,
    )


class GameLoopPipelineWorker(QObject):
    """
    カメラ映像などのフレームを受け取り、YOLO/CNNによる画像処理を経て
    GameLoopManager（コントローラー）へ繋ぐパイプライン。
    """
    status_updated = Signal(object, str)
    board_state_updated = Signal(list)

    def __init__(self, game_loop_controller, board_size: int = 19):
        super().__init__()
        self.controller = game_loop_controller
        self.board_size = board_size

        # 実際の推論エンジン・検出器
        self.inference_engine = None
        self.corner_detector = None
        self.stone_classifier = None

    def set_engines(self, inference_engine=None, corner_detector=None, stone_classifier=None):
        """YOLO検出器やCNN分類器、またはInferenceEngineを設定する"""
        self.inference_engine = inference_engine
        self.corner_detector = corner_detector
        self.stone_classifier = stone_classifier

    @Slot(np.ndarray)
    def process_incoming_frame(self, frame: np.ndarray):
        """
        カメラから新しいフレームが入ってきたときに呼ばれるメイン処理。
        """
        if not getattr(self.controller, "is_running", False):
            return

        try:
            # 1. YOLO等によるコーナー検出 & 透視変換（盤面切り出し）
            warped_board = self._detect_and_warp_board(frame)
            if warped_board is None:
                if hasattr(self.controller, "process_frame"):
                    self.controller.process_frame(None, None)
                self.status_updated.emit("NO_BOARD", "盤面を検出できませんでした。")
                return

            # 2. CNN等による19x19サンプリングと石の分類
            board_matrix = self._classify_board_stones(warped_board)
            if board_matrix is None:
                self.status_updated.emit("ERROR", "石の分類に失敗しました。")
                return

            # 3. Game Loop マネージャーへ渡して変化を評価（手番最優先・1手一本化）
            prev_moves = len(getattr(self.controller, "move_history", []))
            if hasattr(self.controller, "process_board_matrix"):
                self.controller.process_board_matrix(board_matrix)
            elif hasattr(self.controller, "process_frame"):
                self.controller.process_frame(warped_board, None)

            curr_moves = len(getattr(self.controller, "move_history", []))
            latest_board = getattr(self.controller, "current_board_state", board_matrix)

            if curr_moves > prev_moves:
                status = "NORMAL"
                message = f"{curr_moves}手目を確定しました。"
                self.board_state_updated.emit([row[:] for row in latest_board])
            elif getattr(self.controller, "last_invalid_context", None) is not None:
                ctx = self.controller.last_invalid_context
                if ctx.get("move_count") == curr_moves and ctx.get("curr_board") == board_matrix:
                    status = "INVALID"
                    message = ctx.get("reason", "手番/ルール不整合")
                else:
                    status = "NO_CHANGE"
                    message = "盤面変化なし"
            else:
                status = "NO_CHANGE"
                message = "盤面変化なし"

            # 4. 結果をUI側に通知
            self.status_updated.emit(status, message)

        except Exception as e:
            logger.error(f"Error in GameLoopPipeline: {e}", exc_info=True)
            self.status_updated.emit("ERROR", f"処理エラー: {e}")

    def _detect_and_warp_board(self, frame: np.ndarray) -> Optional[np.ndarray]:
        """
        YOLOコーナー検出器を用いた台形補正（Perspective Transform）
        """
        if self.inference_engine and hasattr(self.inference_engine, "detect_corners_and_warp"):
            return self.inference_engine.detect_corners_and_warp(frame)

        if self.corner_detector and hasattr(self.corner_detector, "detect"):
            corners = self.corner_detector.detect(frame)
            if corners is not None and len(corners) == 4:
                from goban_recorder.utils.image_utils import warp_perspective
                return warp_perspective(frame, corners)
            return None

        return frame

    def _classify_board_stones(self, warped_board: np.ndarray) -> Optional[List[List[int]]]:
        """
        CNN分類器を用いた19x19交点の石の判定（0:空, 1:黒, 2:白）
        """
        if self.inference_engine and hasattr(self.inference_engine, "classify_board"):
            return self.inference_engine.classify_board(warped_board)

        if self.inference_engine and hasattr(self.inference_engine, "predict"):
            return self.inference_engine.predict(warped_board)

        if self.stone_classifier and hasattr(self.stone_classifier, "predict_board"):
            return self.stone_classifier.predict_board(warped_board)

        current_state = getattr(self.controller, "current_board_state", None)
        return [row[:] for row in current_state] if current_state is not None else None
    