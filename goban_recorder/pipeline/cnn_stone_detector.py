"""
ファイル名: goban_recorder/pipeline/cnn_stone_detector.py
説明: Android版（CnnStoneDetector.kt）と同一の幾何クランプ、TFLite推論、
      光飛び対策安全フィルタを実装したCNN石検出器（361パッチ一括推論・前処理高速化版）
"""

import numpy as np
import cv2
import tensorflow as tf
import threading
from typing import List, Tuple, Optional


class CnnStoneDetector:
    def __init__(self, model_path: Optional[str] = None, interpreter: Optional[tf.lite.Interpreter] = None):
        # パッチ設定（60x60px、半径30px）
        self.patch_size = 60
        self.patch_radius = 30
        self.confidence_threshold = 0.80

        # クラスインデックス定義（INDEX_EMPTY=0, INDEX_BLACK=1, INDEX_WHITE=2）
        self.INDEX_EMPTY = 0
        self.INDEX_BLACK = 1
        self.INDEX_WHITE = 2

        # スレッド競合を防ぐための排他ロック
        self._lock = threading.Lock()

        # バッチ推論管理
        self._batch_ready: bool = False
        self._batch_size: int = 361
        self._fixed_batch_one: bool = False

        # TFLite Interpreter の初期化
        if interpreter is not None:
            self.interpreter = interpreter
        elif model_path is not None:
            self.interpreter = tf.lite.Interpreter(model_path=str(model_path))
            self.interpreter.allocate_tensors()
        else:
            self.interpreter = None

        if self.interpreter is not None:
            self.input_details = self.interpreter.get_input_details()
            self.output_details = self.interpreter.get_output_details()
            self._prepare_batch_interpreter(self._batch_size)

    def _prepare_batch_interpreter(self, batch_count: int) -> bool:
        """入力テンソル形状を確認し、361枚一括推論が可能ならリサイズして確保する。"""
        if self.interpreter is None or self._fixed_batch_one:
            return False
        if self._batch_ready and self._batch_size == batch_count:
            return True

        try:
            in_detail = self.interpreter.get_input_details()[0]
            shape = in_detail.get("shape")
            if shape is None or len(shape) != 4:
                self._fixed_batch_one = True
                return False

            _, h, w, c = int(shape[0]), int(shape[1]), int(shape[2]), int(shape[3])
            if h != self.patch_size or w != self.patch_size:
                self._fixed_batch_one = True
                return False

            input_index = in_detail["index"]
            self.interpreter.resize_tensor_input(input_index, [batch_count, h, w, c], strict=False)
            self.interpreter.allocate_tensors()
            self.input_details = self.interpreter.get_input_details()
            self.output_details = self.interpreter.get_output_details()

            out_shape = self.output_details[0].get("shape")
            if out_shape is not None and len(out_shape) >= 2 and int(out_shape[0]) == batch_count:
                self._batch_ready = True
                self._batch_size = batch_count
                print(f"[CnnStoneDetector] ⚡ 361パッチ一括推論を有効化しました (input={[batch_count, h, w, c]})")
                return True

            # 出力バッチ次元が追従しない場合は 1枚ずつ推論へ戻す
            self.interpreter.resize_tensor_input(input_index, [1, h, w, c], strict=False)
            self.interpreter.allocate_tensors()
            self.input_details = self.interpreter.get_input_details()
            self.output_details = self.interpreter.get_output_details()
            self._fixed_batch_one = True
            self._batch_ready = False
            print("[CnnStoneDetector] ℹ モデルが単一バッチ固定のため、1枚ずつ推論モードを使用します。")
            return False
        except Exception as e:
            try:
                in_detail = self.interpreter.get_input_details()[0]
                shape = in_detail.get("shape")
                if shape is not None and len(shape) == 4:
                    self.interpreter.resize_tensor_input(
                        in_detail["index"], [1, int(shape[1]), int(shape[2]), int(shape[3])], strict=False
                    )
                    self.interpreter.allocate_tensors()
                    self.input_details = self.interpreter.get_input_details()
                    self.output_details = self.interpreter.get_output_details()
            except Exception:
                pass
            self._fixed_batch_one = True
            self._batch_ready = False
            print(f"[CnnStoneDetector] ℹ 一括推論リサイズを見送り、通常推論へ切替: {e}")
            return False

    def _extract_all_patches_rgb_float(
        self, rectified_mat: np.ndarray, geometry_grid: List[List[Tuple[int, int]]]
    ) -> Tuple[List[int], List[np.ndarray]]:
        """
        盤面全体を1回だけ RGB float32 (0..1) へ変換し、19x19全交点から
        60x60px パッチを一括切り出して (有効インデックス一覧, パッチ配列一覧) を返す。
        """
        max_rows, max_cols = rectified_mat.shape[:2]
        if max_rows < self.patch_size or max_cols < self.patch_size:
            return [], []

        rgb_full = cv2.cvtColor(rectified_mat, cv2.COLOR_BGR2RGB).astype(np.float32) * (1.0 / 255.0)
        max_x1 = max_cols - self.patch_size
        max_y1 = max_rows - self.patch_size
        p_size = self.patch_size
        p_rad = self.patch_radius

        valid_indices: List[int] = []
        valid_tensors: List[np.ndarray] = []

        for row in range(19):
            row_pts = geometry_grid[row]
            for col in range(19):
                x, y = row_pts[col]
                sx1 = x - p_rad
                if sx1 < 0:
                    sx1 = 0
                elif sx1 > max_x1:
                    sx1 = max_x1

                sy1 = y - p_rad
                if sy1 < 0:
                    sy1 = 0
                elif sy1 > max_y1:
                    sy1 = max_y1

                patch = rgb_full[sy1:sy1 + p_size, sx1:sx1 + p_size]
                if patch.shape[0] == p_size and patch.shape[1] == p_size:
                    valid_indices.append(row * 19 + col)
                    valid_tensors.append(patch)

        return valid_indices, valid_tensors

    def _run_batch_inference_locked(self, batch_tensor: np.ndarray) -> Optional[np.ndarray]:
        """(361, 60, 60, 3) の float32 テンソルを 1回の invoke() で推論する。"""
        try:
            in_detail = self.input_details[0]
            out_detail = self.output_details[0]
            tensor_data = batch_tensor

            if in_detail["dtype"] == np.uint8:
                tensor_data = np.clip(batch_tensor * 255.0, 0, 255).astype(np.uint8)
            elif in_detail["dtype"] == np.float16:
                tensor_data = batch_tensor.astype(np.float16)

            self.interpreter.set_tensor(in_detail["index"], tensor_data)
            self.interpreter.invoke()
            raw_out = self.interpreter.get_tensor(out_detail["index"])

            if out_detail["dtype"] == np.uint8:
                q_scale, q_zp = out_detail.get("quantization", (0.0, 0))
                if q_scale:
                    raw_out = (raw_out.astype(np.float32) - q_zp) * q_scale
                else:
                    raw_out = raw_out.astype(np.float32) / 255.0
            else:
                raw_out = raw_out.astype(np.float32)

            if raw_out.ndim == 2 and raw_out.shape[0] == 361:
                return raw_out.reshape(19, 19, -1)[:, :, :3]
            if raw_out.ndim == 3 and raw_out.shape[0] == 361:
                return raw_out[:, :3].reshape(19, 19, 3)
            return None
        except Exception as e:
            print(f"[CnnStoneDetector] 一括推論エラー（単一推論へ切替）: {e}")
            self._batch_ready = False
            self._fixed_batch_one = True
            return None

    def predict_probabilities(
        self, rectified_mat: np.ndarray, geometry_grid: List[List[Tuple[int, int]]]
    ) -> np.ndarray:
        """19x19全交点の確率分布 [19][19][3] を算出する。"""
        prob_grid = np.zeros((19, 19, 3), dtype=np.float32)
        prob_grid[:, :, 0] = 1.0

        if self.interpreter is None or rectified_mat is None or rectified_mat.size == 0:
            return prob_grid

        valid_indices, valid_tensors = self._extract_all_patches_rgb_float(rectified_mat, geometry_grid)
        if not valid_tensors:
            return prob_grid

        with self._lock:
            if len(valid_tensors) == 361 and self._prepare_batch_interpreter(361):
                batch_arr = np.asarray(valid_tensors, dtype=np.float32)
                batch_probs = self._run_batch_inference_locked(batch_arr)
                if batch_probs is not None:
                    return batch_probs

            for idx, norm_patch in zip(valid_indices, valid_tensors):
                r = idx // 19
                c = idx % 19
                prob_grid[r][c] = self._run_inference_probs_locked(norm_patch)

        return prob_grid

    def _run_inference_probs_locked(self, norm_rgb_patch: np.ndarray) -> np.ndarray:
        """単一パッチ（60x60px, 正規化済みRGB float32）に対するTFLite推論を実行。"""
        try:
            in_detail = self.input_details[0]
            out_detail = self.output_details[0]

            input_tensor = np.expand_dims(norm_rgb_patch, axis=0)
            if in_detail["dtype"] == np.uint8:
                input_tensor = np.clip(input_tensor * 255.0, 0, 255).astype(np.uint8)
            elif in_detail["dtype"] == np.float16:
                input_tensor = input_tensor.astype(np.float16)

            self.interpreter.set_tensor(in_detail["index"], input_tensor)
            self.interpreter.invoke()
            output_data = self.interpreter.get_tensor(out_detail["index"])[0]

            if out_detail["dtype"] == np.uint8:
                q_scale, q_zp = out_detail.get("quantization", (0.0, 0))
                if q_scale:
                    output_data = (output_data.astype(np.float32) - q_zp) * q_scale
                else:
                    output_data = output_data.astype(np.float32) / 255.0
            else:
                output_data = output_data.astype(np.float32)

            return output_data[:3]
        except Exception as e:
            print(f"[CnnStoneDetector] 推論実行エラー: {e}")
            return np.array([1.0, 0.0, 0.0], dtype=np.float32)

    def aggregate_inferences(
        self, frame_probs_list: List[np.ndarray]
    ) -> Tuple[List[List[int]], List[List[bool]]]:
        """確率分布から最終的な盤面状態（石の色・確信度）を決定する（光飛び対策安全フィルタ維持）。"""
        board_layout = [[0 for _ in range(19)] for _ in range(19)]
        certainty_layout = [[True for _ in range(19)] for _ in range(19)]

        if not frame_probs_list:
            return board_layout, certainty_layout

        probs_map = frame_probs_list[0]

        for row in range(19):
            for col in range(19):
                probs = probs_map[row][col]

                max_index = int(np.argmax(probs))
                max_val = float(probs[max_index])
                winning_class = max_index

                # 光飛び対策安全フィルタ：偽白石防止
                if winning_class == self.INDEX_WHITE and max_val < self.confidence_threshold:
                    winning_class = self.INDEX_EMPTY

                predicted_color = winning_class

                # 光飛び対策安全フィルタ：黒石ハイライト補正
                if winning_class == self.INDEX_EMPTY:
                    is_certain = True
                elif winning_class == self.INDEX_BLACK:
                    white_score = float(probs[self.INDEX_WHITE])
                    is_certain = (max_val >= self.confidence_threshold) or (white_score < 0.05)
                else:
                    is_certain = (max_val >= self.confidence_threshold)

                board_layout[row][col] = predicted_color
                certainty_layout[row][col] = is_certain

        return board_layout, certainty_layout

    def detect_stones(
        self, rectified_mat: np.ndarray, geometry_grid: List[List[Tuple[int, int]]]
    ) -> Tuple[List[List[int]], List[List[bool]]]:
        """単一フレーム解析エントリーポイント。"""
        single_probs = self.predict_probabilities(rectified_mat, geometry_grid)
        return self.aggregate_inferences([single_probs])
    