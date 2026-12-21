"""
ファイル名: goban_recorder/processing/game_loop_manager.py
説明: 確定済み基準盤面との比較、手番（next_turn_color）最優先の1手検証、
      および囲碁ルール（打ち上げ）整合チェックによる基準盤面更新を行うメインループ管理
      （上下辺に絡む不整合のみ最大2フレーム保留、左右端は除外）
"""

import logging
from collections import deque
from typing import List, Tuple, Dict, Any, Optional, Set
from PySide6.QtCore import QObject, Signal

logger = logging.getLogger(__name__)


def _get_group_and_liberties(
    board: List[List[int]], start_r: int, start_c: int, board_size: int = 19
) -> Tuple[Set[Tuple[int, int]], int]:
    """指定座標の石と連結する同色の連（グループ）および呼吸点（空点）の数を返す。"""
    color = board[start_r][start_c]
    if color == 0:
        return set(), 0

    visited: Set[Tuple[int, int]] = {(start_r, start_c)}
    liberties: Set[Tuple[int, int]] = set()
    queue = deque([(start_r, start_c)])
    directions = [(-1, 0), (1, 0), (0, -1), (0, 1)]

    while queue:
        r, c = queue.popleft()
        for dr, dc in directions:
            nr, nc = r + dr, c + dc
            if 0 <= nr < board_size and 0 <= nc < board_size:
                val = board[nr][nc]
                if val == 0:
                    liberties.add((nr, nc))
                elif val == color and (nr, nc) not in visited:
                    visited.add((nr, nc))
                    queue.append((nr, nc))

    return visited, len(liberties)


def simulate_move_and_captures(
    base_board: List[List[int]], row: int, col: int, color: int, board_size: int = 19
) -> Tuple[bool, List[Tuple[int, int]], List[List[int]], str]:
    """
    確定済み基準盤面 base_board の (row, col) に color (1:黒, 2:白) を仮着手し、
    囲碁のルールに従って打ち上げられる相手石と、適用後の新盤面を返す。
    """
    if not (0 <= row < board_size and 0 <= col < board_size):
        return False, [], base_board, "盤面範囲外の座標です。"

    if base_board[row][col] != 0:
        return False, [], base_board, "すでに石が存在する交点です。"

    next_board = [r[:] for r in base_board]
    next_board[row][col] = color

    opponent_color = 2 if color == 1 else 1
    directions = [(-1, 0), (1, 0), (0, -1), (0, 1)]
    captured_set: Set[Tuple[int, int]] = set()

    for dr, dc in directions:
        nr, nc = row + dr, col + dc
        if 0 <= nr < board_size and 0 <= nc < board_size:
            if next_board[nr][nc] == opponent_color and (nr, nc) not in captured_set:
                group, libs = _get_group_and_liberties(next_board, nr, nc, board_size)
                if libs == 0:
                    captured_set.update(group)

    for cr, cc in captured_set:
        next_board[cr][cc] = 0

    _, own_libs = _get_group_and_liberties(next_board, row, col, board_size)
    if own_libs == 0:
        return False, [], base_board, "自殺手（着手禁止点）です。"

    captured_list = sorted(list(captured_set))
    return True, captured_list, next_board, ""


def compute_board_diff(
    prev_board: List[List[int]], curr_board: List[List[int]], board_size: int = 19
) -> Tuple[
    List[Tuple[int, int, int]],
    List[Tuple[int, int, int]],
    List[Tuple[int, int, int, int]],
]:
    """2つの盤面を比較し、(追加石, 除去石, 色反転石) を返す純粋関数。"""
    added_stones: List[Tuple[int, int, int]] = []
    removed_stones: List[Tuple[int, int, int]] = []
    changed_color_stones: List[Tuple[int, int, int, int]] = []

    for r in range(board_size):
        for c in range(board_size):
            p = prev_board[r][c]
            curr = curr_board[r][c]

            if p == 0 and curr != 0:
                added_stones.append((r, c, curr))
            elif p != 0 and curr == 0:
                removed_stones.append((r, c, p))
            elif p != 0 and curr != 0 and p != curr:
                changed_color_stones.append((r, c, p, curr))

    return added_stones, removed_stones, changed_color_stones


def validate_single_step(
    base_board: List[List[int]],
    row: int,
    col: int,
    color: int,
    removed_stones: List[Tuple[int, int, int]],
    expected_color: int,
    board_size: int = 19,
) -> Tuple[bool, Dict[str, Any]]:
    """
    手番（expected_color）を最優先として単一着手のルール・打ち上げ整合性を検証する。
    """
    if color != expected_color:
        exp_name = "黒" if expected_color == 1 else "白"
        det_name = "黒" if color == 1 else "白"
        return False, {"reason": f"手番不一致（期待: {exp_name}, 検出: {det_name}）"}

    is_valid, expected_captured, expected_next_board, reason = simulate_move_and_captures(
        base_board, row, col, color, board_size
    )
    if not is_valid:
        return False, {"reason": reason}

    opponent_color = 2 if color == 1 else 1
    if any(rem_color != opponent_color for _, _, rem_color in removed_stones):
        return False, {"reason": "手番側の石が不正に消えています。"}

    actual_removed_coords = sorted([(rr, rc) for rr, rc, _ in removed_stones])
    if actual_removed_coords != expected_captured:
        return False, {
            "reason": (
                f"打ち上げ石の不整合（ルール計算: {len(expected_captured)}個 {expected_captured}, "
                f"実検出: {len(actual_removed_coords)}個 {actual_removed_coords}）"
            )
        }

    return True, {
        "row": row,
        "col": col,
        "color": color,
        "captured": expected_captured,
        "captured_count": len(expected_captured),
        "next_board": expected_next_board,
    }


def evaluate_and_validate_move(
    prev_board: List[List[int]],
    curr_board: List[List[int]],
    expected_color: int,
    board_size: int = 19,
) -> Tuple[str, Dict[str, Any]]:
    """
    手番（expected_color）を最上位条件として、prev_board -> curr_board が
    正常な1手進行であるかを検証する。
    """
    added_stones, removed_stones, changed_color_stones = compute_board_diff(
        prev_board, curr_board, board_size
    )

    if not added_stones and not removed_stones and not changed_color_stones:
        return "NO_CHANGE", {}

    if changed_color_stones:
        return "INVALID", {"reason": "既存石の色反転を検知しました。"}

    opp_color = 2 if expected_color == 1 else 1
    added_turn = [(r, c, col) for (r, c, col) in added_stones if col == expected_color]
    added_opp = [(r, c, col) for (r, c, col) in added_stones if col == opp_color]

    if len(added_opp) > 0:
        return "INVALID", {"reason": f"手番外（相手番）の石増加を検知しました: {added_opp}"}

    if len(added_turn) != 1:
        return "INVALID", {
            "reason": f"手番石の増加数が1ではありません（検出: {len(added_turn)}個）"
        }

    r, c, color = added_turn[0]
    is_ok, info = validate_single_step(
        prev_board,
        r,
        c,
        color,
        removed_stones,
        expected_color=expected_color,
        board_size=board_size,
    )
    if not is_ok:
        return "INVALID", info

    return "NORMAL", {
        "row": r,
        "col": c,
        "color": color,
        "added_stones": added_stones,
        "captured": info["captured"],
        "removed_stones": removed_stones,
        "captured_count": info["captured_count"],
        "next_board": info["next_board"],
        "flag": "NORMAL",
        "ambiguous": False,
    }


class GameLoopManager(QObject):
    """
    対局ループ中の手番（next_turn_color）と確定済み基準盤面を単一箇所で管理するクラス。
    原則: 次の手番の石が必ず1個だけ増え、その捕獲作用が盤面と整合すること。
    """
    state_changed = Signal(str)
    warning_triggered = Signal(str)
    move_confirmed = Signal(int, int, str, int, int)
    ambiguous_move_recorded = Signal(int, dict)
    invalid_move_detected = Signal(str, list, list)
    turn_updated = Signal(int)

    def __init__(self, game_tree=None, inference_engine=None, parent=None, board_size: int = 19):
        super().__init__(parent=parent)
        self.game_tree = game_tree
        self.inference_engine = inference_engine
        self.board_size = board_size

        self.is_processing = False
        self.current_state = "IDLE"

        self.current_board_state = [[0 for _ in range(board_size)] for _ in range(board_size)]
        self._next_turn_color: int = 1
        self.black_captures: int = 0
        self.white_captures: int = 0
        self.move_history: List[Dict[str, Any]] = []
        self.is_running = False
        self.last_invalid_context: Optional[Dict[str, Any]] = None

        self._edge_hold_count: int = 0
        self._edge_hold_sig: Optional[Tuple[Tuple, Tuple]] = None

    @property
    def next_turn_color(self) -> int:
        """現在の次手番（1: 黒, 2: 白）を返す。"""
        return self._next_turn_color

    def _set_turn_internal(self, turn_color: int, reason: str = ""):
        if turn_color not in (1, 2):
            return
        prev = self._next_turn_color
        self._next_turn_color = turn_color
        if prev != turn_color:
            turn_name = "黒番(1)" if turn_color == 1 else "白番(2)"
            print(f"[GameLoopManager] 🔄 手番更新: {prev} -> {turn_color} ({turn_name}) [{reason}]")
            self.turn_updated.emit(self._next_turn_color)

    def set_next_turn_color(self, turn_color: int, reason: str = "外部確定"):
        """手番を明示設定するための公式窓口。"""
        self._set_turn_internal(turn_color, reason=reason)

    def _clear_pending(self):
        """後方互換用のクリア処理。"""
        self._edge_hold_count = 0
        self._edge_hold_sig = None

    def _should_hold_edge_invalid(
        self,
        added_coords: List[Tuple[int, int]],
        removed_coords: List[Tuple[int, int]],
        max_hold: int = 2,
    ) -> bool:
        """上下辺（r == 0 または board_size - 1）に絡む不整合のみ最大 max_hold フレーム保留する。"""
        coords = list(added_coords) + list(removed_coords)
        is_vertical_edge = any(
            r in (0, self.board_size - 1)
            for r, _ in coords
        )
        if not is_vertical_edge:
            self._edge_hold_count = 0
            self._edge_hold_sig = None
            return False

        sig = (tuple(sorted(added_coords)), tuple(sorted(removed_coords)))
        if sig == self._edge_hold_sig:
            self._edge_hold_count += 1
        else:
            self._edge_hold_sig = sig
            self._edge_hold_count = 1

        if self._edge_hold_count <= max_hold:
            print(f"[GameLoopManager] ⏳ 上下辺不整合を保留中 ({self._edge_hold_count}/{max_hold}): {coords}")
            return True

        self._edge_hold_count = 0
        self._edge_hold_sig = None
        return False

    def _commit_single_move(
        self,
        r: int,
        c: int,
        color: int,
        expected_captured: List[Tuple[int, int]],
        next_board: List[List[int]],
    ):
        """検証済みの1手を基準盤面へ反映し、アゲハマ加算と手番交代を行う。"""
        self._edge_hold_count = 0
        self._edge_hold_sig = None

        cap_count = len(expected_captured)
        if color == 1:
            self.black_captures += cap_count
        else:
            self.white_captures += cap_count

        self.current_board_state = [row[:] for row in next_board]
        explicit_next_turn = 2 if color == 1 else 1
        self._set_turn_internal(explicit_next_turn, reason=f"着手確定 ({r},{c}) color={color}")

        move_num = len(self.move_history) + 1
        color_char = "B" if color == 1 else "W"

        record = {
            "row": r,
            "col": c,
            "color": color,
            "captured": list(expected_captured),
            "captured_count": cap_count,
            "next_board": [row[:] for row in next_board],
            "flag": "NORMAL",
            "ambiguous": False,
            "move_number": move_num,
        }
        self.move_history.append(record)

        print(f"[GameLoopManager] 🎯 {move_num}手目を確定: 座標=({r}, {c}), 色={color_char}, アゲハマ={cap_count}個")
        self.move_confirmed.emit(r, c, color_char, move_num, cap_count)

    def initialize_board(self, initial_board: List[List[int]], next_turn_color: int = 1):
        """初期設定完了時に確定済み基準盤面と次手番をセットする。"""
        self.current_board_state = [row[:] for row in initial_board]
        self._next_turn_color = next_turn_color if next_turn_color in (1, 2) else 1
        self.black_captures = 0
        self.white_captures = 0
        self.move_history.clear()
        self.last_invalid_context = None
        self._edge_hold_count = 0
        self._edge_hold_sig = None
        self.turn_updated.emit(self._next_turn_color)

    def start_loop(self):
        self.is_running = True
        self.is_processing = True
        self.current_state = "RUNNING"
        self.state_changed.emit(self.current_state)
        turn_label = "黒番" if self._next_turn_color == 1 else "白番"
        print(f"[GameLoopManager] ★ Game Loop が正式に開始されました（初期次手番: {turn_label}）。")

    def stop_loop(self):
        self.is_running = False
        self.is_processing = False
        self.current_state = "STOPPED"
        self.state_changed.emit(self.current_state)
        print("[GameLoopManager] Game Loop が停止しました。")

    def get_ambiguous_moves(self) -> List[Dict[str, Any]]:
        """後方互換のため残す（通常1手進行では空リスト）。"""
        return [dict(rec) for rec in self.move_history if rec.get("ambiguous") is True]

    def _report_invalid_change(
        self,
        reason: str,
        added_coords: List[Tuple[int, int]],
        removed_coords: List[Tuple[int, int]],
        curr_board: Optional[List[List[int]]] = None,
    ):
        """手番・捕獲整合を満たさない変化を検知した際、基準盤面と手番を保持したまま通知する。"""
        if self._should_hold_edge_invalid(added_coords, removed_coords, max_hold=2):
            return

        self.last_invalid_context = {
            "reason": reason,
            "turn_color": self._next_turn_color,
            "move_count": len(self.move_history),
            "added_coords": list(added_coords),
            "removed_coords": list(removed_coords),
            "prev_board": [row[:] for row in self.current_board_state],
            "curr_board": [row[:] for row in curr_board] if curr_board is not None else None,
        }
        print(
            f"[Debug GLM] ⚠️ 手番/ルール不整合 (turn={self._next_turn_color}): {reason} "
            f"added_coords={added_coords}, removed_coords={removed_coords}"
        )
        self.invalid_move_detected.emit(reason, added_coords, removed_coords)

    def process_board_matrix(self, board_matrix: List[List[int]]):
        """
        19x19 盤面マトリックスを受け取り、次の手番（turn_color）の石が1個だけ増え、
        囲碁ルール上の打ち上げと整合する正常な1手進行のみを確定する。
        """
        if not self.is_running or board_matrix is None:
            return

        clean_matrix = [
            [int(val.value) if hasattr(val, "value") else (int(val) if val is not None else 0) for val in row]
            for row in board_matrix
        ]

        turn_color = self._next_turn_color
        status, info = evaluate_and_validate_move(
            self.current_board_state,
            clean_matrix,
            expected_color=turn_color,
            board_size=self.board_size,
        )

        if status == "NO_CHANGE":
            return

        if status == "NORMAL":
            self._commit_single_move(
                r=info["row"],
                c=info["col"],
                color=info["color"],
                expected_captured=info["captured"],
                next_board=info["next_board"],
            )
            return

        added_from_base, removed_from_base, _ = compute_board_diff(
            self.current_board_state, clean_matrix, self.board_size
        )
        self._report_invalid_change(
            reason=info.get("reason", "整合性不適合"),
            added_coords=[(r, c) for r, c, _ in added_from_base],
            removed_coords=[(r, c) for r, c, _ in removed_from_base],
            curr_board=clean_matrix,
        )

    def process_frame(self, frame_bgr, corners):
        if not self.is_running or not self.inference_engine or frame_bgr is None:
            return
        try:
            h, w = frame_bgr.shape[:2]
            geometry_grid = self.inference_engine.create_arithmetic_grid(float(w), float(h))
            detected_board_matrix, _ = self.inference_engine.predict_stones(frame_bgr, geometry_grid)
            if detected_board_matrix is not None:
                self.process_board_matrix(detected_board_matrix)
        except Exception as e:
            print(f"[GameLoopManager] ⚠️ process_frame エラー例外: {e}")

    def reset_state(self):
        self.is_processing = False
        self.current_state = "IDLE"
        self.is_running = False
        self.current_board_state = [[0 for _ in range(self.board_size)] for _ in range(self.board_size)]
        self._next_turn_color = 1
        self.black_captures = 0
        self.white_captures = 0
        self.move_history.clear()
        self.last_invalid_context = None
        self._edge_hold_count = 0
        self._edge_hold_sig = None
        self.state_changed.emit(self.current_state)
        self.turn_updated.emit(self._next_turn_color)
        