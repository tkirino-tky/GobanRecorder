"""
ファイル名: goban_recorder/processing/game_loop_manager.py
説明: 確定済み基準盤面との比較、手番・囲碁ルール（打ち上げ）検証、
      および論理矛盾チェックによる即時基準盤面更新を行うメインループ管理
      （手番 next_turn_color を本クラスで集中管理・明示確定）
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
    expected_color: Optional[int] = None,
    board_size: int = 19,
) -> Tuple[bool, Dict[str, Any]]:
    """基準盤面に対する単一着手のルール・手番・打ち上げ整合性を検証する純粋関数。"""
    if expected_color is not None and color != expected_color:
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
                f"打ち上げ石の不整合（ルール計算: {len(expected_captured)}個, "
                f"実検出: {len(actual_removed_coords)}個）"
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


def plan_two_step_sequence(
    base_board: List[List[int]],
    first_move: Tuple[int, int, int],
    second_move: Tuple[int, int, int],
    removed_stones: List[Tuple[int, int, int]],
    expected_first_color: int,
    board_size: int = 19,
) -> Tuple[bool, List[Dict[str, Any]], str]:
    """
    基準盤面が1手分遅れた間に2手連続（手番石1＋次手番石1）が進んだケースを検証し、
    確定すべき着手リストを返す純粋関数。
    """
    r1, c1, col1 = first_move
    r2, c2, col2 = second_move

    if col1 != expected_first_color:
        return False, [], f"2手連続変化の初手手番不一致（期待: {expected_first_color}, 検出: {col1}）"

    expected_second_color = 2 if col1 == 1 else 1
    if col2 != expected_second_color:
        return False, [], f"2手連続変化の2手目手番不一致（期待: {expected_second_color}, 検出: {col2}）"

    removed_by_coord = {(rr, rc): rcol for rr, rc, rcol in removed_stones}
    if any(rcol == col1 for rcol in removed_by_coord.values()):
        return False, [], "2手連続変化中に初手側の石が不正に消えています。"

    ok1, expected_cap1, board_after_1, reason1 = simulate_move_and_captures(
        base_board, r1, c1, col1, board_size
    )
    if not ok1:
        return False, [], f"1手目ルール不整合: {reason1}"

    ok2, expected_cap2, board_after_2, reason2 = simulate_move_and_captures(
        board_after_1, r2, c2, col2, board_size
    )
    if not ok2:
        return False, [], f"2手目ルール不整合: {reason2}"

    # 1手目で取られた石は2手目以降に盤面から消えている必要がある
    for cap_coord in expected_cap1:
        if board_after_2[cap_coord[0]][cap_coord[1]] != 0:
            return False, [], "1手目の打ち上げ石が新盤面に残存しています。"

    all_expected_removed = sorted(set(expected_cap1) | set(expected_cap2))
    actual_removed_coords = sorted(removed_by_coord.keys())
    if actual_removed_coords != all_expected_removed:
        return False, [], (
            f"2手連続変化の打ち上げ石不整合（期待: {len(all_expected_removed)}個, "
            f"実検出: {len(actual_removed_coords)}個）"
        )

    return True, [
        {"row": r1, "col": c1, "color": col1},
        {"row": r2, "col": c2, "color": col2},
    ], ""


def evaluate_and_validate_move(
    prev_board: List[List[int]],
    curr_board: List[List[int]],
    expected_color: Optional[int] = None,
    board_size: int = 19,
) -> Tuple[str, Dict[str, Any]]:
    """確定済み基準盤面 prev_board と現在の推論盤面 curr_board を比較・検証する。"""
    added_stones, removed_stones, changed_color_stones = compute_board_diff(
        prev_board, curr_board, board_size
    )

    if not added_stones and not removed_stones and not changed_color_stones:
        return "NO_CHANGE", {}

    if changed_color_stones:
        return "INVALID", {"reason": "既存石の色反転を検知しました。"}

    if len(added_stones) == 1:
        r, c, color = added_stones[0]
        is_ok, info = validate_single_step(
            prev_board, r, c, color, removed_stones, expected_color=expected_color, board_size=board_size
        )
        if not is_ok:
            return "INVALID", info

        move_info = {
            "row": r,
            "col": c,
            "color": color,
            "added_stones": added_stones,
            "captured": removed_stones,
            "removed_stones": removed_stones,
            "captured_count": info["captured_count"],
            "next_board": info["next_board"],
            "flag": "NORMAL",
            "ambiguous": False,
        }
        return "NORMAL", move_info

    if len(added_stones) > 1:
        forced_board = [r[:] for r in prev_board]
        for ar, ac, acol in added_stones:
            forced_board[ar][ac] = acol
        for rr_coord, rc_coord, _ in removed_stones:
            forced_board[rr_coord][rc_coord] = 0

        return "AMBIGUOUS", {
            "added_stones": added_stones,
            "removed_stones": removed_stones,
            "forced_board": forced_board,
            "flag": "AMBIGUOUS",
            "ambiguous": True,
        }

    return "INVALID", {"reason": "石の増加を伴わない盤面変化です。"}


class GameLoopManager(QObject):
    """
    対局ループ中の手番（next_turn_color）と確定済み基準盤面を単一箇所で管理するクラス。
    pending 待ちを行わず、論理矛盾がなければ基準盤面を即時更新する。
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
        """後方互換用の無害なクリア処理（pending 廃止済み）。"""
        return

    def _commit_single_move(self, r: int, c: int, color: int, ambiguous: bool = False):
        """1手分の着手を基準盤面へ即座に反映し、着手番号を付与して記録し、次の手番を設定する。"""
        is_valid, expected_captured, expected_next_board, _ = simulate_move_and_captures(
            self.current_board_state, r, c, color, self.board_size
        )
        if is_valid:
            next_board = expected_next_board
            cap_coords = expected_captured
        else:
            next_board = [row[:] for row in self.current_board_state]
            next_board[r][c] = color
            cap_coords = []

        cap_count = len(cap_coords)
        if color == 1:
            self.black_captures += cap_count
        else:
            self.white_captures += cap_count

        self.current_board_state = next_board
        explicit_next_turn = 2 if color == 1 else 1
        self._set_turn_internal(explicit_next_turn, reason=f"着手確定 ({r},{c}) color={color}")

        move_num = len(self.move_history) + 1
        color_char = "B" if color == 1 else "W"
        flag_str = "AMBIGUOUS" if ambiguous else "NORMAL"

        record = {
            "row": r,
            "col": c,
            "color": color,
            "captured": cap_coords,
            "captured_count": cap_count,
            "next_board": [row[:] for row in next_board],
            "flag": flag_str,
            "ambiguous": ambiguous,
            "move_number": move_num,
        }
        self.move_history.append(record)

        if ambiguous:
            self.ambiguous_move_recorded.emit(move_num, record)
            print(f"[GameLoopManager] ⚡ {move_num}手目 [AMBIGUOUS] 確定: 座標=({r}, {c}), 色={color_char}")
        else:
            print(f"[GameLoopManager] 🎯 {move_num}手目を確定: 座標=({r}, {c}), 色={color_char}, アゲハマ={cap_count}個")

        self.move_confirmed.emit(r, c, color_char, move_num, cap_count)

    def initialize_board(self, initial_board: List[List[int]], next_turn_color: int = 1):
        """初期設定完了時に確定済み基準盤面と次手番をセットする。"""
        self.current_board_state = [row[:] for row in initial_board]
        self._next_turn_color = next_turn_color if next_turn_color in (1, 2) else 1
        self.black_captures = 0
        self.white_captures = 0
        self.move_history.clear()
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
        """後から AMBIGUOUS 属性が付与された着手レコードを抽出して返す。"""
        return [dict(rec) for rec in self.move_history if rec.get("ambiguous") is True]

    def _report_invalid_change(
        self, reason: str, added_coords: List[Tuple[int, int]], removed_coords: List[Tuple[int, int]]
    ):
        """論理矛盾・不正な盤面変化を検知した際に基準盤面を保持したままログ出力と通知を送出する。"""
        print(
            f"[Debug GLM] ⚠️ 論理矛盾・不正な石変化を検知: {reason} "
            f"added_coords={added_coords}, removed_coords={removed_coords}"
        )
        self.invalid_move_detected.emit(reason, added_coords, removed_coords)

    def _handle_two_step_rapid_change(
        self,
        added_turn: List[Tuple[int, int, int]],
        added_opp: List[Tuple[int, int, int]],
        removed_stones: List[Tuple[int, int, int]],
    ):
        """手番の石1個＋次の手番の石1個の同時変化を検証し、矛盾がなければ順次即時確定する。"""
        first_move = sorted(added_turn)[0]
        second_move = sorted(added_opp)[0]
        ok, planned_moves, reason = plan_two_step_sequence(
            self.current_board_state,
            first_move,
            second_move,
            removed_stones,
            expected_first_color=self._next_turn_color,
            board_size=self.board_size,
        )
        if not ok:
            coords = [(first_move[0], first_move[1]), (second_move[0], second_move[1])]
            rem_coords = [(r, c) for (r, c, _) in removed_stones]
            self._report_invalid_change(reason, coords, rem_coords)
            return

        for mv in planned_moves:
            self._commit_single_move(mv["row"], mv["col"], mv["color"], ambiguous=False)

    def process_board_matrix(self, board_matrix: List[List[int]]):
        """
        19x19 盤面マトリックスを受け取り、論理矛盾がないか検証したうえで
        基準盤面を即時更新・着手確定する。
        """
        if not self.is_running or board_matrix is None:
            print(f"[Debug GLM] 早期リターン: is_running={self.is_running}, board_matrix={board_matrix is not None}")
            return

        clean_matrix = [
            [int(val.value) if hasattr(val, "value") else (int(val) if val is not None else 0) for val in row]
            for row in board_matrix
        ]

        added_from_base, removed_from_base, flipped_from_base = compute_board_diff(
            self.current_board_state, clean_matrix, self.board_size
        )

        if not added_from_base and not removed_from_base and not flipped_from_base:
            print(f"[Debug GLM] NO_CHANGE (次手番:{self._next_turn_color})")
            return

        if flipped_from_base:
            flipped_coords = [(r, c) for (r, c, _, _) in flipped_from_base]
            self._report_invalid_change("既存石の色反転", flipped_coords, [])
            return

        if len(added_from_base) >= 3:
            all_added_coords = [(r, c) for (r, c, _) in added_from_base]
            self._report_invalid_change(f"同時増加石数={len(added_from_base)}（3手以上）", all_added_coords, [])
            return

        turn_color = self._next_turn_color
        opp_color = 2 if turn_color == 1 else 1

        added_turn = [(r, c, col) for (r, c, col) in added_from_base if col == turn_color]
        added_opp = [(r, c, col) for (r, c, col) in added_from_base if col == opp_color]
        removed_turn = [(r, c, col) for (r, c, col) in removed_from_base if col == turn_color]

        # 例外事象: 基準盤面が1手分遅れた間に「手番の石1個＋次の手番の石1個」が見えた場合
        if len(added_turn) == 1 and len(added_opp) == 1 and len(removed_turn) == 0:
            self._handle_two_step_rapid_change(added_turn, added_opp, removed_from_base)
            return

        if len(added_opp) > 0 or len(removed_turn) > 0:
            opp_coords = [(r, c) for (r, c, _) in added_opp]
            rem_turn_coords = [(r, c) for (r, c, _) in removed_turn]
            self._report_invalid_change(
                f"turn={turn_color}, opp={opp_color}, added_opp={len(added_opp)}, removed_turn={len(removed_turn)}",
                opp_coords,
                rem_turn_coords,
            )
            return

        if len(added_turn) >= 2:
            turn_coords = [(r, c) for (r, c, _) in added_turn]
            self._report_invalid_change(f"added_turn_multi={len(added_turn)}", turn_coords, [])
            return

        if len(added_turn) == 0:
            rem_opp_coords = [(r, c) for (r, c, col) in removed_from_base if col == opp_color]
            print(f"[Debug GLM] 次手番の増加なし変化を破棄 (removed_opp={rem_opp_coords})")
            return

        r, c, col = added_turn[0]
        is_ok, info = validate_single_step(
            self.current_board_state,
            r,
            c,
            col,
            removed_from_base,
            expected_color=turn_color,
            board_size=self.board_size,
        )
        if not is_ok:
            rem_coords = [(rr, rc) for (rr, rc, _) in removed_from_base]
            self._report_invalid_change(info.get("reason", "ルール不整合"), [(r, c)], rem_coords)
            return

        self._commit_single_move(r, c, col, ambiguous=False)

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
        self.state_changed.emit(self.current_state)
        self.turn_updated.emit(self._next_turn_color)
        