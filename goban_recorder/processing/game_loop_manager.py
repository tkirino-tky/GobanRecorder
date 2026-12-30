"""
ファイル名: goban_recorder/processing/game_loop_manager.py
説明: 確定済み基準盤面との比較、手番（next_turn_color）最優先の1手検証、
      2手増加時の順序検証（A->B / B->A）、
      Resume時アンカー（確定石の絶対保持）と後続着手の分離、
      欠損石（missing_stones）の隔離・復元照合、および
      1回転ごとの結果返却＋AppControllerからの次ステップ許可待ちを行うメインループ管理
"""

import logging
import threading
import traceback
from collections import deque
from typing import List, Tuple, Dict, Any, Optional, Set
from PySide6.QtCore import QObject, Signal
from goban_recorder.processing.fifo_frame_buffer import BufferedFrame, FifoFrameRingBuffer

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
    """手番（expected_color）を最優先として単一着手のルール・打ち上げ整合性を検証する。"""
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


def _try_resolve_two_moves(
    base_board: List[List[int]],
    effective_added: List[Tuple[int, int, int]],
    removed_stones: List[Tuple[int, int, int]],
    expected_color: int,
    board_size: int = 19,
    missing_stones: Optional[Dict[Tuple[int, int], int]] = None,
) -> Optional[List[Dict[str, Any]]]:
    """2個増加時に (A, B) / (B, A) の両順で手番・ルール整合を検証する。"""
    if len(effective_added) != 2:
        return None

    missing = missing_stones or {}
    a, b = effective_added[0], effective_added[1]
    actual_removed = sorted([(rr, rc) for rr, rc, _ in removed_stones])
    opp = 2 if expected_color == 1 else 1

    for first, second in ((a, b), (b, a)):
        r1, c1, col1 = first
        r2, c2, col2 = second
        if (r1, c1) in missing or (r2, c2) in missing:
            continue
        if col1 != expected_color or col2 != opp:
            continue

        ok1, cap1, board1, _ = simulate_move_and_captures(base_board, r1, c1, col1, board_size)
        if not ok1:
            continue

        ok2, cap2, board2, _ = simulate_move_and_captures(board1, r2, c2, col2, board_size)
        if not ok2:
            continue

        combined_caps = sorted(set(cap1) | set(cap2))
        if actual_removed != combined_caps:
            continue

        return [
            {
                "row": r1,
                "col": c1,
                "color": col1,
                "captured": cap1,
                "captured_count": len(cap1),
                "next_board": board1,
            },
            {
                "row": r2,
                "col": c2,
                "color": col2,
                "captured": cap2,
                "captured_count": len(cap2),
                "next_board": board2,
            },
        ]

    return None


def evaluate_and_validate_move(
    prev_board: List[List[int]],
    curr_board: List[List[int]],
    expected_color: int,
    board_size: int = 19,
    missing_stones: Optional[Dict[Tuple[int, int], int]] = None,
) -> Tuple[str, Dict[str, Any]]:
    """手番（expected_color）を最上位条件として prev_board -> curr_board を検証する。"""
    missing = missing_stones or {}
    added_stones, removed_stones, changed_color_stones = compute_board_diff(
        prev_board, curr_board, board_size
    )

    if not added_stones and not removed_stones and not changed_color_stones:
        return "NO_CHANGE", {}

    restored_coords: List[Tuple[int, int]] = []
    effective_added: List[Tuple[int, int, int]] = []
    for r, c, col in added_stones:
        if missing.get((r, c)) == col:
            restored_coords.append((r, c))
        else:
            effective_added.append((r, c, col))

    if changed_color_stones:
        return "INVALID", {"reason": "既存石の色反転を検知しました。"}

    if not effective_added and not removed_stones and restored_coords:
        return "RESTORED_ONLY", {"restored_coords": restored_coords}

    if len(effective_added) == 2:
        resolved_two = _try_resolve_two_moves(
            prev_board,
            effective_added,
            removed_stones,
            expected_color=expected_color,
            board_size=board_size,
            missing_stones=missing,
        )
        if resolved_two is not None:
            return "TWO_MOVES", {
                "moves": resolved_two,
                "added_stones": effective_added,
                "restored_coords": restored_coords,
                "removed_stones": removed_stones,
                "flag": "NORMAL",
                "ambiguous": False,
            }

    opp_color = 2 if expected_color == 1 else 1
    added_opp = [(r, c, col) for (r, c, col) in effective_added if col == opp_color]

    if len(added_opp) > 0:
        return "INVALID", {"reason": f"手番外（相手番）の石増加を検知しました: {added_opp}"}

    added_turn = [(r, c, col) for (r, c, col) in effective_added if col == expected_color]
    if len(added_turn) != 1:
        return "INVALID", {
            "reason": f"手番石の増加数が1ではありません（検出: {len(added_turn)}個）"
        }

    r, c, color = added_turn[0]
    if (r, c) in missing:
        return "INVALID", {
            "reason": f"欠損隔離中の座標 ({r}, {c}) に対する新規着手を拒否しました。"
        }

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
        "added_stones": effective_added,
        "restored_coords": restored_coords,
        "captured": info["captured"],
        "removed_stones": removed_stones,
        "captured_count": info["captured_count"],
        "next_board": info["next_board"],
        "flag": "NORMAL",
        "ambiguous": False,
    }


class GameLoopManager(QObject):
    """
    1回転ごとの盤面検証を行い、結果を AppController へ返却する計算・検証エンジン。
    対局全体の状態管理や UI 更新の主権は AppController 側にある。
    """
    state_changed = Signal(str)
    warning_triggered = Signal(str)
    move_confirmed = Signal(int, int, str, int, int)
    ambiguous_move_recorded = Signal(int, dict)
    invalid_move_detected = Signal(str, list, list)
    turn_updated = Signal(int)
    step_result_ready = Signal(dict)  # 1回転分の総合結果を AppController へ渡す窓口

    def __init__(self, game_tree=None, inference_engine=None, parent=None, board_size: int = 19):
        super().__init__(parent=parent)
        self.game_tree = game_tree
        self.inference_engine = inference_engine
        self.board_size = board_size

        self.is_processing = False
        self.current_state = "IDLE"

        self.current_board_state = [[0 for _ in range(board_size)] for _ in range(board_size)]
        self.resume_anchor_board: Optional[List[List[int]]] = None
        self.missing_stones: Dict[Tuple[int, int], int] = {}
        self._next_turn_color: int = 1
        self.awaiting_resume_first_move: bool = False
        self.black_captures: int = 0
        self.white_captures: int = 0
        self.move_history: List[Dict[str, Any]] = []
        self.last_confirmed_move: Optional[Tuple[int, int, str, int]] = None
        self.is_running = False
        self.last_invalid_context: Optional[Dict[str, Any]] = None

        self._edge_hold_count: int = 0
        self._edge_hold_sig: Optional[Tuple[Tuple, Tuple]] = None

        # AppController からの「次へ進め」同期イベント
        self._step_gate = threading.Event()
        self._step_gate.set()
        self._waiting_for_controller: bool = False

    @property
    def next_turn_color(self) -> int:
        return self._next_turn_color

    def set_resume_first_move_pending(self, pending: bool):
        self.awaiting_resume_first_move = bool(pending)

    def set_resume_anchor(self, anchor_board: List[List[int]]):
        self.resume_anchor_board = [row[:] for row in anchor_board]
        for r in range(self.board_size):
            for c in range(self.board_size):
                if self.resume_anchor_board[r][c] != 0:
                    self.current_board_state[r][c] = self.resume_anchor_board[r][c]
                    self.missing_stones.pop((r, c), None)

    def clear_resume_anchor(self):
        self.resume_anchor_board = None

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
        self.awaiting_resume_first_move = False
        self._set_turn_internal(turn_color, reason=reason)

    def _clear_pending(self):
        self._edge_hold_count = 0
        self._edge_hold_sig = None

    def prepare_next_step_wait(self):
        """1回転分の結果を返した後、AppController の許可待ち状態に入る。"""
        self._step_gate.clear()
        self._waiting_for_controller = True

    def allow_next_step(self):
        """AppController が状態更新・表示反映を終えたことを通知し、次回転を許可する。"""
        self._waiting_for_controller = False
        self._step_gate.set()

    def wait_for_next_step(self, timeout: float = 0.05) -> bool:
        """停止要求または許可信号が来るまで待機する。許可されたら True を返す。"""
        while self.is_running and self._waiting_for_controller:
            if self._step_gate.wait(timeout=timeout):
                return True
        return self.is_running

    def _should_hold_edge_invalid(
        self,
        added_coords: List[Tuple[int, int]],
        removed_coords: List[Tuple[int, int]],
        max_hold: int = 2,
    ) -> bool:
        coords = list(added_coords) + list(removed_coords)
        is_vertical_edge = any(r in (0, self.board_size - 1) for r, _ in coords)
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
    ) -> Dict[str, Any]:
        self._edge_hold_count = 0
        self._edge_hold_sig = None

        cap_count = len(expected_captured)
        if color == 1:
            self.black_captures += cap_count
        else:
            self.white_captures += cap_count

        for cap_coord in expected_captured:
            self.missing_stones.pop(cap_coord, None)
            if self.resume_anchor_board is not None:
                self.resume_anchor_board[cap_coord[0]][cap_coord[1]] = 0

        self.current_board_state = [row[:] for row in next_board]

        move_num = len(self.move_history) + 1
        color_char = "B" if color == 1 else "W"
        self.last_confirmed_move = (r, c, color_char, move_num)

        record = {
            "row": r,
            "col": c,
            "color": color,
            "color_char": color_char,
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
        return record

    def initialize_board(self, initial_board: List[List[int]], next_turn_color: int = 1):
        """初期設定完了時に確定済み基準盤面と次手番をセットする。"""
        self.current_board_state = [row[:] for row in initial_board]
        self.resume_anchor_board = [row[:] for row in initial_board]
        self.missing_stones.clear()
        self._next_turn_color = next_turn_color if next_turn_color in (1, 2) else 1
        self.awaiting_resume_first_move = False
        self.black_captures = 0
        self.white_captures = 0
        self.move_history.clear()
        self.last_confirmed_move = None
        self.last_invalid_context = None
        self._edge_hold_count = 0
        self._edge_hold_sig = None
        self._waiting_for_controller = False
        self._step_gate.set()
        self.turn_updated.emit(self._next_turn_color)

    def start_loop(self):
        self.is_running = True
        self.is_processing = True
        self.current_state = "RUNNING"
        self._waiting_for_controller = False
        self._step_gate.set()
        self.state_changed.emit(self.current_state)
        turn_label = "初手待ち" if self.awaiting_resume_first_move else ("黒番" if self._next_turn_color == 1 else "白番")
        print(f"[GameLoopManager] ★ Game Loop が正式に開始されました（初期次手番: {turn_label}）。")

    def stop_loop(self):
        print("[TRACE] GameLoopManager.stop_loop called")
        traceback.print_stack(limit=8)
        self.is_running = False
        self.is_processing = False
        self.current_state = "STOPPED"
        self._waiting_for_controller = False
        self._step_gate.set()
        self.state_changed.emit(self.current_state)
        print("[GameLoopManager] Game Loop が停止しました。")

    def get_ambiguous_moves(self) -> List[Dict[str, Any]]:
        return [dict(rec) for rec in self.move_history if rec.get("ambiguous") is True]

    def _emit_step_result(self, payload: Dict[str, Any]):
        """1回転分の総合結果を AppController へ通知し、次ステップ許可待ちへ備える。"""
        payload.setdefault("board", [row[:] for row in self.current_board_state])
        payload.setdefault("move_count", len(self.move_history))
        payload.setdefault("next_turn_color", self._next_turn_color)
        payload.setdefault("black_captures", self.black_captures)
        payload.setdefault("white_captures", self.white_captures)
        payload.setdefault("missing_stones", dict(self.missing_stones))
        payload.setdefault("requires_resume", False)
        payload.setdefault("requires_intervention", False)
        self.step_result_ready.emit(payload)

    def _report_invalid_change(
        self,
        reason: str,
        added_coords: List[Tuple[int, int]],
        removed_coords: List[Tuple[int, int]],
        curr_board: Optional[List[List[int]]] = None,
    ) -> Dict[str, Any]:
        if self._should_hold_edge_invalid(added_coords, removed_coords, max_hold=2):
            return {
                "status": "HOLD_EDGE",
                "reason": reason,
                "added_coords": list(added_coords),
                "removed_coords": list(removed_coords),
                "requires_resume": False,
                "requires_intervention": False,
            }

        self.last_invalid_context = {
            "reason": reason,
            "turn_color": self._next_turn_color,
            "move_count": len(self.move_history),
            "added_coords": list(added_coords),
            "removed_coords": list(removed_coords),
            "missing_stones": dict(self.missing_stones),
            "prev_board": [row[:] for row in self.current_board_state],
            "curr_board": [row[:] for row in curr_board] if curr_board is not None else None,
        }
        print(
            f"[Debug GLM] ⚠️ 手番/ルール不整合 (turn={self._next_turn_color}): {reason} "
            f"added_coords={added_coords}, removed_coords={removed_coords}, missing={list(self.missing_stones.keys())}"
        )
        self.invalid_move_detected.emit(reason, added_coords, removed_coords)
        return {
            "status": "INVALID",
            "reason": reason,
            "added_coords": list(added_coords),
            "removed_coords": list(removed_coords),
            "requires_resume": True,
            "requires_intervention": False,
        }

    def process_board_matrix(self, board_matrix: List[List[int]]) -> Dict[str, Any]:
        """
        19x19 盤面マトリックスを1回転分検証し、総合結果を返す。
        """
        if not self.is_running or board_matrix is None:
            return {"status": "SKIPPED", "requires_resume": False, "requires_intervention": False}

        clean_matrix = [
            [int(val.value) if hasattr(val, "value") else (int(val) if val is not None else 0) for val in row]
            for row in board_matrix
        ]

        # 1. 欠損隔離中の座標に同色の石が戻ったら「復旧」として解除（新規着手にはしない）
        restored_now: List[Tuple[int, int]] = []
        for (mr, mc), m_color in list(self.missing_stones.items()):
            if clean_matrix[mr][mc] == m_color:
                self.missing_stones.pop((mr, mc), None)
                restored_now.append((mr, mc))
        if restored_now:
            print(f"[GameLoopManager] ♻️ 欠損石の復旧を検知（新規着手扱いにしません）: {restored_now}")

        # 2. Resumeアンカー（確定石）の補完は論理照合用のみ
        effective_matrix = [row[:] for row in clean_matrix]
        if self.resume_anchor_board is not None:
            for r in range(self.board_size):
                for c in range(self.board_size):
                    anchor_val = self.resume_anchor_board[r][c]
                    if anchor_val != 0 and effective_matrix[r][c] == 0:
                        effective_matrix[r][c] = anchor_val

        for (mr, mc), m_color in self.missing_stones.items():
            if effective_matrix[mr][mc] == 0:
                effective_matrix[mr][mc] = m_color

        # 中途再開の初手待ち中は、最初に着手された1石から手番を確定して進行する
        if self.awaiting_resume_first_move:
            added_stones, removed_stones, changed_color_stones = compute_board_diff(
                self.current_board_state, effective_matrix, self.board_size
            )
            if not added_stones and not removed_stones and not changed_color_stones:
                result = {"status": "NO_CHANGE", "requires_resume": False, "requires_intervention": False}
                self._emit_step_result(result)
                return result
            if len(added_stones) == 1 and not removed_stones and not changed_color_stones:
                r, c, color = added_stones[0]
                is_valid, captured, next_board, _ = simulate_move_and_captures(
                    self.current_board_state, r, c, color, self.board_size
                )
                if is_valid:
                    self.awaiting_resume_first_move = False
                    self._set_turn_internal(color, reason="中途再開 初手色確定")
                    rec = self._commit_single_move(r, c, color, captured, next_board)
                    next_turn = 2 if color == 1 else 1
                    self._set_turn_internal(next_turn, reason="中途再開 初手確定後")
                    result = {
                        "status": "RESUME_FIRST_MOVE",
                        "moves": [rec],
                        "last_move": rec,
                        "requires_resume": False,
                        "requires_intervention": False,
                    }
                    self._emit_step_result(result)
                    return result
            result = {"status": "WAIT_RESUME_FIRST_MOVE", "requires_resume": False, "requires_intervention": False}
            self._emit_step_result(result)
            return result

        turn_color = self._next_turn_color
        status, info = evaluate_and_validate_move(
            self.current_board_state,
            effective_matrix,
            expected_color=turn_color,
            board_size=self.board_size,
            missing_stones=self.missing_stones,
        )

        if status in ("NO_CHANGE", "RESTORED_ONLY"):
            result = {
                "status": status,
                "restored_coords": info.get("restored_coords", []),
                "requires_resume": False,
                "requires_intervention": False,
            }
            self._emit_step_result(result)
            return result

        if status == "NORMAL":
            rec = self._commit_single_move(
                r=info["row"],
                c=info["col"],
                color=info["color"],
                expected_captured=info["captured"],
                next_board=info["next_board"],
            )
            result = {
                "status": "NORMAL",
                "moves": [rec],
                "last_move": rec,
                "requires_resume": False,
                "requires_intervention": False,
            }
            self._emit_step_result(result)
            return result

        if status == "TWO_MOVES":
            moves = info["moves"]
            print(
                f"[GameLoopManager] 🧩 2手同時増加を順序検証で確定します: "
                f"{moves[0]['row']},{moves[0]['col']} -> {moves[1]['row']},{moves[1]['col']}"
            )
            committed: List[Dict[str, Any]] = []
            for idx, mv in enumerate(moves):
                rec = self._commit_single_move(
                    r=mv["row"],
                    c=mv["col"],
                    color=mv["color"],
                    expected_captured=mv["captured"],
                    next_board=mv["next_board"],
                )
                committed.append(rec)
                if idx == 0:
                    next_turn = 2 if mv["color"] == 1 else 1
                    self._set_turn_internal(next_turn, reason="2手連続確定 1手目")
            result = {
                "status": "TWO_MOVES",
                "moves": committed,
                "last_move": committed[-1] if committed else None,
                "requires_resume": False,
                "requires_intervention": False,
            }
            self._emit_step_result(result)
            return result

        added_from_base, removed_from_base, _ = compute_board_diff(
            self.current_board_state, effective_matrix, self.board_size
        )

        if not added_from_base and removed_from_base and not info.get("reason", "").startswith("手番外"):
            for rr, rc, r_color in removed_from_base:
                self.missing_stones[(rr, rc)] = r_color
            print(
                f"[GameLoopManager] 🚧 理由のない石欠損を隔離（基準盤面は維持）: "
                f"{[(rr, rc, r_color) for rr, rc, r_color in removed_from_base]}"
            )
            result = {
                "status": "MISSING_ISOLATED",
                "removed_coords": [(rr, rc) for rr, rc, _ in removed_from_base],
                "requires_resume": False,
                "requires_intervention": False,
            }
            self._emit_step_result(result)
            return result

        result = self._report_invalid_change(
            reason=info.get("reason", "整合性不適合"),
            added_coords=[(r, c) for r, c, _ in added_from_base],
            removed_coords=[(r, c) for r, c, _ in removed_from_base],
            curr_board=clean_matrix,
        )
        self._emit_step_result(result)
        return result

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
        self.resume_anchor_board = None
        self.missing_stones.clear()
        self._next_turn_color = 1
        self.awaiting_resume_first_move = False
        self.black_captures = 0
        self.white_captures = 0
        self.move_history.clear()
        self.last_confirmed_move = None
        self.last_invalid_context = None
        self._edge_hold_count = 0
        self._edge_hold_sig = None
        self._waiting_for_controller = False
        self._step_gate.set()
        self.state_changed.emit(self.current_state)
        self.turn_updated.emit(self._next_turn_color)
        