"""
ファイル名: goban_recorder/controllers/app_controller.py
説明: プログラム全体の制御中心となるメインコントローラー。
      Ready待ち〜START/STOP制御、受信FIFO・GameLoopスレッドの起動、
      1回転ごとの結果集約（手数・手番・アゲハマ・盤面・棋譜・UI反映）、
      中途再開/ユーザー介入待ち、途中連番SGF保存および終局時SGF出力を担う。
"""

from datetime import datetime
import json
from pathlib import Path
import threading
import time
from typing import Any, Dict, List, Optional
import cv2
import numpy as np
from PySide6.QtCore import QObject, Slot, Signal

from goban_recorder.camera.camera_service import CameraService
from goban_recorder.pipeline.inference_engine import InferenceEngine
from goban_recorder.processing.game_loop_manager import GameLoopManager
from goban_recorder.processing.initial_state_analyzer import InitialStateAnalyzer
from goban_recorder.ui.game_model import GameTree, GameSettings, StartMode
from goban_recorder.export.sgf_writer import SgfWriter
from goban_recorder.processing.game_loop_manager import GameLoopManager
from goban_recorder.processing.fifo_frame_buffer import BufferedFrame
from goban_recorder.processing.initial_state_analyzer import InitialStateAnalyzer

class AppController(QObject):
    """GobanRecorderのメインコントローラー（制御の中心）"""

    # 1回転分の結果反映を UI スレッドへ渡す通知（下請け表示用）
    ui_status_updated = Signal(int, str, int, int)
    ui_board_updated = Signal(object, object)
    ui_mode_updated = Signal(str)
    ui_view_switch_requested = Signal(int)
    intervention_required = Signal(str, dict)

    def __init__(self, main_window):
        super().__init__(parent=main_window)
        self.main_window = main_window
        self.frame_count = 0

        self.receiver_server = None
        self.frame_buffer = None
        self.viewer_ip: Optional[str] = None
        self.remote_ready_received: bool = False
        self.session_root_dir: Optional[Path] = None

        self.camera_service = CameraService(parent=self)
        self.camera_service.frame_received.connect(self.handle_new_frame)

        self.game_settings = GameSettings()
        self.game_tree = GameTree(self.game_settings)

        print("[AppController] 推論モデルをロード中...")
        self.inference_engine = InferenceEngine()
        if self.inference_engine.load_models():
            print("[AppController] ✔ YOLOおよびTFLiteモデルのロードに成功しました。")
        else:
            print("[AppController] ⚠️ モデルのロードに失敗しました。")

        self.game_loop_manager = GameLoopManager(self.game_tree, parent=self)
        self.game_loop_manager.inference_engine = self.inference_engine

        self.game_loop_manager.state_changed.connect(self._handle_state_changed)
        self.game_loop_manager.warning_triggered.connect(self._handle_warning)
        self.game_loop_manager.step_result_ready.connect(self._handle_step_result)

        self.initial_analyzer = InitialStateAnalyzer()
        self.sgf_writer = SgfWriter()

        self.last_corners = None
        self.is_recording = False
        self.latest_frame = None
        self.latest_png_bytes: Optional[bytes] = None
        self.latest_jpeg_bytes: Optional[bytes] = None

        # 対局別セッションフォルダ
        self.session_dir: Optional[Path] = None

        # 中途再開・初期設定管理用
        self.is_initial_loaded = False
        self.is_resumed_game = False
        self.first_move_decided = False
        self.initial_board_snapshot: Optional[List[List[int]]] = None
        self.awaiting_user_intervention = False
        self._last_applied_move_count = 0

        # GameLoop ワーカースレッド管理
        self._loop_lock = threading.Lock()
        self._loop_thread: Optional[threading.Thread] = None
        self._loop_stop_requested = False

        # ルール不適合・矛盾フレームの選択的保存設定
        self.invalid_save_enabled = True
        self.invalid_save_max_per_session = 200
        self.invalid_save_count = 0
        self.invalid_session_dir: Optional[Path] = None

        # UI 下請けシグナル接続
        self.ui_status_updated.connect(self._apply_ui_status)
        self.ui_board_updated.connect(self._apply_ui_board)
        self.ui_mode_updated.connect(self._apply_ui_mode)
        self.ui_view_switch_requested.connect(self._apply_ui_view_switch)

    # ----------------------------------------------------------------------
    # 受信バッファ・サーバー連携（制御の入口）
    # ----------------------------------------------------------------------
    def set_frame_buffer(self, frame_buffer):
        self.frame_buffer = frame_buffer
        if self.receiver_server is not None and hasattr(self.receiver_server, "set_frame_buffer"):
            self.receiver_server.set_frame_buffer(frame_buffer)

    def bind_receiver_server(self, receiver_server):
        self.receiver_server = receiver_server
        if self.frame_buffer is not None and hasattr(receiver_server, "set_frame_buffer"):
            receiver_server.set_frame_buffer(self.frame_buffer)
        sigs = getattr(receiver_server, "signals", None)
        if sigs is not None:
            if hasattr(sigs, "enable_start_btn"):
                sigs.enable_start_btn.connect(self.on_viewer_ready)
            if hasattr(sigs, "ready_client_ip"):
                sigs.ready_client_ip.connect(self.on_viewer_ip_captured)

    @Slot(str)
    def on_viewer_ip_captured(self, ip_str: str):
        self.viewer_ip = ip_str
        if hasattr(self.main_window, "viewer_ip"):
            self.main_window.viewer_ip = ip_str
        print(f"[AppController] 💡 GobanViewerのIPを保持しました: {ip_str}")

    @Slot(bool)
    def on_viewer_ready(self, enabled: bool):
        self.remote_ready_received = bool(enabled)
        if not self.is_recording and hasattr(self.main_window, "set_start_button_ready"):
            self.main_window.set_start_button_ready(self.remote_ready_received)

    def start_game_session(self, session_root_dir: Path) -> Path:
        """対局ごとのセッションフォルダを作成して返す。"""
        self.session_root_dir = Path(session_root_dir)
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.session_root_dir.mkdir(parents=True, exist_ok=True)
        seq = 1
        while True:
            candidate = self.session_root_dir / f"{stamp}_game{seq:02d}"
            if not candidate.exists():
                candidate.mkdir(parents=True, exist_ok=True)
                self.session_dir = candidate
                print(f"[AppController] 📁 セッションフォルダを作成しました: {self.session_dir}")
                return candidate
            seq += 1

    def _reset_resume_state(self, is_resumed: bool = False, initial_board: Optional[List[List[int]]] = None):
        self.is_resumed_game = is_resumed
        self.first_move_decided = not is_resumed
        self.initial_board_snapshot = [row[:] for row in initial_board] if initial_board is not None else None

    def start_app(self, camera_source):
        print(f"[AppController] カメラ接続を開始: {camera_source}")
        self.last_corners = None
        self.is_recording = False
        self.latest_frame = None
        self.invalid_save_count = 0
        self.invalid_session_dir = None
        self._reset_resume_state(is_resumed=False, initial_board=None)
        self.camera_service.set_source_and_start(camera_source)

    def stop_camera(self):
        if self.camera_service:
            self.camera_service.stop()

    # ----------------------------------------------------------------------
    # START / STOP 制御（2スレッド同時起動・停止）
    # ----------------------------------------------------------------------
    def start_recording_from_ui(self, game_settings: GameSettings, session_root_dir: Path):
        """START押下時：GobanViewerへ通知し、FIFO受け入れ開始＋GameLoopスレッド始動を行う。"""
        if self.is_recording:
            return

        self.game_settings = game_settings
        self.game_tree = GameTree(game_settings)
        self.game_loop_manager.game_tree = self.game_tree

        self.is_initial_loaded = False
        self.awaiting_user_intervention = False
        self._last_applied_move_count = 0
        self.invalid_save_count = 0
        self.invalid_session_dir = None
        self._reset_resume_state(is_resumed=False, initial_board=None)

        self.start_game_session(session_root_dir)

        if self.frame_buffer is not None and hasattr(self.frame_buffer, "clear"):
            self.frame_buffer.clear()

        # ① 画像受信スレッド（FIFO受け入れ）をON
        if self.receiver_server is not None and hasattr(self.receiver_server, "set_accepting_frames"):
            self.receiver_server.set_accepting_frames(True)

        # GobanViewer へ START 送信
        if hasattr(self.main_window, "send_command_to_viewer"):
            self.main_window.send_command_to_viewer("START")

        # ② GameLoop スレッドを始動
        self.is_recording = True
        self.game_loop_manager.start_loop()
        self._start_loop_thread()
        print("[AppController] ✔ START完了：FIFO受け入れと GameLoop スレッドを始動しました。")

    def _start_loop_thread(self):
        with self._loop_lock:
            if self._loop_thread is not None and self._loop_thread.is_alive():
                return
            self._loop_stop_requested = False
            self._loop_thread = threading.Thread(
                target=self._run_game_loop_worker,
                name="AppControllerGameLoop",
                daemon=True,
            )
            self._loop_thread.start()

    def _pop_fifo_frame(self):
        """FIFOから1件取り出し、with ブロック内でバイト列をコピーして返す。"""
        buf = self.frame_buffer
        if buf is None:
            return None
        if hasattr(buf, "pop"):
            return buf.pop(timeout=0.05) if "timeout" in buf.pop.__code__.co_varnames else buf.pop()
        if hasattr(buf, "acquire_head"):
            with buf.acquire_head() as frame:
                if frame is None:
                    return None
                png_bytes = bytes(frame.png_data) if frame.png_data else b""
                if not png_bytes:
                    return None
                jpeg_bytes = bytes(frame.jpeg_data) if frame.jpeg_data else None
                return BufferedFrame(
                    seq=frame.seq,
                    png_data=png_bytes,
                    jpeg_data=jpeg_bytes,
                    received_at=frame.received_at,
                )
        return None

    def _decode_png_to_matrix(self, png_bytes: bytes):
        nparr = np.frombuffer(png_bytes, np.uint8)
        board_bgr = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        if board_bgr is None or board_bgr.size == 0:
            return None, None
        self.latest_frame = board_bgr
        self.latest_png_bytes = png_bytes
        if self.inference_engine is None:
            return board_bgr, None
        h, w = board_bgr.shape[:2]
        grid = self.inference_engine.create_arithmetic_grid(float(w), float(h))
        detected_matrix, _ = self.inference_engine.predict_stones(board_bgr, grid)
        if detected_matrix is None:
            return board_bgr, None
        matrix = [
            [int(v.value) if hasattr(v, "value") else int(v) for v in row]
            for row in detected_matrix
        ]
        return board_bgr, matrix

    def _run_game_loop_worker(self):
        """
        GameLoopスレッド（1回転ごとにFIFO消費→361切出し/CNN→検証→結果返却→次ステップ許可待ち）。
        """
        print("[GameLoop] ▶ スレッドを開始しました。")
        try:
            while self.is_recording and not self._loop_stop_requested:
                if self.awaiting_user_intervention:
                    time.sleep(0.05)
                    continue

                frame = self._pop_fifo_frame()
                if frame is None:
                    time.sleep(0.02)
                    continue

                png_data = getattr(frame, "png_data", None)
                if png_data is None and isinstance(frame, (bytes, bytearray)):
                    png_data = bytes(frame)
                if not png_data:
                    self.game_loop_manager.allow_next_step()
                    continue

                board_bgr, matrix = self._decode_png_to_matrix(png_data)
                if matrix is None:
                    self.game_loop_manager.allow_next_step()
                    continue

                # 初回フレーム：初期設定フェーズ
                if not self.is_initial_loaded:
                    b_cnt = sum(1 for r in matrix for v in r if v == 1)
                    w_cnt = sum(1 for r in matrix for v in r if v == 2)
                    is_handicap = (w_cnt == 0 and b_cnt >= 2)
                    is_resume = (b_cnt > 0 or w_cnt > 0) and not is_handicap
                    mode = StartMode.RESUME if is_resume else StartMode.NORMAL
                    init_turn = 2 if is_handicap else 1
                    mode_label = (
                        f"置き碁 ({b_cnt}子)" if is_handicap
                        else ("対局中途再開 (Resume)" if is_resume else "互先 (Even Game)")
                    )
                    self.ui_mode_updated.emit(mode_label)
                    self.ui_view_switch_requested.emit(1)
                    self.confirm_setup_and_start_recording(
                        game_settings=GameSettings(
                            start_mode=mode,
                            black_player=self.game_settings.black_player,
                            white_player=self.game_settings.white_player,
                            komi=0.0 if is_handicap else self.game_settings.komi,
                        ),
                        initial_board=matrix,
                        next_turn_color=init_turn,
                    )
                    self.game_loop_manager.allow_next_step()
                    continue

                # 1回転分の検証・結果返却を要求（結果は _handle_step_result で集約）
                self.game_loop_manager.prepare_next_step_wait()
                self.game_loop_manager.process_board_matrix(matrix)

                # AppController からの「次へ進め」信号を待つ
                if not self.game_loop_manager.wait_for_next_step(timeout=0.05):
                    break
        except Exception as e:
            print(f"[GameLoop] ⚠️ スレッド例外: {e}")
        finally:
            print("[GameLoop] ■ スレッドを終了しました。")

    @Slot(dict)
    def _handle_step_result(self, result: Dict[str, Any]):
        """GameLoop 1回転分の結果を受け取り、状態・棋譜・UIを更新して次ステップを許可する。"""
        status = result.get("status", "")
        moves = result.get("moves") or []
        board = result.get("board")
        next_turn_color = int(result.get("next_turn_color", self.game_loop_manager.next_turn_color))
        b_caps = int(result.get("black_captures", self.game_loop_manager.black_captures))
        w_caps = int(result.get("white_captures", self.game_loop_manager.white_captures))

        for mv in moves:
            color_char = mv.get("color_char") or ("B" if mv.get("color") == 1 else "W")
            row = int(mv["row"])
            col = int(mv["col"])
            if self.game_tree is not None:
                self.game_tree.add_move(color=color_char, coord=(row, col))
            self.first_move_decided = True
            next_turn_int = 2 if color_char == "B" else 1
            self.game_loop_manager.set_next_turn_color(next_turn_int, reason="AppController確定")

        move_count = len(self.game_loop_manager.move_history)
        next_char = "B" if self.game_loop_manager.next_turn_color == 1 else "W"

        if board is not None:
            last_mv = moves[-1] if moves else None
            last_coord = (int(last_mv["col"]), int(last_mv["row"])) if last_mv else None
            self.ui_board_updated.emit(board, last_coord)

        self.ui_status_updated.emit(move_count, next_char, b_caps, w_caps)

        # 異常・ユーザー介入要求
        if result.get("requires_intervention"):
            self.awaiting_user_intervention = True
            reason = result.get("reason", "異常を検知しました。")
            self.intervention_required.emit(reason, result)
            return

        # 中途再開モード要求
        if result.get("requires_resume"):
            reason = result.get("reason", "論理矛盾")
            self._handle_invalid_move_detected(
                reason,
                result.get("added_coords", []),
                result.get("removed_coords", []),
            )
            self.is_resumed_game = True
            self.first_move_decided = False
            self.game_loop_manager.set_resume_first_move_pending(True)
            self.ui_mode_updated.emit("対局中途再開 (Resume)")
            print(f"[AppController] 🔄 中途再開定数へ切替: {reason}")

        # 次の GameLoop 回転へバトンを渡す
        self.game_loop_manager.allow_next_step()

    def resume_after_intervention(self):
        """ユーザー介入完了後、GameLoop の再開を許可する。"""
        self.awaiting_user_intervention = False
        self.game_loop_manager.allow_next_step()

    # ----------------------------------------------------------------------
    # UI 反映スロット（下請け）
    # ----------------------------------------------------------------------
    @Slot(int, str, int, int)
    def _apply_ui_status(self, move_count: int, next_char: str, b_caps: int, w_caps: int):
        if hasattr(self.main_window, "update_game_status"):
            self.main_window.update_game_status(move_count, next_char, b_caps, w_caps)

    @Slot(object, object)
    def _apply_ui_board(self, board_matrix, last_move):
        board_widget = getattr(self.main_window, "board_widget", None)
        if board_widget is not None and board_matrix is not None:
            board_widget.board_state = [row[:] for row in board_matrix]
            if last_move is not None:
                board_widget.last_move = last_move
            board_widget.update()

    @Slot(str)
    def _apply_ui_mode(self, mode_text: str):
        if hasattr(self.main_window, "_set_mode_status_text"):
            self.main_window._set_mode_status_text(mode_text)

    @Slot(int)
    def _apply_ui_view_switch(self, index: int):
        if hasattr(self.main_window, "view_stack"):
            self.main_window.view_stack.setCurrentIndex(index)

    @Slot(object)
    def handle_new_frame(self, frame_bgr):
        if frame_bgr is None:
            return
        self.frame_count += 1
        self.latest_frame = frame_bgr.copy()
        if self.is_recording:
            try:
                self.game_loop_manager.process_frame(frame_bgr, self.last_corners)
            except Exception as e:
                print(f"[AppController] メインループ処理例外: {e}")

    def confirm_setup_and_start_recording(self, game_settings=None, initial_board=None, next_turn_color: int = 1):
        """初期設定を確定し、確定済み基準盤面をセットして Game Loop を開始する。"""
        if game_settings:
            self.game_settings = game_settings

        if initial_board is not None:
            board_matrix = [row[:] for row in initial_board]
        elif self.latest_frame is not None:
            board_matrix = [[0] * 19 for _ in range(19)]
            try:
                h, w = self.latest_frame.shape[:2]
                grid = self.inference_engine.create_arithmetic_grid(float(w), float(h))
                board_layout, _ = self.inference_engine.predict_stones(self.latest_frame, grid)
                if board_layout is not None:
                    board_matrix = [
                        [int(stone.value) if hasattr(stone, "value") else int(stone) for stone in row]
                        for row in board_layout
                    ]
            except Exception as e:
                print(f"[AppController] CNN初期石解析例外: {e}")
        else:
            print("[AppController] 初回スナップショット受信による自動初期設定を待機します...")
            return

        start_mode = getattr(self.game_settings, "start_mode", StartMode.NORMAL)
        is_resume = (start_mode == StartMode.RESUME)
        self._reset_resume_state(is_resumed=is_resume, initial_board=board_matrix)

        self.game_tree = GameTree(
            self.game_settings if isinstance(self.game_settings, GameSettings) else GameSettings(),
            initial_board=board_matrix,
        )
        self.game_loop_manager.game_tree = self.game_tree
        init_turn = next_turn_color if next_turn_color in (1, 2) else 1
        self.game_loop_manager.initialize_board(board_matrix, next_turn_color=init_turn)
        self.game_loop_manager.set_resume_first_move_pending(is_resume)

        self.ui_board_updated.emit(board_matrix, None)
        self.is_recording = True
        self.is_initial_loaded = True
        self.game_loop_manager.start_loop()

    def sync_resumed_first_move_turn(self, first_color: int):
        if first_color not in (1, 2):
            return
        if self.is_resumed_game and not self.first_move_decided:
            self.first_move_decided = True
            next_color = 2 if first_color == 1 else 1
            self.game_loop_manager.set_resume_first_move_pending(False)
            self.game_loop_manager.set_next_turn_color(next_color, reason="中途再開 初手確定")

    def _handle_state_changed(self, state_msg: str):
        pass

    def _handle_warning(self, warn_msg: str):
        pass

    @Slot(str, list, list)
    def _handle_invalid_move_detected(self, reason: str, added_coords, removed_coords):
        if not self.invalid_save_enabled:
            return
        if self.invalid_save_count >= self.invalid_save_max_per_session:
            return
        try:
            if self.invalid_session_dir is None:
                stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                base_dir = Path(r"D:\_Down") / "GobanRecorder_Invalid"
                self.invalid_session_dir = base_dir / f"session_{stamp}"
                self.invalid_session_dir.mkdir(parents=True, exist_ok=True)

            self.invalid_save_count += 1
            idx = self.invalid_save_count
            ts = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]
            prefix = f"inv_{idx:03d}_{ts}"

            frame_saved = False
            if self.latest_frame is not None and getattr(self.latest_frame, "size", 0) > 0:
                img_path = self.invalid_session_dir / f"{prefix}.png"
                frame_saved = bool(cv2.imwrite(str(img_path), self.latest_frame))

            ctx = getattr(self.game_loop_manager, "last_invalid_context", None) or {}
            meta = {
                "index": idx,
                "timestamp": ts,
                "frame_count": self.frame_count,
                "frame_saved": frame_saved,
                "reason": reason,
                "added_coords": added_coords,
                "removed_coords": removed_coords,
                "context": ctx,
            }
            meta_path = self.invalid_session_dir / f"{prefix}.json"
            meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
        except Exception as e:
            print(f"[AppController] ⚠️ 不適切画像セット保存エラー: {e}")

    def build_sgf_content(self, result: Optional[str] = None) -> str:
        init_board = (
            self.initial_board_snapshot
            if self.initial_board_snapshot is not None
            else self.game_loop_manager.current_board_state
        )
        black_name = getattr(self.game_settings, "black_player", "黒番")
        white_name = getattr(self.game_settings, "white_player", "白番")
        komi = getattr(self.game_settings, "komi", 6.5)
        start_mode = getattr(self.game_settings, "start_mode", StartMode.NORMAL)
        handicap = 0
        if start_mode == StartMode.NORMAL and init_board is not None:
            b_cnt = sum(1 for r in init_board for v in r if (v.value if hasattr(v, "value") else v) == 1)
            w_cnt = sum(1 for r in init_board for v in r if (v.value if hasattr(v, "value") else v) == 2)
            if w_cnt == 0 and b_cnt >= 2:
                handicap = b_cnt
        next_char = "B" if self.game_loop_manager.next_turn_color == 1 else "W"
        moves = [dict(m) for m in self.game_loop_manager.move_history]
        return self.sgf_writer.generate_sgf_string(
            board_layout=init_board,
            board_size=19,
            komi=komi,
            handicap=handicap,
            black_player=black_name,
            white_player=white_name,
            next_player=next_char,
            moves=moves,
            result=result,
            include_initial_stones=True,
        )

    def save_segment_sgf(self) -> Path:
        sgf_text = self.build_sgf_content(result=None)
        target_dir = self.session_dir if self.session_dir is not None else self.sgf_writer.segment_dir
        return self.sgf_writer.save_next_segment_sgf(sgf_text, target_dir=target_dir)

    def save_final_sgf(self, file_path: str | Path, result: Optional[str] = None) -> Path:
        sgf_text = self.build_sgf_content(result=result)
        return self.sgf_writer.save_sgf_to_path(sgf_text, file_path)

    def stop_session_and_close(self, sgf_file_path: str | Path | None = None, result: Optional[str] = None):
        """STOP押下時の終了処理：FIFO停止→SGF保存→STOP送信→ループ停止→ウィンドウ終了。"""
        self._loop_stop_requested = True
        self.is_recording = False
        if self.receiver_server is not None and hasattr(self.receiver_server, "set_accepting_frames"):
            self.receiver_server.set_accepting_frames(False)

        if sgf_file_path:
            try:
                self.save_final_sgf(sgf_file_path, result=result)
            except Exception as e:
                print(f"[AppController] ⚠️ 最終SGF保存エラー: {e}")

        if hasattr(self.main_window, "send_command_to_viewer"):
            self.main_window.send_command_to_viewer("STOP")

        if self.game_loop_manager:
            self.game_loop_manager.stop_loop()

        if self._loop_thread and self._loop_thread.is_alive() and threading.current_thread() is not self._loop_thread:
            self._loop_thread.join(timeout=1.0)

        self.stop_camera()
        if self.main_window is not None:
            self.main_window.close()

    def reset_for_new_game(self):
        self._loop_stop_requested = True
        self.is_recording = False
        self.is_initial_loaded = False
        self.awaiting_user_intervention = False
        self.last_corners = None
        self.session_dir = None
        self.invalid_save_count = 0
        self.invalid_session_dir = None
        self.latest_frame = None
        self.frame_count = 0
        self._reset_resume_state(is_resumed=False, initial_board=None)
        if self.receiver_server is not None and hasattr(self.receiver_server, "set_accepting_frames"):
            self.receiver_server.set_accepting_frames(False)
        if self.game_loop_manager:
            self.game_loop_manager.stop_loop()
            self.game_loop_manager.reset_state()
        self.game_settings = GameSettings()
        self.game_tree = GameTree(self.game_settings)
        self.game_loop_manager.game_tree = self.game_tree

    def cleanup(self):
        self._loop_stop_requested = True
        self.is_recording = False
        if self.receiver_server is not None and hasattr(self.receiver_server, "set_accepting_frames"):
            self.receiver_server.set_accepting_frames(False)
        if self.game_loop_manager:
            self.game_loop_manager.stop_loop()
            self.game_loop_manager.reset_state()
        self.stop_camera()
        