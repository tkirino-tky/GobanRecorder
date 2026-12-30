r"""
ファイル名: goban_recorder/ui/main_window.py
説明: メインウィンドウ（下請け・表示担当）。
      右下JPGプレビューの全体Fit表示、WAIT/START/Stopボタン遷移、
      AppController中心の制御フローへの委譲、SGF/設定ダイアログ表示を担う。
"""

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path
import socket
import threading
import time
import urllib.request
import cv2
import numpy as np
from PySide6.QtCore import Qt, Slot, QTimer, Signal, QSettings, QStandardPaths
from PySide6.QtGui import QImage, QPixmap, QAction
from PySide6.QtWidgets import (
    QHBoxLayout,
    QVBoxLayout,
    QLabel,
    QLineEdit,
    QMainWindow,
    QPushButton,
    QWidget,
    QStackedWidget,
    QTabWidget,
    QGroupBox,
    QDoubleSpinBox,
    QSizePolicy,
    QFormLayout,
    QFileDialog,
    QInputDialog,
    QMessageBox,
    QDialog,
    QDialogButtonBox,
    QCheckBox,
    QSpinBox,
)

from goban_recorder.ui.board_widget import BoardWidget
from goban_recorder.ui.game_model import GameTree, GameSettings, StartMode
from goban_recorder.network.receiver_server import ReceiverServerManager
from goban_recorder.models.game_state import GameState, BoardCoordinateStyle
from goban_recorder.processing.fifo_frame_buffer import FifoFrameRingBuffer
from goban_recorder.export.sgf_writer import save_gap_diff_json
from goban_recorder.config import DebugConfig


class MainWindow(QMainWindow):
    # ワーカースレッドで取得した右下プレビュー画像を UI メインスレッドへ安全に届けるシグナル
    _preview_ready = Signal(bytes)

    SETTINGS_ORG = "GobanRecorder"
    SETTINGS_APP = "GobanRecorder"

    # この高さ（px）以上ならタブを外して1画面表示、さらに縮めたときだけタブ表示へ切替
    _FLAT_LAYOUT_HEIGHT_THRESHOLD = 580

    def __init__(self, parent=None):
        super().__init__(parent=parent)
        self.setWindowTitle("GobanRecorder - 碁盤対局自動記録")
        self.setMinimumSize(740, 520)
        self.resize(980, 680)

        self.controller = None
        self.game_tree = None
        self.game_state = GameState()

        self._is_ready = False
        self._remote_ready_received = False
        self._is_initial_loaded = False
        self._is_resumed_mode = False
        self._first_move_decided = False
        self._initial_board_for_sgf = None
        self._closing = False
        self._is_flat_right_pane = None
        self._mode_text_value = "自動判別待機中..."

        # セッション内セグメント・差分JSON・圧縮JPG管理用（表示・保存連番は1始まり）
        self._segment_seq: int = 0
        self._gap_seq: int = 0
        self._last_saved_segment_name: str | None = None
        self._last_saved_segment_board: list[list[int]] | None = None
        self._last_saved_segment_last_color: str | None = None
        self._last_snapshot_saved_move: int = -1

        # 対局経過時計（第一手確定で開始・全体通し計測）
        self._game_start_monotonic: float | None = None
        self._elapsed_seconds: int = 0
        self.elapsed_timer = QTimer(self)
        self.elapsed_timer.setInterval(1000)
        self.elapsed_timer.timeout.connect(self._on_elapsed_timer_tick)

        # 静かな中途再開切替
        self._auto_resume_test_move_limit: int | None = None
        self._segment_auto_switch_done_for_move: int = -1
        self._consecutive_invalid_count: int = 0
        self._max_consecutive_invalid_before_resume: int = 1

        # 不正判定時の診断画像保存用
        self._prev_png_bytes = None
        self._latest_png_bytes = None
        self._latest_png_seq: int = 0
        self._latest_png_recv_time: float = 0.0
        self._last_processed_png_seq: int = 0
        self._latest_jpeg_bytes = None
        self._latest_detected_matrix = None
        self._last_invalid_save_time = 0.0
        self._last_invalid_sig = None
        self._invalid_signal_connected = False

        # 合格画像保存用
        self._accepted_base_dir = Path(r"D:\_Down\GobanRecorder_Accepted")
        self._accepted_session_dir: Path | None = None
        self._accepted_saved_count: int = 0

        # 受信FIFOとI/Oエグゼキュータ（主役ループと制御は AppController が担当）
        self._worker_lock = threading.Lock()
        self._frame_ring_buffer = FifoFrameRingBuffer()
        self._io_executor = ThreadPoolExecutor(max_workers=2, thread_name_prefix="GobanPollIO")
        self._preview_ready.connect(self._update_preview_pixmap)

        # GobanViewer（Android端末）のIPアドレス保持用
        self.viewer_ip = None

        self._init_menu_bar()
        self._init_ui()

        # 通信サーバーマネージャーの初期化・バックグラウンド起動 (ポート8080)
        self.server_manager = ReceiverServerManager(port=8080)
        self.server_manager.set_frame_buffer(self._frame_ring_buffer)
        self.server_manager.signals.log_message.connect(self._on_server_log)
        self.server_manager.signals.enable_start_btn.connect(self._on_remote_ready_received)
        if hasattr(self.server_manager.signals, "data_received"):
            self.server_manager.signals.data_received.connect(self._on_images_received)
        if hasattr(self.server_manager.signals, "preview_jpeg_received"):
            self.server_manager.signals.preview_jpeg_received.connect(self._on_preview_jpeg_received)
        if hasattr(self.server_manager.signals, "ready_client_ip"):
            self.server_manager.signals.ready_client_ip.connect(self._on_viewer_ip_captured)

        self.server_manager.start_server()

        # 能動ポーリングタイマーは停止状態で保持
        self.snapshot_timer = QTimer(self)
        self.snapshot_timer.setInterval(300)
        self.snapshot_timer.timeout.connect(self._fetch_snapshot_from_phone)

    # --------------------------------------------------------------------------
    # 右ペインの自動切替
    # --------------------------------------------------------------------------
    def _set_mode_status_text(self, mode_text: str):
        self._mode_text_value = mode_text
        if hasattr(self, "label_mode_status"):
            self.label_mode_status.setText(mode_text)

    def _apply_right_pane_layout(self, force_flat: bool | None = None):
        if not hasattr(self, "right_tabs"):
            return
        use_flat = (
            (self.height() >= self._FLAT_LAYOUT_HEIGHT_THRESHOLD)
            if force_flat is None
            else bool(force_flat)
        )
        if use_flat == self._is_flat_right_pane:
            return
        self._is_flat_right_pane = use_flat

        if use_flat:
            self.right_tabs.hide()
            self.flat_right_panel.show()
            self.flat_top_layout.addWidget(self.mode_group_box)
            self.flat_top_layout.addWidget(self.settings_group_box)
            self.flat_top_layout.addWidget(self.status_group_box)
            self.flat_preview_layout.addWidget(self.live_preview_label)
        else:
            self.flat_right_panel.hide()
            self.right_tabs.show()
            self.status_tab_top_layout.addWidget(self.status_group_box)
            self.status_tab_preview_layout.addWidget(self.live_preview_label)
            self.settings_tab_layout.insertWidget(0, self.mode_group_box)
            self.settings_tab_layout.insertWidget(1, self.settings_group_box)

        self._set_mode_status_text(self._mode_text_value)

        if self._latest_jpeg_bytes:
            QTimer.singleShot(0, lambda: self._update_preview_pixmap(self._latest_jpeg_bytes))

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._apply_right_pane_layout()
        if self._latest_jpeg_bytes:
            QTimer.singleShot(0, lambda: self._update_preview_pixmap(self._latest_jpeg_bytes))

    # --------------------------------------------------------------------------
    # 開始/停止ボタン状態ヘルパー
    # --------------------------------------------------------------------------
    def _set_ready_button_wait_disabled(self):
        self._remote_ready_received = False
        self.btn_ready_stop.setText("WAIT")
        self.btn_ready_stop.setEnabled(False)
        self.btn_ready_stop.setToolTip("GobanViewer からの Ready 信号を待機中です...")
        self.btn_ready_stop.setStyleSheet("""
            QPushButton {
                background-color: #465a52;
                color: #b7cbc2;
                font-size: 16px;
                font-weight: bold;
                border: 2px solid #354740;
                border-radius: 6px;
            }
        """)

    def _set_ready_button_start_enabled(self):
        self.btn_ready_stop.setText("START")
        self.btn_ready_stop.setEnabled(True)
        self.btn_ready_stop.setToolTip("GobanViewer 側の準備が完了しました！クリックして対局記録を開始できます")
        self.btn_ready_stop.setStyleSheet("""
            QPushButton {
                background-color: qlineargradient(x1:0, y1:0, x2:0, y2:1, stop:0 #4CAF50, stop:1 #388E3C);
                color: white;
                font-size: 16px;
                font-weight: bold;
                border: 2px solid #2E7D32;
                border-radius: 6px;
            }
            QPushButton:hover {
                background-color: qlineargradient(x1:0, y1:0, x2:0, y2:1, stop:0 #66BB6A, stop:1 #43A047);
            }
            QPushButton:pressed {
                background-color: qlineargradient(x1:0, y1:0, x2:0, y2:1, stop:0 #388E3C, stop:1 #2E7D32);
            }
        """)

    def set_start_button_ready(self, enabled: bool):
        """AppController からの Ready 通知を受けて WAIT/START を切り替える。"""
        self._remote_ready_received = bool(enabled)
        if not self._is_ready:
            if enabled:
                self._set_ready_button_start_enabled()
            else:
                self._set_ready_button_wait_disabled()

    def _restore_ready_button_after_session_end(self):
        if self._remote_ready_received:
            self._set_ready_button_start_enabled()
        else:
            self._set_ready_button_wait_disabled()

    # --------------------------------------------------------------------------
    # QSettings による保存先・スナップショット設定管理
    # --------------------------------------------------------------------------
    def _default_dirs(self) -> tuple[Path, Path]:
        docs = Path(QStandardPaths.writableLocation(QStandardPaths.StandardLocation.DocumentsLocation))
        appdata = Path(QStandardPaths.writableLocation(QStandardPaths.StandardLocation.AppDataLocation))
        return appdata / "Sessions", docs / "GobanRecorder"

    def _load_recorder_settings(self) -> dict:
        default_session, default_final = self._default_dirs()
        qs = QSettings(self.SETTINGS_ORG, self.SETTINGS_APP)
        session_root = Path(str(qs.value("session_root_dir", str(default_session)) or default_session))
        final_sgf_dir = Path(str(qs.value("final_sgf_dir", str(default_final)) or default_final))
        snapshot_enabled = qs.value("snapshot_enabled", True, type=bool)
        snapshot_interval = max(1, qs.value("snapshot_interval", 10, type=int))
        snapshot_quality = min(95, max(30, qs.value("snapshot_jpeg_quality", 68, type=int)))
        return {
            "session_root_dir": session_root,
            "final_sgf_dir": final_sgf_dir,
            "snapshot_enabled": snapshot_enabled,
            "snapshot_interval": snapshot_interval,
            "snapshot_jpeg_quality": snapshot_quality,
        }

    def _pick_dir_into_lineedit(self, line_edit: QLineEdit, title: str):
        selected = QFileDialog.getExistingDirectory(self, title, line_edit.text())
        if selected:
            line_edit.setText(selected)

    def _open_storage_settings_dialog(self):
        cfg = self._load_recorder_settings()
        dlg = QDialog(self)
        dlg.setWindowTitle("保存先フォルダ設定")
        layout = QFormLayout(dlg)

        edit_session = QLineEdit(str(cfg["session_root_dir"]), dlg)
        btn_session = QPushButton("参照...", dlg)
        btn_session.clicked.connect(
            lambda: self._pick_dir_into_lineedit(edit_session, "セッション・証拠データ保存先")
        )
        row_session = QHBoxLayout()
        row_session.addWidget(edit_session)
        row_session.addWidget(btn_session)

        edit_final = QLineEdit(str(cfg["final_sgf_dir"]), dlg)
        btn_final = QPushButton("参照...", dlg)
        btn_final.clicked.connect(
            lambda: self._pick_dir_into_lineedit(edit_final, "完成SGF保存先")
        )
        row_final = QHBoxLayout()
        row_final.addWidget(edit_final)
        row_final.addWidget(btn_final)

        layout.addRow("セッション保存ルート:", row_session)
        layout.addRow("完成SGF保存先:", row_final)

        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel,
            parent=dlg,
        )
        buttons.accepted.connect(dlg.accept)
        buttons.rejected.connect(dlg.reject)
        layout.addRow(buttons)

        if dlg.exec() == QDialog.DialogCode.Accepted:
            qs = QSettings(self.SETTINGS_ORG, self.SETTINGS_APP)
            qs.setValue("session_root_dir", edit_session.text().strip())
            qs.setValue("final_sgf_dir", edit_final.text().strip())

    def _open_snapshot_settings_dialog(self):
        cfg = self._load_recorder_settings()
        dlg = QDialog(self)
        dlg.setWindowTitle("スナップショット保存設定")
        layout = QFormLayout(dlg)

        chk_enabled = QCheckBox("一定手数ごとの圧縮JPGを保存する", dlg)
        chk_enabled.setChecked(bool(cfg["snapshot_enabled"]))

        spin_interval = QSpinBox(dlg)
        spin_interval.setRange(1, 100)
        spin_interval.setValue(int(cfg["snapshot_interval"]))

        spin_quality = QSpinBox(dlg)
        spin_quality.setRange(30, 95)
        spin_quality.setValue(int(cfg["snapshot_jpeg_quality"]))

        layout.addRow(chk_enabled)
        layout.addRow("保存間隔（手数）:", spin_interval)
        layout.addRow("JPEG品質:", spin_quality)

        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel,
            parent=dlg,
        )
        buttons.accepted.connect(dlg.accept)
        buttons.rejected.connect(dlg.reject)
        layout.addRow(buttons)

        if dlg.exec() == QDialog.DialogCode.Accepted:
            qs = QSettings(self.SETTINGS_ORG, self.SETTINGS_APP)
            qs.setValue("snapshot_enabled", chk_enabled.isChecked())
            qs.setValue("snapshot_interval", spin_interval.value())
            qs.setValue("snapshot_jpeg_quality", spin_quality.value())

    def _current_segment_index_1based(self, after_save: bool = False) -> int:
        return max(1, self._segment_seq if after_save else self._segment_seq + 1)

    def _save_periodic_snapshot_jpg(
        self,
        move_count: int,
        tag: str = "move",
        force: bool = False,
        segment_index: int | None = None,
    ):
        cfg = self._load_recorder_settings()
        if not cfg["snapshot_enabled"] and not force:
            return
        if move_count < 1 and not force:
            return
        session_dir = getattr(self.controller, "session_dir", None)
        with self._worker_lock:
            png_bytes = self._latest_png_bytes
        if session_dir is None or not png_bytes or self._closing:
            return

        seg_idx = segment_index if segment_index is not None else self._current_segment_index_1based()
        move_num = max(1, int(move_count))
        quality = int(cfg["snapshot_jpeg_quality"])
        out_path = Path(session_dir) / f"seg{seg_idx:02d}_{tag}_{move_num:04d}.jpg"

        def _write_job(raw_png: bytes, dest: Path, jpg_quality: int):
            if self._closing:
                return
            try:
                nparr = np.frombuffer(raw_png, np.uint8)
                img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
                if img is None:
                    return
                dest.parent.mkdir(parents=True, exist_ok=True)
                cv2.imwrite(str(dest), img, [int(cv2.IMWRITE_JPEG_QUALITY), jpg_quality])
            except Exception as e:
                print(f"[Snapshot] ⚠️ 圧縮JPG保存エラー: {e}")

        self._io_executor.submit(_write_job, bytes(png_bytes), out_path, quality)

    # --------------------------------------------------------------------------
    # 経過時計制御
    # --------------------------------------------------------------------------
    def _format_elapsed_hms(self, total_seconds: int) -> str:
        secs = max(0, int(total_seconds))
        hours = secs // 3600
        minutes = (secs % 3600) // 60
        seconds = secs % 60
        return f"{hours:02d}:{minutes:02d}:{seconds:02d}"

    def _reset_elapsed_clock(self):
        self.elapsed_timer.stop()
        self._game_start_monotonic = None
        self._elapsed_seconds = 0
        if hasattr(self, "label_elapsed_time"):
            self.label_elapsed_time.setText("経過時間: 00:00:00")

    def start_elapsed_clock_if_needed(self):
        if self._game_start_monotonic is None:
            self._game_start_monotonic = time.monotonic()
            self._elapsed_seconds = 0
            if hasattr(self, "label_elapsed_time"):
                self.label_elapsed_time.setText("経過時間: 00:00:00")
            if not self.elapsed_timer.isActive():
                self.elapsed_timer.start()

    def stop_elapsed_clock(self):
        if self.elapsed_timer.isActive():
            self.elapsed_timer.stop()
        if self._game_start_monotonic is not None:
            self._elapsed_seconds = max(0, int(time.monotonic() - self._game_start_monotonic))
            if hasattr(self, "label_elapsed_time"):
                self.label_elapsed_time.setText(f"経過時間: {self._format_elapsed_hms(self._elapsed_seconds)}")

    @Slot()
    def _on_elapsed_timer_tick(self):
        if self._game_start_monotonic is None:
            return
        self._elapsed_seconds = max(0, int(time.monotonic() - self._game_start_monotonic))
        if hasattr(self, "label_elapsed_time"):
            self.label_elapsed_time.setText(f"経過時間: {self._format_elapsed_hms(self._elapsed_seconds)}")

    # --------------------------------------------------------------------------
    # 中途再開・診断保存（下請け）
    # --------------------------------------------------------------------------
    def _save_current_segment_silently(self) -> Path | None:
        try:
            glm = getattr(getattr(self, "controller", None), "game_loop_manager", None)
            last_board = (
                [r[:] for r in glm.current_board_state]
                if glm is not None and glm.current_board_state is not None
                else [r[:] for r in self.board_widget.board_state]
            )
            last_color = None
            if glm is not None and glm.move_history:
                last_mv = glm.move_history[-1]
                last_color = "B" if last_mv.get("color") in (1, "B") else "W"

            if self.controller and hasattr(self.controller, "save_segment_sgf"):
                saved_path = self.controller.save_segment_sgf()
            else:
                from goban_recorder.export.sgf_writer import SgfWriter
                writer = SgfWriter()
                board_data = (
                    self._initial_board_for_sgf
                    if self._initial_board_for_sgf is not None
                    else self.board_widget.board_state
                )
                sgf_str = writer.generate_sgf_string(
                    board_layout=board_data,
                    komi=self.komi_spinbox.value(),
                    black_player=self.input_black_name.text(),
                    white_player=self.input_white_name.text(),
                )
                saved_path = writer.save_next_segment_sgf(sgf_str)

            self._segment_seq += 1
            self._last_saved_segment_name = saved_path.name
            self._last_saved_segment_board = last_board
            self._last_saved_segment_last_color = last_color
            return saved_path
        except Exception as e:
            print(f"[AutoResume] ⚠️ 区間棋譜の自動保存に失敗しました: {e}")
            return None

    def _switch_to_silent_resumed_segment(self, base_board_matrix: list[list[int]], reason: str = ""):
        move_hint = 0
        glm = getattr(getattr(self, "controller", None), "game_loop_manager", None)
        if glm is not None:
            move_hint = len(glm.move_history)

        outgoing_seg_idx = self._current_segment_index_1based(after_save=False)
        self._save_periodic_snapshot_jpg(move_hint, tag="before_gap", force=True, segment_index=outgoing_seg_idx)
        prev_seg_path = self._save_current_segment_silently()
        saved_seg_idx = self._current_segment_index_1based(after_save=True)

        board_copy = [row[:] for row in base_board_matrix]
        self._initial_board_for_sgf = [row[:] for row in board_copy]
        self._is_initial_loaded = True
        self._is_resumed_mode = True
        self._first_move_decided = False
        self._consecutive_invalid_count = 0
        self._segment_auto_switch_done_for_move = -1

        if hasattr(self, "board_widget"):
            self.board_widget.last_move = None

        resume_settings = GameSettings(
            start_mode=StartMode.RESUME,
            black_player=self.input_black_name.text(),
            white_player=self.input_white_name.text(),
            komi=self.komi_spinbox.value(),
        )

        if self.controller:
            self.controller.confirm_setup_and_start_recording(
                game_settings=resume_settings,
                initial_board=board_copy,
                next_turn_color=1,
            )
            self._ensure_invalid_signal_connected()

        session_dir = getattr(self.controller, "session_dir", None)
        if session_dir is not None and self._last_saved_segment_board is not None:
            self._gap_seq += 1
            added, removed = [], []
            for r in range(19):
                for c in range(19):
                    prev_v = self._last_saved_segment_board[r][c]
                    curr_v = board_copy[r][c]
                    if prev_v == 0 and curr_v != 0:
                        added.append([r, c, curr_v])
                    elif prev_v != 0 and curr_v == 0:
                        removed.append([r, c, prev_v])
            expected_next = (
                "W" if self._last_saved_segment_last_color == "B"
                else ("B" if self._last_saved_segment_last_color == "W" else None)
            )
            next_seg_name = f"seg_{saved_seg_idx + 1:02d}.sgf"
            save_gap_diff_json(
                session_dir=Path(session_dir),
                gap_index=self._gap_seq,
                prev_segment=prev_seg_path.name if prev_seg_path else (self._last_saved_segment_name or ""),
                next_segment=next_seg_name,
                reason=reason,
                prev_last_color=expected_next,
                next_first_color=None,
                prev_board=self._last_saved_segment_board,
                next_board=board_copy,
                added_coords=added,
                removed_coords=removed,
            )

        incoming_seg_idx = self._current_segment_index_1based(after_save=False)
        self._save_periodic_snapshot_jpg(1, tag="after_gap", force=True, segment_index=incoming_seg_idx)

    def _ensure_invalid_signal_connected(self):
        if self._invalid_signal_connected:
            return
        glm = getattr(getattr(self, "controller", None), "game_loop_manager", None)
        if glm is not None and hasattr(glm, "invalid_move_detected"):
            glm.invalid_move_detected.connect(self._on_invalid_move_detected)
            self._invalid_signal_connected = True

    @Slot(str, list, list)
    def _on_invalid_move_detected(self, reason: str, added_coords: list, removed_coords: list):
        glm = getattr(getattr(self, "controller", None), "game_loop_manager", None)
        if glm is not None and hasattr(glm, "_clear_pending"):
            glm._clear_pending()
        self._consecutive_invalid_count += 1

    @Slot(str, object)
    def _on_intervention_required(self, reason: str, payload: dict):
        """AppController からの介入要求を受け、通知して再開命令を待つ。"""
        self._set_mode_status_text(f"要確認（介入待ち）: {reason}")
        QMessageBox.warning(
            self,
            "要確認・再開待ち",
            f"異常を検知しました。\n{reason}\n\n盤面を確認後、OK を押して再開してください。",
        )
        if self.controller and hasattr(self.controller, "resume_after_intervention"):
            self.controller.resume_after_intervention()

    def _init_menu_bar(self):
        menu_bar = self.menuBar()
        menu_bar.setStyleSheet("""
            QMenuBar {
                background-color: #1f382e;
                color: #ffffff;
                border-bottom: 1px solid #3d6b57;
                padding: 2px;
            }
            QMenuBar::item {
                padding: 4px 10px;
                background: transparent;
            }
            QMenuBar::item:selected {
                background-color: #356350;
            }
            QMenu {
                background-color: #233e33;
                color: #ffffff;
                border: 1px solid #4a8268;
            }
            QMenu::item:selected {
                background-color: #356350;
            }
        """)

        file_menu = menu_bar.addMenu("ファイル(&F)")

        act_new_game = QAction("新規対局 / リセット(&N)", self)
        act_new_game.triggered.connect(self._on_menu_new_game)
        file_menu.addAction(act_new_game)

        act_save_segment = QAction("途中棋譜を連番保存 (seg_XX.sgf)(&S)", self)
        act_save_segment.triggered.connect(self._on_menu_save_segment_sgf)
        file_menu.addAction(act_save_segment)

        file_menu.addSeparator()

        act_finish_save = QAction("対局終了・SGF保存(&E)...", self)
        act_finish_save.triggered.connect(self._on_menu_finish_and_save_sgf)
        file_menu.addAction(act_finish_save)

        file_menu.addSeparator()

        act_exit = QAction("終了(&X)", self)
        act_exit.triggered.connect(self.close)
        file_menu.addAction(act_exit)

        view_menu = menu_bar.addMenu("表示(&V)")

        act_toggle_view = QAction("カメラ映像 / 碁盤表示切替(&T)", self)
        act_toggle_view.triggered.connect(self._on_menu_toggle_view)
        view_menu.addAction(act_toggle_view)

        view_menu.addSeparator()

        act_coord_none = QAction("座標表示: なし", self)
        act_coord_none.triggered.connect(lambda: self._set_coordinate_style(BoardCoordinateStyle.NONE))
        view_menu.addAction(act_coord_none)

        act_coord_kiin = QAction("座標表示: 日本棋院方式", self)
        act_coord_kiin.triggered.connect(lambda: self._set_coordinate_style(BoardCoordinateStyle.KIIN))
        view_menu.addAction(act_coord_kiin)

        act_coord_kgs = QAction("座標表示: KGS方式", self)
        act_coord_kgs.triggered.connect(lambda: self._set_coordinate_style(BoardCoordinateStyle.KGS))
        view_menu.addAction(act_coord_kgs)

        settings_menu = menu_bar.addMenu("設定(&O)")

        act_storage_cfg = QAction("保存先フォルダ設定(&D)...", self)
        act_storage_cfg.triggered.connect(self._open_storage_settings_dialog)
        settings_menu.addAction(act_storage_cfg)

        act_snapshot_cfg = QAction("スナップショット保存設定(&S)...", self)
        act_snapshot_cfg.triggered.connect(self._open_snapshot_settings_dialog)
        settings_menu.addAction(act_snapshot_cfg)

        about_menu = menu_bar.addMenu("About(&A)")

        act_about = QAction("GobanRecorder について(&A)", self)
        act_about.triggered.connect(self._on_menu_about)
        about_menu.addAction(act_about)

    def _on_menu_new_game(self):
        self.snapshot_timer.stop()
        self._reset_elapsed_clock()
        self._is_ready = False
        self._is_initial_loaded = False
        self._is_resumed_mode = False
        self._first_move_decided = False
        self._initial_board_for_sgf = None
        self._segment_seq = 0
        self._gap_seq = 0
        self._last_saved_segment_name = None
        self._last_saved_segment_board = None
        self._last_saved_segment_last_color = None
        self._last_snapshot_saved_move = -1
        self._segment_auto_switch_done_for_move = -1
        self._consecutive_invalid_count = 0
        self._latest_detected_matrix = None
        self._last_invalid_sig = None
        self._accepted_session_dir = None
        self._accepted_saved_count = 0
        with self._worker_lock:
            self._latest_jpeg_bytes = None
            self._frame_ring_buffer.clear()

        self.komi_spinbox.setEnabled(True)
        self.input_black_name.setEnabled(True)
        self.input_white_name.setEnabled(True)
        self._restore_ready_button_after_session_end()

        if self.controller and hasattr(self.controller, "reset_for_new_game"):
            self.controller.reset_for_new_game()

        self.game_state = GameState()
        empty_board = [[0 for _ in range(19)] for _ in range(19)]
        self.board_widget.board_state = empty_board
        self.board_widget.last_move = None
        self.board_widget.update()

        self._set_mode_status_text("自動判別待機中...")
        self.label_turn_info.setText("手数: 0手目  |  次手番: -")
        self.label_captures.setText("アゲ石: 黒: 0個 | 白: 0個")
        self.view_stack.setCurrentIndex(0)
        if hasattr(self, "right_tabs"):
            self.right_tabs.setCurrentIndex(0)

    def _on_menu_save_segment_sgf(self):
        if self.controller and hasattr(self.controller, "save_segment_sgf"):
            saved_path = self.controller.save_segment_sgf()
            QMessageBox.information(self, "途中棋譜保存", f"途中棋譜を保存しました:\n{saved_path}")

    def _run_finish_dialog_and_save(self, close_app_after_save: bool = False) -> tuple[bool, Path | None, str | None]:
        result_options = [
            "黒投了 (B+Resign / 白中押勝)",
            "白投了 (W+Resign / 黒中押勝)",
            "終局 (双方合意・ダメ詰め完了)",
            "中断 (対局中断・打ち掛け)",
        ]
        choice, ok = QInputDialog.getItem(
            self,
            "対局終了・終了理由の登録",
            "終了理由を選択してください:\n（※終局時は地合い計算を行わず棋譜を保存します）",
            result_options,
            0,
            False,
        )
        if not ok:
            return False, None, None

        if choice.startswith("黒投了"):
            sgf_result = "W+R"
        elif choice.startswith("白投了"):
            sgf_result = "B+R"
        elif choice.startswith("終局"):
            sgf_result = "Void"
        else:
            sgf_result = ""

        cfg = self._load_recorder_settings()
        cfg["final_sgf_dir"].mkdir(parents=True, exist_ok=True)
        default_name = str(cfg["final_sgf_dir"] / f"game_{datetime.now().strftime('%Y%m%d_%H%M%S')}.sgf")
        file_path, _ = QFileDialog.getSaveFileName(
            self,
            "SGFファイルの保存先を指定",
            default_name,
            "SGF Files (*.sgf);;All Files (*)",
        )
        if not file_path:
            return False, None, None

        if self.controller and hasattr(self.controller, "save_final_sgf"):
            saved_path = self.controller.save_final_sgf(file_path, result=sgf_result or None)
        else:
            saved_path = Path(file_path)

        QMessageBox.information(
            self,
            "SGF保存完了",
            f"終了理由: {choice}\nSGFファイルを保存しました:\n{saved_path}",
        )
        return True, saved_path, sgf_result or None

    def _on_menu_finish_and_save_sgf(self):
        self._run_finish_dialog_and_save(close_app_after_save=False)

    def _on_menu_toggle_view(self):
        next_idx = 1 if self.view_stack.currentIndex() == 0 else 0
        self.view_stack.setCurrentIndex(next_idx)

    def _set_coordinate_style(self, style: BoardCoordinateStyle):
        if hasattr(self.board_widget, "coordinate_style"):
            self.board_widget.coordinate_style = style
            self.board_widget.update()

    def _on_menu_about(self):
        QMessageBox.about(
            self,
            "About GobanRecorder",
            "GobanRecorder\nPC (Windows / PySide6) 碁盤対局自動記録アプリケーション",
        )

    def _init_ui(self):
        main_widget = QWidget()
        self.setCentralWidget(main_widget)

        main_widget.setStyleSheet("""
            QWidget {
                background-color: #2b4c3f;
                color: #ffffff;
                font-family: 'Meiryo', 'Segoe UI', sans-serif;
            }
            QGroupBox {
                border: 2px solid #3d6b57;
                border-radius: 6px;
                margin-top: 8px;
                font-weight: normal;
                background-color: #233e33;
                padding-top: 8px;
            }
            QGroupBox::title {
                subcontrol-origin: margin;
                subcontrol-position: top left;
                padding: 0 5px;
                font-size: 12px;
                font-weight: normal;
                color: #b7cbc2;
            }
            QTabWidget::pane {
                border: 2px solid #3d6b57;
                border-radius: 6px;
                background-color: #233e33;
            }
            QTabBar::tab {
                background-color: #1c3329;
                color: #b7cbc2;
                padding: 6px 14px;
                border: 1px solid #3d6b57;
                border-bottom: none;
                border-top-left-radius: 5px;
                border-top-right-radius: 5px;
                font-weight: bold;
            }
            QTabBar::tab:selected {
                background-color: #356350;
                color: #ffffff;
            }
            QLineEdit, QDoubleSpinBox {
                background-color: #1a2e25;
                border: 1px solid #4a8268;
                border-radius: 4px;
                padding: 4px;
                color: #ffffff;
            }
            QPushButton {
                background-color: #356350;
                border: 1px solid #529679;
                border-radius: 4px;
                padding: 6px;
                color: white;
                font-weight: bold;
            }
            QPushButton:hover {
                background-color: #427c64;
            }
            QPushButton:pressed {
                background-color: #284f3e;
            }
        """)

        root_layout = QVBoxLayout(main_widget)
        root_layout.setContentsMargins(10, 10, 10, 10)
        root_layout.setSpacing(8)

        top_bar_layout = QHBoxLayout()
        local_ip = self._get_local_ip()
        self.label_pc_ip = QLabel(f"💡 GobanViewer: http://{local_ip}:8080")
        self.label_pc_ip.setStyleSheet("font-size: 14px; font-weight: bold; color: #a3ffce; padding: 4px;")
        self.label_pc_ip.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)
        self.label_pc_ip.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        top_bar_layout.addWidget(self.label_pc_ip)

        self.btn_ready_stop = QPushButton("WAIT")
        self.btn_ready_stop.setFixedSize(140, 42)
        self._set_ready_button_wait_disabled()
        self.btn_ready_stop.clicked.connect(self._on_ready_stop_clicked)
        top_bar_layout.addWidget(self.btn_ready_stop)
        root_layout.addLayout(top_bar_layout)

        content_layout = QHBoxLayout()
        content_layout.setSpacing(10)

        self.view_stack = QStackedWidget()
        self.view_stack.setMinimumSize(320, 320)
        self.view_stack.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)

        self.video_label = QLabel("GobanViewerからの接続待機中...")
        self.video_label.setStyleSheet(
            "background-color: #11221b; color: #a0c2b2; font-size: 16px; border: 2px solid #3d6b57; border-radius: 6px;"
        )
        self.video_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.video_label.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.view_stack.addWidget(self.video_label)

        self.board_widget = BoardWidget()
        self.board_widget.setMinimumSize(260, 260)
        self.board_widget.intersection_clicked.connect(self._on_board_clicked)
        self.view_stack.addWidget(self.board_widget)

        self.view_stack.setCurrentIndex(0)
        content_layout.addWidget(self.view_stack, stretch=3)

        self.mode_group_box = QGroupBox("対局方式 (自動判別)")
        mode_layout = QVBoxLayout(self.mode_group_box)
        mode_layout.setContentsMargins(6, 4, 6, 4)
        self.label_mode_status = QLabel("自動判別待機中...")
        self.label_mode_status.setStyleSheet("font-size: 14px; font-weight: bold; color: #d1f7e2; padding: 2px;")
        self.label_mode_status.setWordWrap(True)
        mode_layout.addWidget(self.label_mode_status)

        self.settings_group_box = QGroupBox("対局設定")
        settings_form = QFormLayout(self.settings_group_box)
        settings_form.setContentsMargins(8, 6, 8, 6)
        settings_form.setVerticalSpacing(5)
        self.input_white_name = QLineEdit("白番")
        self.input_black_name = QLineEdit("黒番")
        self.komi_spinbox = QDoubleSpinBox()
        self.komi_spinbox.setRange(-10.0, 20.0)
        self.komi_spinbox.setSingleStep(0.5)
        self.komi_spinbox.setValue(6.5)
        self.komi_spinbox.setDecimals(1)
        self.komi_spinbox.setMinimumWidth(100)
        settings_form.addRow("白番", self.input_white_name)
        settings_form.addRow("黒番", self.input_black_name)
        settings_form.addRow("コミ", self.komi_spinbox)

        self.status_group_box = QGroupBox("対局ステータス")
        status_layout = QVBoxLayout(self.status_group_box)
        status_layout.setContentsMargins(8, 6, 8, 6)
        status_layout.setSpacing(4)
        self.label_turn_info = QLabel("手数: 0手目  |  次手番: -")
        self.label_turn_info.setStyleSheet("font-size: 16px; font-weight: bold; color: #ffd54f; padding: 2px;")
        self.label_turn_info.setWordWrap(True)
        self.label_captures = QLabel("アゲ石: 黒: 0個 | 白: 0個")
        self.label_captures.setStyleSheet("font-size: 15px; font-weight: bold; color: #ffffff; padding: 2px;")
        self.label_elapsed_time = QLabel("経過時間: 00:00:00")
        self.label_elapsed_time.setStyleSheet("font-size: 15px; font-weight: bold; color: #e0f7ea; padding: 2px;")
        status_layout.addWidget(self.label_turn_info)
        status_layout.addWidget(self.label_captures)
        status_layout.addWidget(self.label_elapsed_time)

        self.live_preview_label = QLabel("映像待機中...")
        self.live_preview_label.setMinimumSize(140, 140)
        self.live_preview_label.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.live_preview_label.setStyleSheet(
            "background-color: #11221b; color: #a0c2b2; font-size: 13px; border: 2px solid #3d6b57; border-radius: 6px;"
        )
        self.live_preview_label.setAlignment(Qt.AlignmentFlag.AlignCenter)

        right_wrapper = QWidget()
        right_wrapper.setMinimumWidth(250)
        right_wrapper.setMaximumWidth(380)
        right_wrapper.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Expanding)
        right_wrapper_layout = QVBoxLayout(right_wrapper)
        right_wrapper_layout.setContentsMargins(0, 0, 0, 0)
        right_wrapper_layout.setSpacing(0)

        self.flat_right_panel = QWidget()
        flat_layout = QVBoxLayout(self.flat_right_panel)
        flat_layout.setContentsMargins(0, 0, 0, 0)
        flat_layout.setSpacing(8)
        self.flat_top_layout = QVBoxLayout()
        self.flat_top_layout.setSpacing(8)
        flat_layout.addLayout(self.flat_top_layout, stretch=0)
        self.flat_preview_layout = QVBoxLayout()
        self.flat_preview_layout.setContentsMargins(0, 0, 0, 0)
        flat_layout.addLayout(self.flat_preview_layout, stretch=1)
        right_wrapper_layout.addWidget(self.flat_right_panel)

        self.right_tabs = QTabWidget()
        status_tab = QWidget()
        status_tab_layout = QVBoxLayout(status_tab)
        status_tab_layout.setContentsMargins(8, 8, 8, 8)
        status_tab_layout.setSpacing(6)
        self.status_tab_top_layout = QVBoxLayout()
        status_tab_layout.addLayout(self.status_tab_top_layout, stretch=0)
        self.status_tab_preview_layout = QVBoxLayout()
        status_tab_layout.addLayout(self.status_tab_preview_layout, stretch=1)
        self.right_tabs.addTab(status_tab, "状態・映像")

        settings_tab = QWidget()
        self.settings_tab_layout = QVBoxLayout(settings_tab)
        self.settings_tab_layout.setContentsMargins(8, 8, 8, 8)
        self.settings_tab_layout.setSpacing(6)
        self.settings_tab_layout.addStretch(1)
        self.right_tabs.addTab(settings_tab, "対局設定")
        right_wrapper_layout.addWidget(self.right_tabs)

        content_layout.addWidget(right_wrapper, stretch=1)
        root_layout.addLayout(content_layout)
        self._apply_right_pane_layout()

    def set_controller(self, controller):
        self.controller = controller
        self._ensure_invalid_signal_connected()
        if controller is not None:
            if hasattr(controller, "set_frame_buffer"):
                controller.set_frame_buffer(self._frame_ring_buffer)
            if hasattr(controller, "bind_receiver_server"):
                controller.bind_receiver_server(self.server_manager)
            if hasattr(controller, "intervention_required"):
                controller.intervention_required.connect(self._on_intervention_required)

    def _get_local_ip(self) -> str:
        try:
            s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            s.connect(("8.8.8.8", 80))
            local_ip = s.getsockname()[0]
            s.close()
            return local_ip
        except Exception:
            try:
                return socket.gethostbyname(socket.gethostname())
            except Exception:
                return "127.0.0.1"

    def send_command_to_viewer(self, command: str):
        target_ip = self.viewer_ip or (getattr(self.controller, "viewer_ip", None) if self.controller else None)
        if not target_ip:
            print(f"[Cmd] ⚠️ viewer_ip 未取得のため {command} をスキップしました。", flush=True)
            return
        url = f"http://{target_ip}:8080/command"

        def _post():
            try:
                req = urllib.request.Request(
                    url,
                    data=command.encode("utf-8"),
                    headers={"Content-Type": "text/plain; charset=utf-8"},
                    method="POST",
                )
                with urllib.request.urlopen(req, timeout=1.0) as resp:
                    status = resp.status
                    body = resp.read()
                print(f"[Cmd] -> {url} ({command}) status={status} body={body[:200]!r}", flush=True)
            except Exception as e:
                print(f"[Cmd] ⚠️ {command} 送信失敗 ({url}): {e}", flush=True)

        threading.Thread(target=_post, daemon=True).start()

    def _send_command_to_viewer(self, command: str):
        self.send_command_to_viewer(command)

    @Slot(str)
    def _on_viewer_ip_captured(self, ip_str: str):
        self.viewer_ip = ip_str
        print(f"[UI] 💡 GobanViewerのIPアドレスを自動検出しました: {ip_str}")

    @Slot(bool)
    def _on_remote_ready_received(self, enabled: bool):
        self._remote_ready_received = bool(enabled)
        if not self._is_ready:
            self.set_start_button_ready(self._remote_ready_received)

    def _on_ready_stop_clicked(self):
        if not self._is_ready:
            self._reset_elapsed_clock()
            self._is_ready = True
            self._is_initial_loaded = False
            self._is_resumed_mode = False
            self._first_move_decided = False
            self._segment_seq = 0
            self._gap_seq = 0
            self._last_saved_segment_name = None
            self._last_saved_segment_board = None
            self._last_saved_segment_last_color = None
            self._last_snapshot_saved_move = -1
            self._segment_auto_switch_done_for_move = -1
            self._consecutive_invalid_count = 0
            self._latest_detected_matrix = None
            self._last_invalid_sig = None

            self.komi_spinbox.setEnabled(False)
            self.input_black_name.setEnabled(False)
            self.input_white_name.setEnabled(False)

            self.btn_ready_stop.setText("Stop")
            self.btn_ready_stop.setEnabled(True)
            self.btn_ready_stop.setStyleSheet("""
                QPushButton {
                    background-color: qlineargradient(x1:0, y1:0, x2:0, y2:1, stop:0 #F44336, stop:1 #C62828);
                    color: white;
                    font-size: 16px;
                    font-weight: bold;
                    border: 2px solid #B71C1C;
                    border-radius: 6px;
                }
                QPushButton:hover {
                    background-color: qlineargradient(x1:0, y1:0, x2:0, y2:1, stop:0 #E57373, stop:1 #D32F2F);
                }
            """)

            game_settings = GameSettings(
                start_mode=StartMode.NORMAL,
                black_player=self.input_black_name.text(),
                white_player=self.input_white_name.text(),
                komi=self.komi_spinbox.value(),
            )
            self.game_tree = GameTree(game_settings)
            cfg = self._load_recorder_settings()

            if self.controller and hasattr(self.controller, "start_recording_from_ui"):
                self.controller.start_recording_from_ui(game_settings, cfg["session_root_dir"])
            else:
                self.send_command_to_viewer("START")
        else:
            was_elapsed_active = self.elapsed_timer.isActive()
            self.elapsed_timer.stop()

            reply = QMessageBox.question(
                self,
                "記録停止の確認",
                "本当に記録を停止し、GobanViewer へ STOP を送信しますか？",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.No,
            )
            if reply != QMessageBox.StandardButton.Yes:
                if self._is_ready and was_elapsed_active:
                    self.elapsed_timer.start()
                return

            finished, saved_path, sgf_result = self._run_finish_dialog_and_save(close_app_after_save=False)
            if not finished:
                if self._is_ready and was_elapsed_active:
                    self.elapsed_timer.start()
                return

            self._is_ready = False
            self.stop_elapsed_clock()
            if self.controller and hasattr(self.controller, "stop_session_and_close"):
                self.controller.stop_session_and_close(sgf_file_path=saved_path, result=sgf_result)
            else:
                self.send_command_to_viewer("STOP")
                self.close()

    def _fetch_snapshot_from_phone(self):
        return

    def _on_board_clicked(self, col: int, row: int):
        if self.view_stack.currentIndex() != 1:
            return
        current_color = self.game_state.turn
        if self.game_state.play_move(col, row, current_color):
            self.board_widget.board_state = self.game_state.board.tolist()
            self.board_widget.last_move = (col, row)
            self.board_widget.update()

    def switch_to_board_view(self):
        self.view_stack.setCurrentIndex(1)

    def update_game_status(self, move_count: int, next_color_char: str, black_captures: int, white_captures: int):
        if move_count >= 1:
            self.start_elapsed_clock_if_needed()
        self._consecutive_invalid_count = 0

        if next_color_char == "B":
            turn_str = "黒番 (●)"
        elif next_color_char == "W":
            turn_str = "白番 (○)"
        else:
            turn_str = "-"
        self.label_turn_info.setText(f"手数: {move_count}手目  |  次手番: {turn_str}")
        self.label_captures.setText(f"アゲ石: 黒: {black_captures}個 | 白: {white_captures}個")

        cfg = self._load_recorder_settings()
        interval = int(cfg["snapshot_interval"])
        if (
            cfg["snapshot_enabled"]
            and move_count > 0
            and move_count % interval == 0
            and self._last_snapshot_saved_move != move_count
        ):
            self._last_snapshot_saved_move = move_count
            self._save_periodic_snapshot_jpg(move_count, tag="move")

    @Slot(str)
    def _on_server_log(self, message: str):
        print(f"[Server Log] {message}")

    @Slot(bytes, bytes)
    def _on_images_received(self, jpeg_data: bytes, png_data: bytes):
        if self._closing:
            return
        img_bytes = png_data or jpeg_data
        if not img_bytes:
            return
        with self._worker_lock:
            self._latest_png_bytes = img_bytes
            self._latest_jpeg_bytes = jpeg_data or img_bytes
        if threading.current_thread() is threading.main_thread():
            self._update_preview_pixmap(self._latest_jpeg_bytes)
        else:
            self._preview_ready.emit(self._latest_jpeg_bytes)

    @Slot(bytes)
    def _on_preview_jpeg_received(self, jpeg_data: bytes):
        if self._closing or not jpeg_data:
            return
        with self._worker_lock:
            self._latest_jpeg_bytes = jpeg_data
        if threading.current_thread() is threading.main_thread():
            self._update_preview_pixmap(jpeg_data)
        else:
            self._preview_ready.emit(jpeg_data)

    @Slot(bytes)
    def _update_preview_pixmap(self, jpeg_data: bytes):
        """右下プレビューへ JPG を全体 Fit（欠けなし・中央配置）ではめ込む。"""
        if self._closing or not jpeg_data:
            return
        q_img = QImage.fromData(jpeg_data)
        if q_img.isNull():
            return
        pixmap = QPixmap.fromImage(q_img)
        target_size = self.live_preview_label.size()
        if target_size.width() <= 0 or target_size.height() <= 0:
            return
        fitted_pixmap = pixmap.scaled(
            target_size,
            Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.SmoothTransformation,
        )
        self.live_preview_label.setPixmap(fitted_pixmap)

    def closeEvent(self, event):
        self._closing = True
        self.snapshot_timer.stop()
        self.stop_elapsed_clock()
        if hasattr(self.server_manager, "set_accepting_frames"):
            self.server_manager.set_accepting_frames(False)
        self._frame_ring_buffer.close()
        if hasattr(self, "controller") and self.controller:
            self.controller.cleanup()
        self._io_executor.shutdown(wait=False)
        event.accept()
        