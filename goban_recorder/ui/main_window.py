r"""
ファイル名: goban_recorder/ui/main_window.py
説明: メインウィンドウ（上部メニューバー・連番途中SGF保存・終局時SGF出力・
      中途再開対応・不正判定時の直前フレーム＋1000x1000＋361交点パッチ一覧保存（D:/_Down）・
      合格画像（CNNへ渡るフレーム）のセッション別保存（D:/_Down\GobanRecorder_Accepted）・
      プレビュー画像のCenter Crop対応・初期設定から本スタートへの明確な状態遷移・
      第一手確定起点の経過時計・自動連番SGF保存＆静かな中途再開切替・
      STOP押下時の確認ダイアログ・終了理由登録およびSGF保存後終了・START/STOP逆送対応・
      非同期ポーリング＆FIFOリングバッファ推論・ワーカースレッドからの右下プレビュー安全更新・
      処理時間計測ログ対応版・QSettings設定メニュー＆セッション別圧縮JPG・差分JSON保存対応版・
      スナップショットJPG保存の非同期化＆Ready受信連動WAIT/STARTボタン遷移対応版・
      IP表示復帰＆右ペイン幅いっぱいPreview＆タブ時対局方式1行化対応版）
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
    # ワーカースレッドで推論完了した 19x19 行列を UI メインスレッドへ安全に届けるシグナル
    _inference_ready = Signal(int, object, int, int)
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

        # 静かな中途再開切替（テスト用トリガは既定で無効 / 論理矛盾発生時即座切替）
        self._auto_resume_test_move_limit: int | None = None
        self._segment_auto_switch_done_for_move: int = -1
        self._consecutive_invalid_count: int = 0
        self._max_consecutive_invalid_before_resume: int = 1

        # 不正判定時の診断画像保存用（直前フレーム・現在フレーム・推論行列・クールダウン管理）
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

        # 合格画像（GobanViewerから届きCNNへ渡るフレーム）保存用
        self._accepted_base_dir = Path(r"D:\_Down\GobanRecorder_Accepted")
        self._accepted_session_dir: Path | None = None
        self._accepted_saved_count: int = 0

        # 非同期ポーリング＆FIFOリングバッファ推論ワーカー制御
        self._worker_lock = threading.Lock()
        self._poll_in_flight = False
        self._infer_loop_running = False
        self._frame_ring_buffer = FifoFrameRingBuffer()
        self._frame_available_event = threading.Event()
        self._poll_counter: int = 0
        self._io_executor = ThreadPoolExecutor(max_workers=2, thread_name_prefix="GobanPollIO")
        self._infer_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="GobanInfer")
        self._inference_ready.connect(self._apply_inference_result_on_ui)
        self._preview_ready.connect(self._update_preview_pixmap)

        # GobanViewer（Android端末）のIPアドレス保持用
        self.viewer_ip = None

        self._init_menu_bar()
        self._init_ui()

        # 通信サーバーマネージャーの初期化・バックグラウンド起動 (ポート8080)
        self.server_manager = ReceiverServerManager(port=8080)
        self.server_manager.signals.log_message.connect(self._on_server_log)
        self.server_manager.signals.data_received.connect(self._on_images_received)
        self.server_manager.signals.enable_start_btn.connect(self._on_remote_ready_received)

        if hasattr(self.server_manager.signals, 'ready_client_ip'):
            self.server_manager.signals.ready_client_ip.connect(self._on_viewer_ip_captured)

        self.server_manager.start_server()

        # GobanViewer から定期的に最新フレームを取りに行く非同期ポーリングタイマー (300ms間隔)
        self.snapshot_timer = QTimer(self)
        self.snapshot_timer.setInterval(300)
        self.snapshot_timer.timeout.connect(self._fetch_snapshot_from_phone)

    # --------------------------------------------------------------------------
    # 右ペインの自動切替（高さに余裕があればタブなし1画面、さらに縮めたらタブ表示）
    # --------------------------------------------------------------------------
    def _set_mode_status_text(self, mode_text: str):
        self._mode_text_value = mode_text
        if hasattr(self, "label_mode_status"):
            if self._is_flat_right_pane:
                self.label_mode_status.setText(f"対局方式: {mode_text}")
            else:
                # タブ表示時は「対局方式」の重複プレフィックスを削って1行に収める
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
        """GobanViewer の Ready 待機中（無効・WAIT表示）。"""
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
        """Ready 受信後・停止後の開始可能状態（有効・START表示）。"""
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

    def _restore_ready_button_after_session_end(self):
        """セッション終了/リセット時に Ready 受信状況へ応じて WAIT/START を復元する。"""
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
        """1始まりのセグメント番号を返す（保存前は現在区間、保存後は保存済み区間）。"""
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
                cv2.imwrite(
                    str(dest),
                    img,
                    [int(cv2.IMWRITE_JPEG_QUALITY), jpg_quality],
                )
            except Exception as e:
                print(f"[Snapshot] ⚠️ 圧縮JPG保存エラー: {e}")

        self._io_executor.submit(_write_job, bytes(png_bytes), out_path, quality)

    # --------------------------------------------------------------------------
    # 状態アクセスの独立ヘルパー群（FIFOリングバッファと排他制御）
    # --------------------------------------------------------------------------
    def _reset_frame_and_worker_state_locked(self):
        """_worker_lock 保持中にフレーム追跡と FIFO リングバッファを初期化する。"""
        self._prev_png_bytes = None
        self._latest_png_bytes = None
        self._latest_png_seq = 0
        self._latest_png_recv_time = 0.0
        self._last_processed_png_seq = 0
        self._latest_jpeg_bytes = None
        self._frame_ring_buffer.clear()

    def _reset_frame_and_worker_state(self):
        """フレーム追跡と FIFO リングバッファを安全に初期化する。"""
        with self._worker_lock:
            self._reset_frame_and_worker_state_locked()

    def _clear_pending_infer_job(self):
        """FIFO リングバッファ内の未処理フレームを安全に破棄する。"""
        self._frame_ring_buffer.clear()

    def _ensure_infer_worker_started(self):
        """FIFO リングバッファを先着順で消費する推論ループを開始する（多重起動防止）。"""
        with self._worker_lock:
            if self._closing:
                return
            if not self._infer_loop_running:
                self._infer_loop_running = True
                self._infer_executor.submit(self._run_inference_worker)
        self._frame_available_event.set()

    def _register_new_png_locked(self, png_data: bytes, seq_hint: int | None) -> tuple[bool, int]:
        """_worker_lock 保持中に新着 PNG の更新可否とシーケンス番号を決定する。"""
        if png_data == self._latest_png_bytes:
            return False, self._latest_png_seq

        self._prev_png_bytes = self._latest_png_bytes
        self._latest_png_bytes = png_data
        if seq_hint is not None and seq_hint > self._latest_png_seq:
            seq_val = seq_hint
        elif self._latest_png_seq <= self._last_processed_png_seq:
            seq_val = self._last_processed_png_seq + 1
        else:
            seq_val = self._latest_png_seq + 1

        self._latest_png_seq = seq_val
        self._latest_png_recv_time = time.monotonic()
        return True, seq_val

    def _mark_png_seq_processed(self, seq_val: int):
        """処理完了した PNG シーケンス番号を記録する。"""
        with self._worker_lock:
            if seq_val > self._last_processed_png_seq:
                self._last_processed_png_seq = seq_val

    # --------------------------------------------------------------------------
    # 経過時計制御（第一手確定で開始・STOPで停止）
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
        """第一手確定時に時計を開始する（すでに開始済みならそのまま維持）。"""
        if self._game_start_monotonic is None:
            self._game_start_monotonic = time.monotonic()
            self._elapsed_seconds = 0
            if hasattr(self, "label_elapsed_time"):
                self.label_elapsed_time.setText("経過時間: 00:00:00")
            if not self.elapsed_timer.isActive():
                self.elapsed_timer.start()
            print("[UI] ⏱ 第一手確定により対局時計を開始しました。")

    def stop_elapsed_clock(self):
        """対局時計を停止し、現時点の経過時間を確定表示する。"""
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
    # 静かな中途再開切替（自動連番SGF保存 ＋ 差分JSON記録 ＋ 現在盤面からの中途再開初期化）
    # --------------------------------------------------------------------------
    def _save_current_segment_silently(self) -> Path | None:
        """ダイアログを出さずに、現在までの棋譜を連番SGF（seg_XX.sgf）へ保存する。"""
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
            print(f"[AutoResume] 💾 区間棋譜を自動保存しました: {saved_path}")
            return saved_path
        except Exception as e:
            print(f"[AutoResume] ⚠️ 区間棋譜の自動保存に失敗しました: {e}")
            return None

    def _switch_to_silent_resumed_segment(self, base_board_matrix: list[list[int]], reason: str = ""):
        """
        対局者への通知やダイアログを出さず内部で静かに処理を進め、
        現在盤面をベースにした中途再開対局（次の初手色で手番確定）へ切り替える。
        """
        move_hint = 0
        glm = getattr(getattr(self, "controller", None), "game_loop_manager", None)
        if glm is not None:
            move_hint = len(glm.move_history)

        outgoing_seg_idx = self._current_segment_index_1based(after_save=False)
        self._save_periodic_snapshot_jpg(
            move_hint,
            tag="before_gap",
            force=True,
            segment_index=outgoing_seg_idx,
        )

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
        else:
            self.game_tree = GameTree(resume_settings, initial_board=board_copy)
            self.game_state.board = np.array(board_copy, dtype=int)
            self.board_widget.board_state = board_copy
            self.board_widget.last_move = None
            self.board_widget.update()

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
        self._save_periodic_snapshot_jpg(
            1,
            tag="after_gap",
            force=True,
            segment_index=incoming_seg_idx,
        )
        print(f"[AutoResume] 🔄 内部で静かに中途再開対局へ切り替えました（理由: {reason}）。次手番は初手で決定します。")

    def _start_accepted_session_dir(self):
        """対局スタート時に合格画像保存用のセッションサブフォルダを作成する。"""
        if not getattr(DebugConfig, "SAVE_ACCEPTED_DEBUG", False):
            self._accepted_session_dir = None
            self._accepted_saved_count = 0
            return
        try:
            stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            session_dir = self._accepted_base_dir / f"session_{stamp}"
            session_dir.mkdir(parents=True, exist_ok=True)
            self._accepted_session_dir = session_dir
            self._accepted_saved_count = 0
            print(f"[Debug AcceptedSave] 📁 合格画像保存先: {session_dir}")
        except Exception as e:
            print(f"[Debug AcceptedSave] ⚠️ フォルダ作成エラー: {e}")

    def _save_accepted_board_image(
        self,
        board_bgr: np.ndarray,
        png_bytes: bytes | None = None,
        jpeg_bytes: bytes | None = None,
        seq: int = 0,
    ):
        """干渉除外を通過して CNN へ渡る合格画像と、同時に届いた JPG 画像を保存する。"""
        if not getattr(DebugConfig, "SAVE_ACCEPTED_DEBUG", False):
            return
        if board_bgr is None or board_bgr.size == 0:
            return
        try:
            if self._accepted_session_dir is None:
                self._start_accepted_session_dir()
            if self._accepted_session_dir is None:
                return

            self._accepted_saved_count += 1
            idx = self._accepted_saved_count
            ts = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]
            out_png_path = self._accepted_session_dir / f"{idx:04d}_{ts}_seq{seq}_accepted.png"

            if png_bytes:
                out_png_path.write_bytes(png_bytes)
            else:
                cv2.imwrite(str(out_png_path), board_bgr)

            if jpeg_bytes:
                out_jpg_path = self._accepted_session_dir / f"{idx:04d}_{ts}_seq{seq}_preview.jpg"
                out_jpg_path.write_bytes(jpeg_bytes)
        except Exception as e:
            print(f"[Debug AcceptedSave] ⚠️ 合格画像保存エラー: {e}")

    def _ensure_invalid_signal_connected(self):
        if self._invalid_signal_connected:
            return
        glm = getattr(getattr(self, "controller", None), "game_loop_manager", None)
        if glm is not None and hasattr(glm, "invalid_move_detected"):
            glm.invalid_move_detected.connect(self._on_invalid_move_detected)
            self._invalid_signal_connected = True

    def _get_inference_engine(self):
        if hasattr(self, 'controller') and self.controller:
            ie = getattr(self.controller, 'inference_engine', None)
            if ie is not None:
                return ie
        if hasattr(self, '_inference_engine') and self._inference_engine is not None:
            return self._inference_engine
        return None

    def _extract_60x60_patch(self, board_bgr: np.ndarray, cx: float, cy: float, patch_size: int = 60) -> np.ndarray:
        """1000x1000盤面画像から指定中心座標 (cx, cy) の 60x60 パッチを切り出す。"""
        h, w = board_bgr.shape[:2]
        half = patch_size // 2
        x1 = int(round(cx)) - half
        y1 = int(round(cy)) - half
        x2 = x1 + patch_size
        y2 = y1 + patch_size

        pad_left = max(0, -x1)
        pad_top = max(0, -y1)
        pad_right = max(0, x2 - w)
        pad_bottom = max(0, y2 - h)

        sx1 = max(0, x1)
        sy1 = max(0, y1)
        sx2 = min(w, x2)
        sy2 = min(h, y2)

        crop = board_bgr[sy1:sy2, sx1:sx2]
        if pad_left or pad_top or pad_right or pad_bottom:
            crop = cv2.copyMakeBorder(
                crop, pad_top, pad_bottom, pad_left, pad_right, cv2.BORDER_REPLICATE
            )
        return crop

    def _save_361_patches_sheet(
        self,
        board_bgr: np.ndarray,
        detected_matrix: list,
        highlight_coords: set,
        out_dir: Path,
        ts: str,
    ):
        """361交点（19x19）の 60x60 切り出し画像一覧シートと問題座標の個別パッチを保存する。"""
        h, w = board_bgr.shape[:2]
        ie = self._get_inference_engine()
        if ie is not None and hasattr(ie, "create_arithmetic_grid"):
            grid = ie.create_arithmetic_grid(float(w), float(h))
        else:
            step_x = w / 19.5
            step_y = h / 19.5
            margin_x = 0.75 * step_x
            margin_y = 0.75 * step_y
            grid = [
                [(margin_x + c * step_x, margin_y + r * step_y) for c in range(19)]
                for r in range(19)
            ]

        cell_w, cell_h = 74, 82
        sheet = np.full((19 * cell_h, 19 * cell_w, 3), 30, dtype=np.uint8)

        for r in range(19):
            for c in range(19):
                cx, cy = grid[r][c]
                patch = self._extract_60x60_patch(board_bgr, cx, cy, patch_size=60)

                pred_val = 0
                if detected_matrix is not None and r < len(detected_matrix) and c < len(detected_matrix[r]):
                    pred_val = int(detected_matrix[r][c])

                if (r, c) in highlight_coords:
                    border_color = (0, 0, 255)
                    thickness = 3
                    patch_path = out_dir / f"patch_r{r}_c{c}_{ts}.png"
                    cv2.imwrite(str(patch_path), patch)
                elif pred_val == 1:
                    border_color = (255, 200, 0)
                    thickness = 2
                elif pred_val == 2:
                    border_color = (80, 230, 80)
                    thickness = 2
                else:
                    border_color = (90, 90, 90)
                    thickness = 1

                cell = np.full((cell_h, cell_w, 3), 24, dtype=np.uint8)
                px = (cell_w - 60) // 2
                py = 18
                cell[py:py + 60, px:px + 60] = patch
                cv2.rectangle(cell, (px - 1, py - 1), (px + 60, py + 60), border_color, thickness)

                pred_label = "E" if pred_val == 0 else ("B" if pred_val == 1 else "W")
                text = f"{r},{c}:{pred_label}"
                text_color = (120, 120, 255) if (r, c) in highlight_coords else (220, 220, 220)
                cv2.putText(cell, text, (4, 13), cv2.FONT_HERSHEY_SIMPLEX, 0.36, text_color, 1, cv2.LINE_AA)

                y0 = r * cell_h
                x0 = c * cell_w
                sheet[y0:y0 + cell_h, x0:x0 + cell_w] = cell

        sheet_path = out_dir / f"grid361_{ts}.png"
        cv2.imwrite(str(sheet_path), sheet)
        print(f"[Debug InvalidSave] 🧩 361交点パッチ一覧シートを保存しました: {sheet_path}")

    @Slot(str, list, list)
    def _on_invalid_move_detected(self, reason: str, added_coords: list, removed_coords: list):
        """論理矛盾・不正な石変化を検知した瞬間に pending を破棄し、現状盤面から中途再開へ切り替える。"""
        glm = getattr(getattr(self, "controller", None), "game_loop_manager", None)
        if glm is not None and hasattr(glm, "_clear_pending"):
            glm._clear_pending()

        self._consecutive_invalid_count += 1

        if getattr(DebugConfig, "SAVE_INVALID_DEBUG", False):
            now = time.monotonic()
            sig = (reason, tuple(added_coords), tuple(removed_coords))
            if not (sig == self._last_invalid_sig and (now - self._last_invalid_save_time) < 5.0):
                self._last_invalid_sig = sig
                self._last_invalid_save_time = now

                if not self._latest_png_bytes:
                    print("[Debug InvalidSave] ⚠️ 保存対象の PNG 画像がありません。")
                else:
                    out_dir = Path("D:/_Down")
                    out_dir.mkdir(parents=True, exist_ok=True)
                    ts = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]

                    if self._prev_png_bytes:
                        prev_path = out_dir / f"prev_before_invalid_{ts}.png"
                        prev_path.write_bytes(self._prev_png_bytes)

                    png_path = out_dir / f"invalid_{ts}.png"
                    png_path.write_bytes(self._latest_png_bytes)
                    print(
                        f"[Debug InvalidSave] 💾 不正判定画像を保存しました: {png_path} "
                        f"(理由: {reason}, 追加={added_coords}, 減少={removed_coords})"
                    )

                    nparr = np.frombuffer(self._latest_png_bytes, np.uint8)
                    board_bgr = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
                    if board_bgr is not None:
                        highlight = set(tuple(pt) for pt in added_coords) | set(tuple(pt) for pt in removed_coords)
                        self._save_361_patches_sheet(
                            board_bgr=board_bgr,
                            detected_matrix=self._latest_detected_matrix,
                            highlight_coords=highlight,
                            out_dir=out_dir,
                            ts=ts,
                        )

        if (
            self._is_ready
            and self._is_initial_loaded
            and self._consecutive_invalid_count >= self._max_consecutive_invalid_before_resume
            and self._latest_detected_matrix is not None
        ):
            self._switch_to_silent_resumed_segment(
                self._latest_detected_matrix,
                reason=f"論理矛盾検知({self._consecutive_invalid_count}回): {reason}",
            )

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
        self._reset_frame_and_worker_state()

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
        print("[UI] ✔ 新規対局にリセットしました。")

    def _on_menu_save_segment_sgf(self):
        if self.controller and hasattr(self.controller, "save_segment_sgf"):
            saved_path = self.controller.save_segment_sgf()
            QMessageBox.information(self, "途中棋譜保存", f"途中棋譜を保存しました:\n{saved_path}")
            return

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
        QMessageBox.information(self, "途中棋譜保存", f"途中棋譜を保存しました:\n{saved_path}")

    def _run_finish_dialog_and_save(self, close_app_after_save: bool = False) -> bool:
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
            return False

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
            return False

        if self.controller and hasattr(self.controller, "save_final_sgf"):
            saved_path = self.controller.save_final_sgf(file_path, result=sgf_result or None)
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
                result=sgf_result or None,
            )
            saved_path = writer.save_sgf_to_path(sgf_str, file_path)

        if self._is_ready:
            self._stop_recording_session()

        QMessageBox.information(
            self,
            "SGF保存完了",
            f"終了理由: {choice}\nSGFファイルを保存しました:\n{saved_path}",
        )

        if close_app_after_save:
            self.close()
        return True

    def _on_menu_finish_and_save_sgf(self):
        self._run_finish_dialog_and_save(close_app_after_save=False)

    def _on_menu_toggle_view(self):
        next_idx = 1 if self.view_stack.currentIndex() == 0 else 0
        self.view_stack.setCurrentIndex(next_idx)

    def _set_coordinate_style(self, style: BoardCoordinateStyle):
        if hasattr(self.board_widget, "coordinate_style"):
            self.board_widget.coordinate_style = style
            self.board_widget.update()
        elif hasattr(self.board_widget, "set_coordinate_style"):
            self.board_widget.set_coordinate_style(style)
            self.board_widget.update()

    def _on_menu_about(self):
        QMessageBox.about(
            self,
            "About GobanRecorder",
            "GobanRecorder\n"
            "PC (Windows / PySide6) 碁盤対局自動記録アプリケーション\n"
            "19x19 盤面追跡・SGF 出力対応",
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
                font-weight: bold;
                background-color: #233e33;
                padding-top: 8px;
            }
            QGroupBox::title {
                subcontrol-origin: margin;
                subcontrol-position: top left;
                padding: 0 5px;
                color: #d1f7e2;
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

        # 上部バー：左に PC IP アドレス表示、右に WAIT/START/Stop ボタン
        top_bar_layout = QHBoxLayout()

        local_ip = self._get_local_ip()
        ip_display_text = f"💡 GobanViewer: http://{local_ip}:8080"
        self.label_pc_ip = QLabel(ip_display_text)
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

        # 左ペイン：メイン表示（カメラ映像 / 碁盤）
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

        # 共通ウィジェット群（通常はフラット表示、極端に高さが縮まったときだけタブ表示）
        self.mode_group_box = QGroupBox("対局方式 (自動判別)")
        mode_layout = QVBoxLayout(self.mode_group_box)
        mode_layout.setContentsMargins(6, 4, 6, 4)
        self.label_mode_status = QLabel("自動判別待機中...")
        self.label_mode_status.setStyleSheet("font-size: 13px; font-weight: bold; color: #a3ffce; padding: 2px;")
        self.label_mode_status.setWordWrap(True)
        mode_layout.addWidget(self.label_mode_status)

        self.settings_group_box = QGroupBox("対局設定")
        settings_form = QFormLayout(self.settings_group_box)
        settings_form.setContentsMargins(8, 6, 8, 6)
        settings_form.setVerticalSpacing(5)
        self.input_black_name = QLineEdit("黒番")
        self.input_white_name = QLineEdit("白番")
        self.komi_spinbox = QDoubleSpinBox()
        self.komi_spinbox.setRange(-10.0, 20.0)
        self.komi_spinbox.setSingleStep(0.5)
        self.komi_spinbox.setValue(6.5)
        self.komi_spinbox.setDecimals(1)
        self.komi_spinbox.setMinimumWidth(100)
        settings_form.addRow("黒番プレイヤー:", self.input_black_name)
        settings_form.addRow("白番プレイヤー:", self.input_white_name)
        settings_form.addRow("コミ:", self.komi_spinbox)

        self.status_group_box = QGroupBox("対局ステータス")
        status_layout = QVBoxLayout(self.status_group_box)
        status_layout.setContentsMargins(8, 6, 8, 6)
        status_layout.setSpacing(4)
        self.label_turn_info = QLabel("手数: 0手目  |  次手番: -")
        self.label_turn_info.setStyleSheet("font-size: 14px; font-weight: bold; color: #ffd54f; padding: 2px;")
        self.label_turn_info.setWordWrap(True)
        self.label_captures = QLabel("アゲ石: 黒: 0個 | 白: 0個")
        self.label_captures.setStyleSheet("font-size: 13px; padding: 2px;")
        self.label_elapsed_time = QLabel("経過時間: 00:00:00")
        self.label_elapsed_time.setStyleSheet("font-size: 13px; padding: 2px;")
        status_layout.addWidget(self.label_turn_info)
        status_layout.addWidget(self.label_captures)
        status_layout.addWidget(self.label_elapsed_time)

        # Preview は右ペイン幅いっぱい＋余白を埋める高さで拡大
        self.live_preview_label = QLabel("映像待機中...")
        self.live_preview_label.setMinimumSize(140, 140)
        self.live_preview_label.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.live_preview_label.setStyleSheet(
            "background-color: #11221b; color: #a0c2b2; font-size: 13px; border: 2px solid #3d6b57; border-radius: 6px;"
        )
        self.live_preview_label.setAlignment(Qt.AlignmentFlag.AlignCenter)

        # 右ペインコンテナ
        right_wrapper = QWidget()
        right_wrapper.setMinimumWidth(250)
        right_wrapper.setMaximumWidth(380)
        right_wrapper.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Expanding)
        right_wrapper_layout = QVBoxLayout(right_wrapper)
        right_wrapper_layout.setContentsMargins(0, 0, 0, 0)
        right_wrapper_layout.setSpacing(0)

        # 1. フラット表示（通常時：タブなし）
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

        # 2. タブ表示（高さが極端に縮まったとき）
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

        # 初期サイズに合わせてフラット／タブを決定
        self._apply_right_pane_layout()

    def set_controller(self, controller):
        self.controller = controller
        self._ensure_invalid_signal_connected()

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

    def _send_command_to_viewer(self, command: str):
        """Ready 受信時に保持した GobanViewer IP へ /command を非同期 POST する。"""
        target_ip = self.viewer_ip
        if not target_ip:
            print(f"[Cmd] ⚠️ viewer_ip 未取得のため {command} をスキップしました。")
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
                    _ = resp.read()
                print(f"[Cmd] -> {url} ({command})")
            except Exception as e:
                print(f"[Cmd] ⚠️ {command} 送信失敗 ({url}): {e}")

        try:
            self._io_executor.submit(_post)
        except RuntimeError:
            print(f"[Cmd] ⚠️ executor 停止済みのため {command} をスキップしました。")

    @Slot(str)
    def _on_viewer_ip_captured(self, ip_str: str):
        self.viewer_ip = ip_str
        print(f"[UI] 💡 GobanViewerのIPアドレスを自動検出しました: {ip_str}")

    @Slot(bool)
    def _on_remote_ready_received(self, enabled: bool):
        print(f"[UI] GobanViewerからの Ready 信号を検知しました (enabled={enabled})。")
        self._remote_ready_received = bool(enabled)
        if not self._is_ready:
            if enabled:
                self._set_ready_button_start_enabled()
            else:
                self._set_ready_button_wait_disabled()

    def _stop_recording_session(self):
        self._is_ready = False
        self._is_initial_loaded = False
        self.snapshot_timer.stop()
        self.stop_elapsed_clock()
        self._clear_pending_infer_job()
        self._frame_available_event.set()

        self.komi_spinbox.setEnabled(True)
        self.input_black_name.setEnabled(True)
        self.input_white_name.setEnabled(True)

        self._restore_ready_button_after_session_end()

        if self.controller and hasattr(self.controller, 'cleanup'):
            self.controller.cleanup()

        print("[UI] ⏹ 記録を停止しました。")

    def _on_ready_stop_clicked(self):
        if not self._is_ready:
            self._ensure_invalid_signal_connected()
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
            self._reset_frame_and_worker_state()
            self._start_accepted_session_dir()

            cfg = self._load_recorder_settings()
            if self.controller and hasattr(self.controller, "start_game_session"):
                self.controller.start_game_session(cfg["session_root_dir"])

            self._ensure_infer_worker_started()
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

            self.snapshot_timer.start()
            self._send_command_to_viewer("START")
            print("[UI] ✔ スタートしました。初期盤面の自動設定フェーズを開始します。")

        else:
            was_snapshot_active = self.snapshot_timer.isActive()
            was_elapsed_active = self.elapsed_timer.isActive()
            self.snapshot_timer.stop()
            self.elapsed_timer.stop()

            reply = QMessageBox.question(
                self,
                "記録停止の確認",
                "本当に記録を停止し、GobanViewer へ STOP を送信しますか？",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.No,
            )
            if reply != QMessageBox.StandardButton.Yes:
                if self._is_ready and was_snapshot_active:
                    self.snapshot_timer.start()
                if self._is_ready and was_elapsed_active:
                    self.elapsed_timer.start()
                return

            finished = self._run_finish_dialog_and_save(close_app_after_save=False)
            if finished:
                self._send_command_to_viewer("STOP")
                self.close()
            else:
                if self._is_ready and was_snapshot_active:
                    self.snapshot_timer.start()
                if self._is_ready and was_elapsed_active:
                    self.elapsed_timer.start()

    def _build_snapshot_urls(self) -> list[str]:
        """スナップショット取得先URLの一覧を組み立てる。"""
        urls = []
        if self.viewer_ip:
            urls.append(f"http://{self.viewer_ip}:8080/snapshot")
        urls.extend([
            "http://127.0.0.1:8080/snapshot",
            f"http://{self._get_local_ip()}:8080/snapshot",
        ])
        return urls

    def _http_get_bytes(self, url: str, timeout: float) -> tuple[bytes | None, dict]:
        """指定URLからバイト列とヘッダを取得する純粋な通信ヘルパー。"""
        req = urllib.request.Request(url, headers={'User-Agent': 'GobanRecorder'})
        with urllib.request.urlopen(req, timeout=timeout) as response:
            data = response.read()
            headers = dict(response.headers.items())
            return (data if data else None), headers

    def _extract_seq_from_headers(self, headers: dict, fallback_seq: int) -> int:
        """レスポンスヘッダからフレーム連番またはタイムスタンプを抽出する。"""
        hdr_seq = headers.get("X-Frame-Seq")
        hdr_ts = headers.get("X-Frame-Timestamp-Ms")
        if hdr_seq and str(hdr_seq).isdigit():
            return int(hdr_seq)
        if hdr_ts and str(hdr_ts).isdigit():
            return int(hdr_ts)
        return fallback_seq

    def _fetch_snapshot_from_phone(self):
        """非同期ポーリング開始口（UIスレッドをブロックせずバックグラウンドで取得する）。"""
        if self._closing or not self._is_ready:
            return
        with self._worker_lock:
            if self._poll_in_flight:
                return
            self._poll_in_flight = True
            self._poll_counter += 1
            fetch_preview = (self._poll_counter % 3 == 1)
            fallback_seq = self._latest_png_seq + 1

        target_urls = self._build_snapshot_urls()
        self._io_executor.submit(self._poll_snapshot_worker, target_urls, fetch_preview, fallback_seq)

    def _poll_snapshot_worker(self, target_urls: list[str], fetch_preview: bool, fallback_seq: int):
        """バックグラウンドでスナップショット（と任意でプレビュー）を取得し FIFO へ流す。"""
        try:
            if self._closing or not self._is_ready:
                return
            for url in target_urls:
                try:
                    png_data, headers = self._http_get_bytes(url, timeout=0.6)
                    if not png_data:
                        continue

                    seq_val = self._extract_seq_from_headers(headers, fallback_seq)
                    jpeg_data = None
                    if fetch_preview:
                        try:
                            preview_url = url.replace("/snapshot", "/preview")
                            jpeg_data, _ = self._http_get_bytes(preview_url, timeout=0.8)
                        except Exception:
                            pass

                    with self._worker_lock:
                        is_same_frame = (png_data == self._latest_png_bytes and seq_val == self._latest_png_seq)
                        if jpeg_data:
                            self._latest_jpeg_bytes = jpeg_data

                    if is_same_frame:
                        if jpeg_data:
                            self._preview_ready.emit(jpeg_data)
                        break

                    self._on_images_received(jpeg_data, png_data, seq_hint=seq_val)
                    break
                except Exception:
                    continue
        finally:
            with self._worker_lock:
                self._poll_in_flight = False

    def _on_board_clicked(self, col: int, row: int):
        if self.view_stack.currentIndex() != 1:
            print("[Test] 対局記録中（ボード表示中）のみクリック入力が可能です。")
            return

        current_color = self.game_state.turn
        success = self.game_state.play_move(col, row, current_color)
        if success:
            self.board_widget.board_state = self.game_state.board.tolist()
            self.board_widget.last_move = (col, row)
            self.board_widget.update()

    def switch_to_board_view(self):
        self.view_stack.setCurrentIndex(1)

    def update_game_status(self, move_count: int, next_color_char: str, black_captures: int, white_captures: int):
        """着手確定時に手数・次手番・アゲハマ表示を更新し、第一手確定で経過時計を開始する。"""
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

        if (
            self._auto_resume_test_move_limit is not None
            and move_count >= self._auto_resume_test_move_limit
            and self._segment_auto_switch_done_for_move != move_count
        ):
            self._segment_auto_switch_done_for_move = move_count
            glm = getattr(getattr(self, "controller", None), "game_loop_manager", None)
            base_board = (
                glm.current_board_state
                if glm is not None
                else self.board_widget.board_state
            )
            self._switch_to_silent_resumed_segment(
                base_board,
                reason=f"手順{move_count}手到達（テスト条件）",
            )

    @Slot(str)
    def _on_server_log(self, message: str):
        print(f"[Server Log] {message}")

    @Slot(bytes)
    def _update_preview_pixmap(self, jpeg_data: bytes):
        if self._closing or not jpeg_data:
            return
        q_img = QImage.fromData(jpeg_data)
        if q_img.isNull():
            return
        pixmap = QPixmap.fromImage(q_img)
        target_size = self.live_preview_label.size()
        if target_size.width() <= 0 or target_size.height() <= 0:
            return
        scaled_pixmap = pixmap.scaled(
            target_size,
            Qt.AspectRatioMode.KeepAspectRatioByExpanding,
            Qt.TransformationMode.SmoothTransformation,
        )
        x = max(0, (scaled_pixmap.width() - target_size.width()) // 2)
        y = max(0, (scaled_pixmap.height() - target_size.height()) // 2)
        cropped_pixmap = scaled_pixmap.copy(x, y, target_size.width(), target_size.height())
        self.live_preview_label.setPixmap(cropped_pixmap)

    @Slot(bytes, bytes)
    def _on_images_received(self, jpeg_data, png_data, seq_hint: int | None = None):
        """GobanViewer から届いた画像を受動的に FIFO リングバッファ末尾へ追加する。"""
        if self._closing:
            return

        pushed_seq: int | None = None
        jpeg_for_preview = jpeg_data

        with self._worker_lock:
            if jpeg_data:
                self._latest_jpeg_bytes = jpeg_data
            else:
                jpeg_for_preview = self._latest_jpeg_bytes

            if png_data:
                is_new_png, seq_val = self._register_new_png_locked(png_data, seq_hint)
                if self._is_ready and (is_new_png or seq_val > self._last_processed_png_seq):
                    pushed_seq = self._frame_ring_buffer.push(
                        png_data=png_data,
                        jpeg_data=jpeg_for_preview,
                        seq_hint=seq_val,
                    )

        if jpeg_data:
            if threading.current_thread() is threading.main_thread():
                self._update_preview_pixmap(jpeg_data)
            else:
                self._preview_ready.emit(jpeg_data)

        if pushed_seq is not None:
            self._ensure_infer_worker_started()

    def _decode_and_predict_matrix(self, png_data: bytes) -> tuple[np.ndarray | None, list[list[int]] | None, float, float]:
        """PNG バイト列をデコードして 19x19 盤面行列へ変換する純粋な解析処理（decode_ms, infer_ms も返す）。"""
        t_dec_start = time.perf_counter()
        nparr = np.frombuffer(png_data, np.uint8)
        rectified_board = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        decode_ms = (time.perf_counter() - t_dec_start) * 1000.0
        if rectified_board is None:
            print("[Debug] ⚠️ rectified_board のデコードに失敗しました。")
            return None, None, decode_ms, 0.0

        inference_engine = self._get_inference_engine()
        if inference_engine is None:
            from goban_recorder.pipeline.inference_engine import InferenceEngine
            self._inference_engine = InferenceEngine()
            self._inference_engine.load_models()
            inference_engine = self._inference_engine

        if inference_engine is None:
            return rectified_board, None, decode_ms, 0.0

        t_inf_start = time.perf_counter()
        h, w = rectified_board.shape[:2]
        geometry_grid = inference_engine.create_arithmetic_grid(float(w), float(h))
        detected_matrix, _ = inference_engine.predict_stones(rectified_board, geometry_grid)
        infer_ms = (time.perf_counter() - t_inf_start) * 1000.0
        if detected_matrix is None:
            return rectified_board, None, decode_ms, infer_ms

        normalized_matrix = [
            [
                int(stone.value) if hasattr(stone, "value") else int(stone)
                for stone in row
            ]
            for row in detected_matrix
        ]
        return rectified_board, normalized_matrix, decode_ms, infer_ms

    def _count_stones(self, board_matrix: list[list[int]]) -> tuple[int, int]:
        """19x19 盤面行列から黒石数と白石数を集計する。"""
        black_count = 0
        white_count = 0
        for row in board_matrix:
            for val in row:
                if val == 1:
                    black_count += 1
                elif val == 2:
                    white_count += 1
        return black_count, white_count

    def _run_inference_worker(self):
        """
        FIFO リングバッファの先頭から順次フレームを取り出して 361交点 CNN 推論を行い、
        処理完了後にフレーム参照を解放する。バッファが空なら到着を待つ。
        """
        try:
            while True:
                if self._closing:
                    return

                if not self._is_ready:
                    self._frame_available_event.wait(timeout=0.1)
                    self._frame_available_event.clear()
                    continue

                with self._frame_ring_buffer.acquire_head() as frame:
                    if frame is None:
                        self._frame_available_event.wait(timeout=0.1)
                        self._frame_available_event.clear()
                        continue

                    if not self._is_ready or self._closing:
                        continue

                    current_seq = frame.seq
                    png_data = frame.png_data
                    jpeg_data = frame.jpeg_data

                    try:
                        t_cycle_start = time.perf_counter()
                        rectified_board, current_matrix, decode_ms, infer_ms = self._decode_and_predict_matrix(png_data)
                        if rectified_board is None or current_matrix is None:
                            continue

                        t_save_start = time.perf_counter()
                        if getattr(DebugConfig, "SAVE_ACCEPTED_DEBUG", False):
                            self._save_accepted_board_image(
                                rectified_board,
                                png_bytes=png_data,
                                jpeg_bytes=jpeg_data,
                                seq=current_seq,
                            )
                        save_ms = (time.perf_counter() - t_save_start) * 1000.0

                        black_stone_count, white_stone_count = self._count_stones(current_matrix)
                        self._mark_png_seq_processed(current_seq)
                        worker_total_ms = (time.perf_counter() - t_cycle_start) * 1000.0
                        print(
                            f"[Perf] seq={current_seq} q_size={self._frame_ring_buffer.size()} "
                            f"drop={self._frame_ring_buffer.dropped_count()} "
                            f"decode={decode_ms:.1f}ms infer={infer_ms:.1f}ms "
                            f"save={save_ms:.1f}ms worker_total={worker_total_ms:.1f}ms"
                        )
                        self._inference_ready.emit(current_seq, current_matrix, black_stone_count, white_stone_count)

                    except Exception as e:
                        print(f"[Bridge] ⚠️ 推論ワーカー例外: {e}")
                    finally:
                        del rectified_board, current_matrix
        finally:
            with self._worker_lock:
                self._infer_loop_running = False

    @Slot(int, object, int, int)
    def _apply_inference_result_on_ui(
        self, current_seq: int, current_matrix: list[list[int]], black_stone_count: int, white_stone_count: int
    ):
        """メインスレッド上で初期設定・手番判定・GameLoopManager 更新を安全に実行する。"""
        if self._closing or not self._is_ready:
            return

        t_ui_start = time.perf_counter()
        try:
            self._latest_detected_matrix = [r[:] for r in current_matrix]

            # ==================================================================
            # 【分岐 1】初期条件の自動設定フェーズ
            # ==================================================================
            if not self._is_initial_loaded:
                is_handicap = (white_stone_count == 0 and black_stone_count >= 2)
                is_resume = (black_stone_count > 0 or white_stone_count > 0) and not is_handicap

                if is_handicap:
                    mode_text = f"置き碁 ({black_stone_count}子)"
                    self._set_mode_status_text(mode_text)
                    self.komi_spinbox.setValue(0.0)
                    print(f"[UI] 🌟 置き碁を自動検知しました（黒石: {black_stone_count}個）。コミを0.0に設定しました。")
                elif is_resume:
                    mode_text = "対局中途再開 (Resume)"
                    self._set_mode_status_text(mode_text)
                    print("[UI] 🌟 対局中途再開を自動検知しました。")
                else:
                    mode_text = "互先 (Even Game)"
                    self._set_mode_status_text(mode_text)
                    print("[UI] 🌟 互先（Even）として初期化します。")

                self.switch_to_board_view()

                if is_handicap:
                    initial_next_turn = 2
                    self.label_turn_info.setText("手数: 0手目  |  次手番: 白番 (○)")
                elif is_resume:
                    initial_next_turn = 1
                    self.label_turn_info.setText("手数: 0手目  |  次手番: 初手待ち")
                else:
                    initial_next_turn = 1
                    self.label_turn_info.setText("手数: 0手目  |  次手番: 黒番 (●)")

                self._is_resumed_mode = is_resume
                self._first_move_decided = not is_resume
                self._initial_board_for_sgf = [r[:] for r in current_matrix]

                mode = StartMode.RESUME if is_resume else StartMode.NORMAL
                active_settings = GameSettings(
                    start_mode=mode,
                    black_player=self.input_black_name.text(),
                    white_player=self.input_white_name.text(),
                    komi=self.komi_spinbox.value(),
                )

                if hasattr(self, 'controller') and self.controller:
                    self.controller.confirm_setup_and_start_recording(
                        game_settings=active_settings,
                        initial_board=current_matrix,
                        next_turn_color=initial_next_turn,
                    )
                    self._ensure_invalid_signal_connected()
                else:
                    self.game_tree = GameTree(active_settings, initial_board=current_matrix)
                    self.game_state.board = np.array(current_matrix, dtype=int)
                    if hasattr(self, 'board_widget'):
                        self.board_widget.board_state = current_matrix
                        self.board_widget.update()

                self._is_initial_loaded = True
                print(
                    f"[Bridge] ✔ 初期設定完了 (黒:{black_stone_count}, 白:{white_stone_count}) → 本スタートへ移行。"
                )

            # ==================================================================
            # 【分岐 2】本スタート後の着手追従・Game Loop フェーズ
            # ==================================================================
            else:
                self._ensure_invalid_signal_connected()
                game_loop_manager = None
                if hasattr(self, 'controller') and self.controller:
                    game_loop_manager = getattr(self.controller, 'game_loop_manager', None)

                if game_loop_manager and self._is_resumed_mode and not self._first_move_decided:
                    if not getattr(game_loop_manager, "is_running", False):
                        base = game_loop_manager.current_board_state
                        added_stones = []
                        for r_idx in range(19):
                            for c_idx in range(19):
                                if base[r_idx][c_idx] == 0 and current_matrix[r_idx][c_idx] in (1, 2):
                                    added_stones.append((r_idx, c_idx, current_matrix[r_idx][c_idx]))
                        if len(added_stones) == 1:
                            _, _, first_col = added_stones[0]
                            self._first_move_decided = True
                            self.start_elapsed_clock_if_needed()
                            if hasattr(self, 'controller') and self.controller and hasattr(self.controller, 'sync_resumed_first_move_turn'):
                                self.controller.sync_resumed_first_move_turn(first_col)
                            else:
                                next_col = 2 if first_col == 1 else 1
                                game_loop_manager.set_next_turn_color(next_col, reason="中途再開 初手確定")
                            next_label = "白番 (○)" if first_col == 1 else "黒番 (●)"
                            self.label_turn_info.setText(f"手数: 1手目  |  次手番: {next_label}")
                            first_label = "黒番 (●)" if first_col == 1 else "白番 (○)"
                            print(f"[Bridge] ✔ 中途再開の最初の手番を {first_label} に確定しました。")

                is_running = getattr(game_loop_manager, 'is_running', None)
                print(
                    f"[Debug Loop] glm={game_loop_manager is not None}, is_running={is_running}, "
                    f"黒:{black_stone_count}, 白:{white_stone_count}"
                )

                if game_loop_manager and is_running:
                    game_loop_manager.process_board_matrix(current_matrix)

            ui_ms = (time.perf_counter() - t_ui_start) * 1000.0
            print(f"[Perf] seq={current_seq} ui_apply={ui_ms:.1f}ms")

        except Exception as e:
            print(f"[Bridge] ⚠️ 例外発生: {e}")

    def closeEvent(self, event):
        self._closing = True
        self.snapshot_timer.stop()
        self.stop_elapsed_clock()
        self._frame_ring_buffer.close()
        self._frame_available_event.set()
        if hasattr(self, 'controller') and self.controller:
            self.controller.cleanup()
        self._io_executor.shutdown(wait=False)
        self._infer_executor.shutdown(wait=False)
        event.accept()
        