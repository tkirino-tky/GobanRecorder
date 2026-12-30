"""
ファイル名: goban_recorder/network/receiver_server.py
説明: HTTP受信用バックグラウンドサーバー（Ready信号・IP自動取得・受動FIFO書込/JPG通知版）
"""

import threading
from http.server import HTTPServer, BaseHTTPRequestHandler
from PySide6.QtCore import Signal, QObject


class ServerSignals(QObject):
    log_message = Signal(str)
    enable_start_btn = Signal(bool)        # Ready信号受信用シグナル
    ready_client_ip = Signal(str)          # Ready信号の送信元IP通知用シグナル
    preview_jpeg_received = Signal(bytes)  # 右下プレビュー用JPG通知
    data_received = Signal(bytes, bytes)   # jpeg_data, png_data


class HttpReceiveHandler(BaseHTTPRequestHandler):
    signals = None
    frame_buffer = None
    accepting_frames = False
    state_lock = threading.Lock()

    def _push_to_fifo_locked(self, buf, body_data: bytes):
        """FIFOリングバッファの末尾へ追加する（溢れ時の先頭破棄はバッファ側の契約に委ねる）。"""
        if hasattr(buf, "push"):
            try:
                buf.push(png_data=body_data, jpeg_data=body_data)
                return
            except TypeError:
                buf.push(body_data)
                return
        if hasattr(buf, "push_frame"):
            buf.push_frame(body_data)
            return
        if hasattr(buf, "append"):
            buf.append(body_data)

    def do_POST(self):
        # 1. Android側からの Ready 信号を受け付けるエンドポイント
        print(f"[DO_POST_ENTER] path={self.path} len={self.headers.get('Content-Length')}", flush=True)
        print(f"[POST] path={self.path} len={self.headers.get('Content-Length')}")        
        if self.path == "/ready":
            try:
                content_length = int(self.headers.get("Content-Length", 0))
                if content_length > 0:
                    self.rfile.read(content_length)

                client_ip = self.client_address[0] if self.client_address else "127.0.0.1"

                if self.signals:
                    self.signals.log_message.emit(f"スマホ ({client_ip}) から Ready 信号を受信しました！")
                    self.signals.enable_start_btn.emit(True)
                    self.signals.ready_client_ip.emit(client_ip)

                self.send_response(200)
                self.send_header("Content-Type", "text/plain; charset=utf-8")
                self.end_headers()
                self.wfile.write(b"READY_ACK")

            except Exception as e:
                self.send_response(500)
                self.end_headers()
                if self.signals:
                    self.signals.log_message.emit(f"Ready信号処理エラー: {str(e)}")

        # 2. スマホからの画像データ（1000x1000画像等）を受け取るエンドポイント
        elif self.path == "/upload" or self.path == "/frame":
            content_length = int(self.headers.get("Content-Length", 0))
            with HttpReceiveHandler.state_lock:
                acc = HttpReceiveHandler.accepting_frames
                buf = HttpReceiveHandler.frame_buffer
            print(f"[RecvDBG] path={self.path} len={content_length} acc={acc} buf={buf is not None}")

            try:
                body_data = self.rfile.read(content_length) if content_length > 0 else b""

                if len(body_data) > 0:
                    # JPG相当として右下プレビューへ通知（受動・非ブロック）
                    if self.signals:
                        self.signals.preview_jpeg_received.emit(body_data)
                        self.signals.data_received.emit(body_data, body_data)

                    # START中のみ、PNG/フレームをFIFOリングバッファへ積む
                    with HttpReceiveHandler.state_lock:
                        accepting = HttpReceiveHandler.accepting_frames
                        buf = HttpReceiveHandler.frame_buffer
                        if accepting and buf is not None:
                            self._push_to_fifo_locked(buf, body_data)

                self.send_response(200)
                self.send_header("Content-Type", "text/plain; charset=utf-8")
                self.end_headers()
                self.wfile.write(b"UPLOAD_OK")

            except Exception as e:
                self.send_response(500)
                self.end_headers()
                if self.signals:
                    self.signals.log_message.emit(f"画像データ受信エラー: {str(e)}")
        else:
            self.send_response(404)
            self.end_headers()

    def log_message(self, format, *args):
        pass


class ReceiverServerManager:
    def __init__(self, port=8080):
        self.port = port
        self.signals = ServerSignals()
        self.server_thread = None
        self.server = None

    def set_frame_buffer(self, frame_buffer):
        """FIFOリングバッファを登録する（受信スレッドはここへ書くだけ）。"""
        with HttpReceiveHandler.state_lock:
            HttpReceiveHandler.frame_buffer = frame_buffer

    def set_accepting_frames(self, accepting: bool):
        """FIFOへの受け入れ可否を切り替える。"""
        with HttpReceiveHandler.state_lock:
            HttpReceiveHandler.accepting_frames = bool(accepting)

    def start_server(self):
        HttpReceiveHandler.signals = self.signals

        def run():
            try:
                self.server = HTTPServer(("0.0.0.0", self.port), HttpReceiveHandler)
                self.signals.log_message.emit(f"HTTPサーバーがポート {self.port} で起動しました。")
                self.server.serve_forever()
            except Exception as e:
                self.signals.log_message.emit(f"サーバー起動エラー: {str(e)}")

        self.server_thread = threading.Thread(target=run, daemon=True)
        self.server_thread.start()
        