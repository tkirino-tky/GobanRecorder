"""
ファイル名: goban_recorder/processing/fifo_frame_buffer.py
説明: GobanViewer から受動的に届く画像フレームを保持する固定長 FIFO リングバッファ。
      - 末尾へ追加し、定数（RING_BUFFER_CAPACITY）を超えた場合は先頭を自動的に押し出す
      - 先頭取り出し・要素数更新の短い区間はロックで排他し、競合を防ぐ
      - 取り出したフレームは処理完了後に明示的に参照を手放し（release / コンテキストマネージャ）、
        メモリ保持を最小限にする
"""

from collections import deque
from contextlib import contextmanager
from dataclasses import dataclass
import threading
import time
from typing import Iterator, Optional

# リングバッファの保持上限枚数
RING_BUFFER_CAPACITY = 5


@dataclass
class BufferedFrame:
    """リングバッファに格納される1フレーム分のデータ。"""

    seq: int
    png_data: bytes
    jpeg_data: Optional[bytes] = None
    received_at: float = 0.0

    def clear(self) -> None:
        """処理終了後に保持しているバイト列参照を解放する。"""
        self.png_data = b""
        self.jpeg_data = None


class FifoFrameRingBuffer:
    """
    スレッドセーフな固定長 FIFO リングバッファ。

    1) 受信側（GobanViewer からの到着）：
       push() で末尾に追加する。満杯（len == RING_BUFFER_CAPACITY）の場合は最古（先頭）が自動で押し出される。
    2) 記録側（GobanRecorder の処理ワーカー）：
       pop_head() で先頭を取り出し、次を先頭に繰り上げ、要素数を1減らす。
       処理が終わったら release_frame() または acquire_head() のブロック終了で参照を破棄する。
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._buffer: deque[BufferedFrame] = deque()
        self._next_seq: int = 1
        self._dropped_count: int = 0
        self._closed: bool = False

    def close(self) -> None:
        """バッファを閉じ、保持中の全フレーム参照を解放する。"""
        with self._lock:
            self._closed = True
            self._drain_locked()

    def clear(self) -> None:
        """バッファ内の全フレーム参照を解放して空にする（統計カウンタは維持）。"""
        with self._lock:
            self._drain_locked()

    def reset(self, reset_seq: bool = False) -> None:
        """新規対局・再起動向けにバッファと押し出しカウンタを初期化する。"""
        with self._lock:
            self._drain_locked()
            self._dropped_count = 0
            self._closed = False
            if reset_seq:
                self._next_seq = 1

    def _drain_locked(self) -> None:
        """_lock 保持中に保持フレームをすべて取り出して参照を解放する。"""
        while self._buffer:
            item = self._buffer.popleft()
            item.clear()

    def size(self) -> int:
        """現在のバッファ内フレーム数（リングバッファの数）を返す。"""
        with self._lock:
            return len(self._buffer)

    def dropped_count(self) -> int:
        """上限超過で押し出された累計フレーム数を返す。"""
        with self._lock:
            return self._dropped_count

    def is_closed(self) -> bool:
        """バッファが閉じられているかを返す。"""
        with self._lock:
            return self._closed

    def push(
        self,
        png_data: Optional[bytes],
        jpeg_data: Optional[bytes] = None,
        seq_hint: Optional[int] = None,
    ) -> Optional[int]:
        """
        【1) 受信側の処理】
        送るべき画像がない（png_data が空/None）場合は何もしない（休む）。
        画像がある場合は末尾へ追加し、定数を超えていれば先頭を削除して定数内に収める。
        戻り値: 割り当てられた seq 番号（追加しなかった場合は None）。
        """
        if not png_data:
            return None

        with self._lock:
            if self._closed:
                return None

            if seq_hint is not None and seq_hint > 0 and seq_hint >= self._next_seq:
                seq_val = int(seq_hint)
                self._next_seq = seq_val + 1
            else:
                seq_val = self._next_seq
                self._next_seq += 1

            # 定数を超える場合は先頭を取り出して破棄する（先頭位置の移動・数減少をロック内で完結）
            while len(self._buffer) >= RING_BUFFER_CAPACITY:
                oldest = self._buffer.popleft()
                oldest.clear()
                self._dropped_count += 1

            frame = BufferedFrame(
                seq=seq_val,
                png_data=png_data,
                jpeg_data=jpeg_data,
                received_at=time.monotonic(),
            )
            self._buffer.append(frame)
            return seq_val

    def pop_head(self) -> Optional[BufferedFrame]:
        """
        【2) 記録側の先頭取り出し】
        バッファが空なら None を返す。
        要素がある場合は先頭を取り出し、次を先頭に繰り上げ、要素数を1減らす。
        ※ 取り出し・先頭移動・個数減少の短い区間のみロックを保持する。
        """
        with self._lock:
            if self._closed or not self._buffer:
                return None
            return self._buffer.popleft()

    @staticmethod
    def release_frame(frame: Optional[BufferedFrame]) -> None:
        """【2) 処理終了後の削除相当】取り出したフレームの参照を明示的に破棄する。"""
        if frame is not None:
            frame.clear()

    @contextmanager
    def acquire_head(self) -> Iterator[Optional[BufferedFrame]]:
        """
        先頭フレームを取り出し、with ブロックを抜けた瞬間に必ず参照を解放するヘルパー。
        """
        frame = self.pop_head()
        try:
            yield frame
        finally:
            self.release_frame(frame)
            