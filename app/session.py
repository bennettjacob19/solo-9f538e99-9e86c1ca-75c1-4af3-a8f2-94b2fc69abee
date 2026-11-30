"""核心域逻辑：单次顺序解压扫描 + 双路（报错/慢请求）分页暂存。

设计要点
--------
* 源文件只解压一遍：每个会话持有一个 gzip 句柄，严格按行号递增顺序扫描，
  取页 / 重取 / 确认 / 取消都不会重新打开或回读源文件。
* 两路共享暂存：一行若同时命中 errors 与 slow，只存一份正文（StagedLine），
  用 refs 记录还有哪些流在等它；按原始行字节数（不含换行符）计入 staged_bytes。
* 已发未确认的行仍计入暂存：确认(ack)或取消(cancel)时才从 refs 移除，
  refs 空了就释放正文、扣减字节。
* 预读一行：扫描器允许把下一行先读进 lookahead（不计入暂存），
  放不下就暂停，返回该行的行号和当前暂存字节数。
* 背压：staged_bytes + 下一行字节 > max_pending_bytes 时暂停扫描；
  任一路确认一页或取消后释放无人再等的正文，下次取页时若空间够就接着扫。

并发语义
--------
* 同一会话的取页请求按受理顺序（入队顺序）排队，只有队首能推进。
* 全进程一个扫描权（ScanGate）：任一时刻最多一个会话推进 gzip 扫描。
* 紧急取页（urgent=True）在轮到它且仍需扫描时登记为紧急等待者。其他会话的
  普通取页每次拿到扫描权后最多再读 16 个原始行就让出；未命中的行与预读的行
  都计入 _read_no，因而也算在这 16 行内。
* 让出只保留暂存、预读行和页号；不消耗页号、不出页，所以抢占本身不会产生短页。
  普通请求让出后继续排队等扫描权，重新拿到后从 _lookahead / gzip 原位置续扫。
* 紧急取页照原规则出页；读到 EOF 或字节额度挡住（暂停）时同样归还扫描权。
* 没有紧急请求待扫时，普通取页直接续扫，不重新打开或解压源文件。
* 等待队首 / 扫描权期间不持有会话锁，因此重取、确认已发页、取消一路、删除会话
  都仍可进行。取消或删除会中止相应尚未出页的请求（409），它们不会再出页。
"""
from __future__ import annotations

import gzip
import itertools
import json
import shutil
import threading
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import IO

ERRORS = "errors"
SLOW = "slow"
STREAMS = (ERRORS, SLOW)

# 普通取页在持有扫描权时最多再读的原始行数（不同会话的紧急请求等待时）。
# 未命中行与预读行都计入 Session._read_no，因此都算在内。
PREEMPT_RAW_LINES = 16

# 等待扫描权 / 队首 / 会话关闭时的轮询间隔，让取消、删除能及时唤醒等待者。
_POLL_SECONDS = 0.02

_SEQUENCE = itertools.count(1)
_SEQUENCE_LOCK = threading.Lock()


def _next_seq() -> int:
    with _SEQUENCE_LOCK:
        return next(_SEQUENCE)


# ---------------------------------------------------------------------------
# 领域错误（main.py 统一映射为 HTTP 响应）
# ---------------------------------------------------------------------------
class SessionError(Exception):
    status_code = 400


class UnknownStream(SessionError):
    status_code = 404


class StreamCancelled(SessionError):
    status_code = 409


class RequestCancelled(SessionError):
    """排队中的取页请求被取消或随会话删除而中止。"""

    status_code = 409


class PageNotFound(SessionError):
    status_code = 404


class PageAlreadyConfirmed(SessionError):
    status_code = 409


class SourceNotGzip(SessionError):
    status_code = 400


# ---------------------------------------------------------------------------
# 状态结构
# ---------------------------------------------------------------------------
@dataclass
class StagedLine:
    line_no: int
    body: bytes  # 原始行字节（不含换行符），计费依据
    refs: set[str]  # 仍在等这行的流；空集即释放


@dataclass
class Page:
    page_no: int
    line_nos: list[int]
    confirmed: bool = False


@dataclass
class StreamState:
    name: str
    matched: list[int] = field(default_factory=list)  # 命中的行号，递增
    delivered: int = 0  # matched 中已发出（含未确认）的条数
    pages: dict[int, Page] = field(default_factory=dict)
    next_page_no: int = 1
    cancelled: bool = False

    def undelivered(self) -> list[int]:
        return self.matched[self.delivered:]


@dataclass
class Ticket:
    """一次取页请求的排队凭证；按 seq（受理顺序）在会话内排队。"""

    seq: int
    session: "Session"
    stream: str
    need: int
    urgent: bool
    state: str = "waiting"  # waiting / scanning / yielded / delivered / aborted
    aborted: str | None = None
    yield_count: int = 0
    urgent_registered: bool = False


class ScanGate:
    """进程级扫描权：同一时刻最多一个会话在推进 gzip 扫描。

    紧急等待者优先；普通请求只有在没有存活的紧急等待者时才能拿到扫描权，
    因此紧急请求不会排在普通请求后面饿死。
    """

    def __init__(self) -> None:
        self._cond = threading.Condition()
        self._owner: Ticket | None = None
        self._urgent: list[Ticket] = []

    # -- 紧急等待者登记 -------------------------------------------------
    def register_urgent(self, ticket: Ticket) -> None:
        with self._cond:
            if ticket not in self._urgent:
                self._urgent.append(ticket)
                ticket.urgent_registered = True
            self._cond.notify_all()

    def unregister_urgent(self, ticket: Ticket) -> None:
        with self._cond:
            try:
                self._urgent.remove(ticket)
            except ValueError:
                pass
            ticket.urgent_registered = False
            self._cond.notify_all()

    def _live_urgent(self) -> list[Ticket]:
        return [t for t in self._urgent if t.aborted is None]

    def has_other_urgent(self, session_id: str) -> bool:
        """是否有其他会话的紧急请求正在等扫描权（供普通扫描做抢占检查）。"""
        with self._cond:
            return any(t.session.id != session_id for t in self._live_urgent())

    def urgent_session_ids(self) -> list[str]:
        with self._cond:
            return sorted({t.session.id for t in self._live_urgent()})

    # -- 取得 / 归还扫描权 ----------------------------------------------
    def acquire(self, ticket: Ticket) -> bool:
        """阻塞直到拿到扫描权；收到取消/删除标记时返回 False。"""
        with self._cond:
            while True:
                if ticket.aborted is not None:
                    return False
                if self._owner is None:
                    live = self._live_urgent()
                    if ticket.urgent:
                        # 紧急请求之间也按受理顺序，先登记者先拿。
                        ahead = [t for t in live if t is not ticket and t.seq < ticket.seq]
                        allowed = not ahead
                    else:
                        allowed = not live
                    if allowed:
                        self._owner = ticket
                        ticket.state = "scanning"
                        return True
                self._cond.wait(_POLL_SECONDS)

    def release(self, ticket: Ticket) -> None:
        with self._cond:
            if self._owner is ticket:
                self._owner = None
            self._cond.notify_all()

    def reset(self) -> None:
        """仅测试/进程清理用。"""
        with self._cond:
            self._owner = None
            self._urgent.clear()
            self._cond.notify_all()


SCAN_GATE = ScanGate()


def _abort_ticket(ticket: Ticket, reason: str) -> None:
    """标记排队请求中止，并唤醒所有等扫描权的线程重新检查。"""
    if ticket.aborted is not None:
        return
    ticket.aborted = reason
    ticket.state = "aborted"
    SCAN_GATE.unregister_urgent(ticket)


class Session:
    """一个上传文件对应一个会话；两路流共用同一次扫描。

    * ``lock`` 保护所有可变状态（暂存、页、排队队列、取消标志）；
    * 扫描（推进 gzip）只在持有进程级扫描权时进行，且尽量不长期持有 ``lock``，
      以便等待期间重取/确认/取消/删除仍能拿到锁。
    """

    def __init__(
        self,
        session_id: str,
        gz_path: Path,
        *,
        level: str,
        min_duration_ms: float,
        page_size: int,
        max_pending_bytes: int,
    ) -> None:
        self.id = session_id
        self.gz_path = gz_path
        self.level = level
        self.min_duration_ms = min_duration_ms
        self.page_size = page_size
        self.max_pending_bytes = max_pending_bytes

        self.lock = threading.RLock()

        # 只解压一遍：整个会话生命周期只有这一个顺序读取句柄
        self._fh = gzip.open(gz_path, "rb")
        self._read_no = 0  # 已从源文件读出的行数（含预读行）
        self._lookahead: bytes | None = None  # 预读的一行（未消费、不计费）
        self._lookahead_no: int | None = None
        self.eof = False
        self.broken = False  # gzip 中途损坏

        self.lines: dict[int, StagedLine] = {}
        self.staged_bytes = 0
        self.paused = False
        self.pause_line_no: int | None = None

        # 同会话取页排队（按受理顺序）与取消/删除状态
        self._queue: list[Ticket] = []
        self._queue_cond = threading.Condition(self.lock)
        self.closed = False
        self.scan_yields = 0  # 普通取页因抢占让出扫描权的次数（观测用）
        self.test_step_hook = None  # 测试钩子：每读一行前调用一次（不持会话锁）

        self.streams: dict[str, StreamState] = {
            ERRORS: StreamState(ERRORS),
            SLOW: StreamState(SLOW),
        }

    # ------------------------------------------------------------------
    # 扫描器（单次顺序解压）
    # ------------------------------------------------------------------
    def _prefetch(self) -> None:
        """预读一行到 lookahead；不计入暂存字节。"""
        if self._lookahead is not None or self.eof:
            return
        try:
            raw = self._fh.readline()
        except (OSError, EOFError, ValueError):
            self.eof = True
            self.broken = True
            return
        if raw == b"":
            self.eof = True
            return
        self._read_no += 1
        self._lookahead = raw
        self._lookahead_no = self._read_no

    def _active_streams(self) -> set[str]:
        return {n for n, s in self.streams.items() if not s.cancelled}

    def _match(self, body: bytes) -> set[str]:
        try:
            obj = json.loads(body)
        except ValueError:
            return set()
        if not isinstance(obj, dict):
            return set()
        hit: set[str] = set()
        lvl = obj.get("level")
        if isinstance(lvl, str) and lvl.upper() == self.level.upper():
            hit.add(ERRORS)
        dur = obj.get("duration_ms")
        if isinstance(dur, (int, float)) and not isinstance(dur, bool):
            if dur >= self.min_duration_ms:
                hit.add(SLOW)
        return hit & self._active_streams()

    def _step(self) -> None:
        """推进一行；下一行命中但放不下时置 paused，行留在 lookahead。

        未命中行、预读行都消耗读额度——它们同样占用了本次扫描的 16 行。
        """
        self._prefetch()
        if self._lookahead is None:
            return  # EOF（或源损坏）
        no, raw = self._lookahead_no, self._lookahead
        body = raw.rstrip(b"\r\n")
        matched = self._match(body)
        if not matched:
            self._lookahead = None  # 不命中：直接丢弃，不计费
            return
        size = len(body)  # 按原行字节数计
        if self.staged_bytes + size > self.max_pending_bytes:
            self.paused = True
            self.pause_line_no = no
            return  # 行留在 lookahead，等确认/取消释放空间
        self._lookahead = None
        self.lines[no] = StagedLine(no, body, set(matched))
        self.staged_bytes += size
        for name in matched:
            self.streams[name].matched.append(no)

    def _scan_for(
        self,
        stream: str,
        need: int,
        *,
        budget: int | None = None,
        ticket: Ticket | None = None,
    ) -> str:
        """为某一路扫描，返回 "done" / "yielded" / "aborted"。

        调用方必须持有扫描权。每读一行都重新取一次 ``self.lock``，因此等待
        扫描权之外的确认、重取、取消、删除都能及时插入。

        ``budget`` 非空时表示普通取页的抢占额度：一旦观察到其他会话有紧急
        请求在等扫描权，从那一刻起最多再读 ``budget`` 个原始行（``_read_no``
        每读一行加一，未命中行与预读行都算），随后返回 "yielded" 让出扫描权；
        暂存、预读行、页号全部保留，不出页也不产生短页。
        """
        urgent_seen_at: int | None = None
        with self.lock:
            # 确认/取消可能已释放空间：清掉暂停标志重试，
            # 若空间仍不够，_step 会立刻再次暂停，行为幂等。
            self.paused = False
            self.pause_line_no = None
            st = self.streams[stream]
        while True:
            with self.lock:
                if ticket is not None and ticket.aborted is not None:
                    return "aborted"
                if self.closed or st.cancelled:
                    return "aborted"
                if self.eof or self.paused or len(st.undelivered()) >= need:
                    return "done"
                if budget is not None:
                    if SCAN_GATE.has_other_urgent(self.id):
                        if urgent_seen_at is None:
                            urgent_seen_at = self._read_no
                        elif self._read_no - urgent_seen_at >= budget:
                            return "yielded"
                    else:
                        urgent_seen_at = None
                hook = self.test_step_hook
            if hook is not None:
                hook(self)  # 测试钩子：不持会话锁，便于编排挂起/取消
            with self.lock:
                if ticket is not None and ticket.aborted is not None:
                    return "aborted"
                if self.closed or st.cancelled:
                    return "aborted"
                if self.eof or self.paused or len(st.undelivered()) >= need:
                    return "done"
                self._step()

    # ------------------------------------------------------------------
    # 取页 / 重取 / 确认 / 取消
    # ------------------------------------------------------------------
    def _stream(self, name: str) -> StreamState:
        st = self.streams.get(name)
        if st is None:
            raise UnknownStream(f"unknown stream {name!r}; expected one of {STREAMS}")
        return st

    def _check_open(self, stream: str) -> StreamState:
        """取页前置检查（调用方持锁）：会话/该路已取消则立即报 409。"""
        if self.closed:
            raise RequestCancelled(f"session {self.id!r} has been deleted; page request cancelled")
        st = self._stream(stream)
        if st.cancelled:
            raise StreamCancelled(f"stream {stream!r} has been cancelled")
        return st

    def _row(self, line_no: int) -> dict:
        line = self.lines[line_no]
        try:
            body = json.loads(line.body)
        except ValueError:  # 命中行必为合法 JSON，兜底而已
            body = line.body.decode("utf-8", "replace")
        return {"line_no": line_no, "bytes": len(line.body), "body": body}

    def _payload(self, st: StreamState, page_no: int | None, rows: list[dict], need: int) -> dict:
        return {
            "session_id": self.id,
            "stream": st.name,
            "page_no": page_no,
            "row_count": len(rows),
            "rows": rows,
            "short": page_no is not None and len(rows) < need,
            "page_size_limit": self.page_size,
            "paused": self.paused,
            "pause_line_no": self.pause_line_no,
            "staged_bytes": self.staged_bytes,
            "max_pending_bytes": self.max_pending_bytes,
            "eof": self.eof,
            "broken": self.broken,
        }

    # -- 排队 -----------------------------------------------------------
    def _is_head(self, ticket: Ticket) -> bool:
        return bool(self._queue) and self._queue[0] is ticket

    def _enqueue(self, ticket: Ticket) -> None:
        self._queue.append(ticket)
        self._queue_cond.notify_all()

    def _dequeue(self, ticket: Ticket) -> None:
        try:
            self._queue.remove(ticket)
        except ValueError:
            pass
        self._queue_cond.notify_all()

    def _wait_turn(self, ticket: Ticket) -> bool:
        """等本会话内排在它前面的请求处理完；返回轮到它时是否仍需扫描。

        被取消/删除时抛 409。拿到队首后、确认“还需扫描”时才登记紧急等待者：
        登记必须发生在取页方检查“是否已够行数”之前，否则本请求可能退出排队
        却漏登记，让其他会话的普通取页白等 16 行。
        """
        with self._queue_cond:
            while not self._is_head(ticket):
                if ticket.aborted is not None:
                    raise RequestCancelled(ticket.aborted)
                self._queue_cond.wait(_POLL_SECONDS)
            if ticket.aborted is not None:
                raise RequestCancelled(ticket.aborted)
            st = self._check_open(ticket.stream)
            need_scan = len(st.undelivered()) < ticket.need
            if need_scan and ticket.urgent:
                SCAN_GATE.register_urgent(ticket)
                ticket.state = "yielded"  # 等扫描权
            return need_scan

    def _acquire_scan(self, ticket: Ticket) -> None:
        if not SCAN_GATE.acquire(ticket):
            raise RequestCancelled(ticket.aborted or "page request cancelled")

    def _release_scan(self, ticket: Ticket) -> None:
        if ticket.urgent_registered:
            SCAN_GATE.unregister_urgent(ticket)
        SCAN_GATE.release(ticket)

    def _deliver_locked(self, ticket: Ticket) -> dict:
        """在会话锁内、持有扫描权时出页（不消耗页号也不出页则返回空 payload）。"""
        st = self.streams[ticket.stream]
        take = st.undelivered()[: ticket.need]
        rows = [self._row(no) for no in take]
        page_no: int | None = None
        if take:
            page_no = st.next_page_no
            st.next_page_no += 1
            st.pages[page_no] = Page(page_no, list(take))
            st.delivered += len(take)
        payload = self._payload(st, page_no, rows, ticket.need)
        payload["urgent"] = ticket.urgent
        payload["scan_yields"] = self.scan_yields
        return payload

    def next_page(self, stream: str, limit: int | None = None, urgent: bool = False) -> dict:
        """取下一页。

        同会话请求按受理顺序排队；需要扫描时先取得进程级扫描权。普通请求在
        其他会话的紧急请求等待时最多再读 PREEMPT_RAW_LINES 个原始行就让出
        （保留暂存/预读/页号，不出页也不产生短页）；紧急请求按原规则出页。
        """
        with self.lock:
            st = self._check_open(stream)
            need = self.page_size if limit is None else max(1, min(limit, self.page_size))
            ticket = Ticket(_next_seq(), self, stream, need, urgent)
            self._enqueue(ticket)
        try:
            need_scan = self._wait_turn(ticket)
            if need_scan:
                self._acquire_scan(ticket)
                try:
                    while True:
                        with self.lock:
                            st = self._check_open(stream)
                            if len(st.undelivered()) >= need:
                                break
                        budget = None if urgent else PREEMPT_RAW_LINES
                        outcome = self._scan_for(stream, need, budget=budget, ticket=ticket)
                        if outcome == "aborted":
                            with self.lock:
                                self._check_open(stream)
                            raise RequestCancelled(
                                ticket.aborted or "page request cancelled"
                            )
                        if outcome == "done":
                            break
                        # 让出：保留暂存/预读/页号，重新排队等扫描权。
                        ticket.state = "yielded"
                        ticket.yield_count += 1
                        self.scan_yields += 1
                        if ticket.urgent:
                            SCAN_GATE.register_urgent(ticket)
                        SCAN_GATE.release(ticket)
                        self._acquire_scan(ticket)
                finally:
                    self._release_scan(ticket)
            elif ticket.urgent_registered:
                SCAN_GATE.unregister_urgent(ticket)
            with self.lock:
                self._check_open(stream)
                return self._deliver_locked(ticket)
        finally:
            with self.lock:
                self._dequeue(ticket)
                if ticket.aborted is None:
                    ticket.state = "delivered"

    def get_page(self, stream: str, page_no: int) -> dict:
        """按原页号重取未确认的页（无需扫描权，等待取页期间也可用）。"""
        with self.lock:
            st = self._check_open(stream)
            page = st.pages.get(page_no)
            if page is None:
                raise PageNotFound(f"stream {stream!r} has no page {page_no}")
            if page.confirmed:
                raise PageAlreadyConfirmed(
                    f"page {page_no} of stream {stream!r} already confirmed and released"
                )
            rows = [self._row(no) for no in page.line_nos]
            payload = self._payload(st, page_no, rows, self.page_size)
            payload["refetch"] = True
            return payload

    def ack_page(self, stream: str, page_no: int) -> dict:
        """确认一页：释放该页中不再有人等的正文（等待取页期间也可用）。"""
        with self.lock:
            st = self._stream(stream)
            page = st.pages.get(page_no)
            if page is None:
                raise PageNotFound(f"stream {stream!r} has no page {page_no}")
            if page.confirmed:
                raise PageAlreadyConfirmed(
                    f"page {page_no} of stream {stream!r} already confirmed"
                )
            page.confirmed = True
            for no in page.line_nos:
                self._release(stream, no)
            return self.status_locked()

    def cancel_stream(self, stream: str) -> dict:
        """停读一路：释放它占有的所有正文，并中止其尚未出页的排队请求。"""
        with self.lock:
            st = self._stream(stream)
            if not st.cancelled:
                st.cancelled = True
                for no in st.matched:
                    self._release(stream, no)
                for ticket in self._queue:
                    if ticket.stream == stream and ticket.aborted is None:
                        _abort_ticket(ticket, f"stream {stream!r} has been cancelled")
                self._queue_cond.notify_all()
            return self.status_locked()

    def _release(self, stream: str, line_no: int) -> None:
        line = self.lines.get(line_no)
        if line is None:
            return
        line.refs.discard(stream)
        if not line.refs:  # 无人再等：释放正文，扣减暂存字节
            self.staged_bytes -= len(line.body)
            del self.lines[line_no]

    # ------------------------------------------------------------------
    # 状态与清理
    # ------------------------------------------------------------------
    def status_locked(self) -> dict:
        return {
            "session_id": self.id,
            "config": {
                "level": self.level,
                "min_duration_ms": self.min_duration_ms,
                "page_size": self.page_size,
                "max_pending_bytes": self.max_pending_bytes,
            },
            "lines_scanned": self._read_no,
            "lookahead_line_no": self._lookahead_no,  # 预读的一行（未计费）
            "eof": self.eof,
            "broken": self.broken,
            "paused": self.paused,
            "pause_line_no": self.pause_line_no,
            "staged_bytes": self.staged_bytes,
            "staged_lines": [
                {"line_no": no, "bytes": len(l.body), "refs": sorted(l.refs)}
                for no, l in sorted(self.lines.items())
            ],
            "streams": {
                name: {
                    "cancelled": st.cancelled,
                    "matched": len(st.matched),
                    "delivered": st.delivered,
                    "unconfirmed_pages": [
                        p.page_no for p in st.pages.values() if not p.confirmed
                    ],
                }
                for name, st in self.streams.items()
            },
            "pending_requests": [
                {
                    "seq": t.seq,
                    "stream": t.stream,
                    "urgent": t.urgent,
                    "state": t.state,
                }
                for t in self._queue
            ],
            "scan_yields": self.scan_yields,
            "urgent_waiting": SCAN_GATE.urgent_session_ids(),
        }

    def status(self) -> dict:
        with self.lock:
            return self.status_locked()

    def close(self) -> None:
        with self.lock:
            self.closed = True
            for ticket in self._queue:
                if ticket.aborted is None:
                    _abort_ticket(ticket, f"session {self.id!r} has been deleted")
            self._queue_cond.notify_all()
            # 在锁内关闭句柄：扫描线程只在持锁时读文件，且每行前检查 closed，
            # 因此不会出现“读到一半句柄被关”。
            try:
                self._fh.close()
            except Exception:
                pass
        try:
            self.gz_path.unlink(missing_ok=True)
        except Exception:
            pass



class SessionManager:
    def __init__(self, data_dir: Path) -> None:
        self.data_dir = Path(data_dir)
        self.uploads = self.data_dir / "uploads"
        self.uploads.mkdir(parents=True, exist_ok=True)
        self.sessions: dict[str, Session] = {}
        self.lock = threading.Lock()

    def create(
        self,
        src: IO[bytes],
        *,
        level: str,
        min_duration_ms: float,
        page_size: int,
        max_pending_bytes: int,
    ) -> Session:
        sid = uuid.uuid4().hex[:12]
        gz_path = self.uploads / f"{sid}.jsonl.gz"
        with open(gz_path, "wb") as out:
            shutil.copyfileobj(src, out)
        # 快速校验 gzip 头（读 1 字节即关闭）；真正的扫描仍是单次顺序解压
        try:
            with gzip.open(gz_path, "rb") as fh:
                fh.read(1)
        except OSError:
            gz_path.unlink(missing_ok=True)
            raise SourceNotGzip("uploaded file is not a valid gzip stream")
        sess = Session(
            sid,
            gz_path,
            level=level,
            min_duration_ms=min_duration_ms,
            page_size=page_size,
            max_pending_bytes=max_pending_bytes,
        )
        with self.lock:
            self.sessions[sid] = sess
        return sess

    def get(self, sid: str) -> Session | None:
        return self.sessions.get(sid)

    def close(self, sid: str) -> bool:
        with self.lock:
            sess = self.sessions.pop(sid, None)
        if sess is None:
            return False
        sess.close()
        return True
