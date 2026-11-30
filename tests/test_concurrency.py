"""并发语义测试：紧急抢占（16 原始行）、续扫不重解压、等待扫描权期间取消。

编排方式
--------
* 本文件直接调用 ``app.main`` 里的域对象（``Session.next_page`` 等），不经过
  事件循环：TestClient 把并发请求放在同一个 portal 线程里执行，会互相阻塞。
* 会话内部有一个仅测试用的 ``test_step_hook``：每读一行前在**不持会话锁**时
  调用一次，测试用它把扫描“挂起”在确定的行号上；
* 扫描器的原始行计数 ``_read_no`` 每读一行（含未命中行、预读行）加一，
  测试在钩子里采样它，精确核对普通会话在紧急请求等待期间又读了多少原始行。
"""
from __future__ import annotations

import gzip
import io
import json
import threading
import time

import pytest
from fastapi.testclient import TestClient

from app import session as sess_mod
from app.main import app, manager

client = TestClient(app)


# ---------------------------------------------------------------------------
# 工具
# ---------------------------------------------------------------------------
def make_gz(lines: list[dict]) -> bytes:
    buf = io.BytesIO()
    with gzip.GzipFile(fileobj=buf, mode="wb") as gz:
        for obj in lines:
            gz.write(json.dumps(obj).encode() + b"\n")
    return buf.getvalue()


def upload(lines: list[dict], **cfg) -> str:
    gz_bytes = make_gz(lines)
    data = {
        "level": str(cfg.get("level", "ERROR")),
        "min_duration_ms": str(cfg.get("min_duration_ms", 1000)),
        "page_size": str(cfg.get("page_size", 2)),
        "max_pending_bytes": str(cfg.get("max_pending_bytes", 1_000_000)),
    }
    r = client.post(
        "/sessions",
        files={"file": ("deploy.jsonl.gz", gz_bytes, "application/gzip")},
        data=data,
    )
    assert r.status_code == 201, r.text
    return r.json()["session_id"]


def stop(sid: str) -> None:
    manager.close(sid)


def wait_until(pred, timeout: float = 5.0) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if pred():
            return
        time.sleep(0.005)
    raise AssertionError("condition not reached in time")


@pytest.fixture(autouse=True)
def clean_gate():
    sess_mod.SCAN_GATE.reset()
    yield
    sess_mod.SCAN_GATE.reset()


def run(fn, out: dict, key: str) -> threading.Thread:
    def target():
        try:
            out[key] = fn()
        except Exception as exc:  # noqa: BLE001 - 测试里收集异常用于断言
            out[key] = exc

    th = threading.Thread(target=target)
    th.start()
    return th


# ---------------------------------------------------------------------------
# 1. 紧急抢占：普通扫描再读不超过 16 个原始行就让出；让出不产生短页
# ---------------------------------------------------------------------------
def test_urgent_preempts_plain_after_16_raw_lines():
    # A：200 个不命中行，普通取页要一直扫到 EOF；B：3 个慢行，紧急取页。
    sid_a = upload(
        [{"level": "INFO", "msg": f"x{i}", "duration_ms": 1} for i in range(200)],
        page_size=5,
    )
    sid_b = upload(
        [{"level": "INFO", "msg": f"s{i}", "duration_ms": 5000} for i in range(3)],
        page_size=1,
    )
    sa, sb = manager.get(sid_a), manager.get(sid_b)

    preempt_at = threading.Event()
    a_reached_5 = threading.Event()
    samples: list[int] = []
    sample_lock = threading.Lock()

    def hook(session: sess_mod.Session) -> None:
        if session is not sa:
            return
        if session._read_no >= 5 and not preempt_at.is_set():
            # 先把 A 停在确定位置，等测试登记 B 的紧急请求后再继续。
            a_reached_5.set()
            preempt_at.wait(5)
        if preempt_at.is_set() and session.scan_yields == 0:
            # 只看第一次让出之前的读取：让出本身就发生在读满 16 行之后。
            with sample_lock:
                samples.append(session._read_no)
            time.sleep(0.002)  # 给 B 的紧急请求观察/抢占窗口

    sa.test_step_hook = hook
    out: dict = {}
    ta = run(lambda: sa.next_page("errors"), out, "a")
    try:
        assert a_reached_5.wait(5)
        start_read = sa._read_no

        tb = run(lambda: sb.next_page("slow", urgent=True), out, "b")
        wait_until(lambda: sid_b in sess_mod.SCAN_GATE.urgent_session_ids())
        preempt_at.set()

        ta.join(15)
        tb.join(15)
        assert not ta.is_alive() and not tb.is_alive()

        # 紧急请求等待期间，A 最多再读 16 个原始行（未命中行都算）：
        # 抢占点 read_no=start_read，最后一次采样不超过 start_read + 16。
        with sample_lock:
            assert samples
            assert max(samples) <= start_read + 16
        a_resp = out["a"]
        assert a_resp["scan_yields"] >= 1
        # A 没有任何命中行：让出后重新拿权续扫到 EOF，出空页而不是短页。
        assert a_resp["rows"] == []
        assert a_resp["page_no"] is None
        assert a_resp["short"] is False
        # B 的紧急请求照原规则出页。
        b_resp = out["b"]
        assert b_resp["urgent"] is True
        assert [r["line_no"] for r in b_resp["rows"]] == [1]
        assert b_resp["page_no"] == 1
        # 单次解压：A 恰好读到自己的文件末尾，B 只读到够出这一页为止。
        assert sa._read_no == 200
        assert sb._read_no == 1
    finally:
        sa.test_step_hook = None
        stop(sid_a)
        stop(sid_b)


# ---------------------------------------------------------------------------
# 2. 让出保留暂存/预读/页号；没有紧急请求后普通取页从原处续扫，不重解压
# ---------------------------------------------------------------------------
def test_plain_resumes_without_redecompress_and_keeps_page_numbers():
    # A：前 30 行不命中，之后 4 个 ERROR 命中（page_size=2）。
    lines = [{"level": "INFO", "msg": f"x{i}", "duration_ms": 1} for i in range(30)]
    lines += [{"level": "ERROR", "msg": f"e{i}", "duration_ms": 1} for i in range(4)]
    sid_a = upload(lines, page_size=2)
    sid_b = upload([{"level": "INFO", "msg": "s", "duration_ms": 5000}], page_size=1)
    sa, sb = manager.get(sid_a), manager.get(sid_b)

    real_open = sess_mod.gzip.open
    opens: list[int] = []

    def counting_open(*args, **kwargs):
        opens.append(1)
        return real_open(*args, **kwargs)

    preempt_at = threading.Event()
    a_parked = threading.Event()
    b_entered = threading.Event()
    b_release = threading.Event()

    def hook_a(session: sess_mod.Session) -> None:
        if session is not sa:
            return
        if session._read_no == 5 and not preempt_at.is_set():
            # 停在“第 5 行已读、下一次读行前”：此后 A 至多再读 16 行。
            a_parked.set()
            preempt_at.wait(5)
        elif preempt_at.is_set():
            time.sleep(0.001)  # 放慢 A，让 B 能及时抢到扫描权

    def hook_b(session: sess_mod.Session) -> None:
        # B 的紧急取页拿到扫描权后停在这里，让 A 先积攒出一次让出。
        if session is sb:
            b_entered.set()
            b_release.wait(5)

    sa.test_step_hook = hook_a
    sb.test_step_hook = hook_b
    out: dict = {}
    sess_mod.gzip.open = counting_open
    try:
        ta = run(lambda: sa.next_page("errors"), out, "a1")
        assert a_parked.wait(5)
        tb = run(lambda: sb.next_page("slow", urgent=True), out, "b")
        wait_until(lambda: sid_b in sess_mod.SCAN_GATE.urgent_session_ids())
        preempt_at.set()
        # 等 A 因紧急请求让出扫描权、B 拿到扫描权并停在钩子里。
        wait_until(lambda: sa.scan_yields >= 1, timeout=10)
        assert b_entered.wait(5)
        # A 已让出：暂存/预读/页号都保留，且还没有出页。
        assert "a1" not in out
        b_release.set()
        tb.join(15)
        ta.join(15)
        assert not ta.is_alive() and not tb.is_alive()

        assert opens == []  # 抢占/续扫期间没有重新打开 gzip
        a_resp = out["a1"]
        # A 让出后从预读行原处续扫，命中行 31..34 一个不少，页号从 1 开始。
        # （B 的紧急取页只出了它自己的一页，没有推进 A 的扫描。）
        assert [r["line_no"] for r in a_resp["rows"]] == [31, 32]
        assert a_resp["page_no"] == 1  # 抢占没有消耗页号
        assert a_resp["short"] is False
        assert a_resp["scan_yields"] == 1
        assert out["b"]["page_no"] == 1

        # 后续普通取页（无紧急请求）直接续扫，不重解压。
        r2 = sa.next_page("errors")
        assert [r["line_no"] for r in r2["rows"]] == [33, 34]
        assert r2["page_no"] == 2
        assert r2["short"] is False  # 满页
        r3 = sa.next_page("errors")
        assert r3["rows"] == [] and r3["eof"] is True
        assert r3["page_no"] is None
        assert opens == []
    finally:
        sa.test_step_hook = None
        sb.test_step_hook = None
        sess_mod.gzip.open = real_open
        stop(sid_a)
        stop(sid_b)


# ---------------------------------------------------------------------------
# 3. 紧急取页字节额度挡住（暂停）时归还扫描权，普通取页得以推进
# ---------------------------------------------------------------------------
def test_urgent_releases_scan_on_pause():
    # B：前两行慢请求，第三行开始是不命中行；暂存额度只够一行。
    # 紧急取页要 2 行 → 扫到第二行时字节额度挡住 → 暂停并归还扫描权。
    b_lines = [
        {"level": "INFO", "msg": f"slow-padding-{i}", "duration_ms": 5000}
        for i in range(2)
    ] + [{"level": "INFO", "msg": f"tail-{i}", "duration_ms": 1} for i in range(10)]
    size0 = len(json.dumps(b_lines[0]).encode())
    sid_b = upload(b_lines, page_size=2, max_pending_bytes=size0)
    sid_a = upload(
        [{"level": "ERROR", "msg": f"e{i}", "duration_ms": 1} for i in range(3)],
        page_size=2,
    )
    sa, sb = manager.get(sid_a), manager.get(sid_b)

    a_started = threading.Event()
    b_parked = threading.Event()
    b_release = threading.Event()

    def hook_a(session: sess_mod.Session) -> None:
        if session is sa and not a_started.is_set():
            # A 拿到扫描权后先挂着，等 B 的紧急请求登记。
            a_started.set()
            time.sleep(0.05)

    def hook_b(session: sess_mod.Session) -> None:
        if session is sb:
            b_parked.set()
            b_release.wait(5)

    sa.test_step_hook = hook_a
    sb.test_step_hook = hook_b
    out: dict = {}
    try:
        ta = run(lambda: sa.next_page("errors"), out, "a")
        assert a_started.wait(5)
        tb = run(lambda: sb.next_page("slow", urgent=True), out, "b")
        assert b_parked.wait(5)
        b_release.set()
        tb.join(15)
        ta.join(15)
        assert not ta.is_alive() and not tb.is_alive()
        b_resp = out["b"]
        assert [r["line_no"] for r in b_resp["rows"]] == [1]
        assert b_resp["paused"] is True and b_resp["pause_line_no"] == 2
        # 紧急请求暂停并归还扫描权后，普通取页拿到了扫描权并出满页。
        a_resp = out["a"]
        assert [r["line_no"] for r in a_resp["rows"]] == [1, 2]
        assert a_resp["page_no"] == 1
    finally:
        sa.test_step_hook = None
        sb.test_step_hook = None
        stop(sid_a)
        stop(sid_b)


# ---------------------------------------------------------------------------
# 4. 等扫描权期间取消一路 / 删除会话：尚未出页的请求 409，且不会出页
# ---------------------------------------------------------------------------
def _parked_plain_request():
    """让会话 A 的普通取页停在扫描中（被测试挂起），返回上下文。"""
    sid_a = upload(
        [{"level": "INFO", "msg": f"x{i}", "duration_ms": 1} for i in range(60)],
        page_size=2,
    )
    sa = manager.get(sid_a)
    started = threading.Event()
    hold = threading.Event()

    def hook(session: sess_mod.Session) -> None:
        if session is sa:
            started.set()
            hold.wait(10)

    sa.test_step_hook = hook
    out: dict = {}
    th = run(lambda: sa.next_page("errors"), out, "a")
    started.wait(5)
    return sid_a, sa, hold, th, out


def test_cancel_stream_aborts_waiting_page_request():
    sid_a, sa, hold, th, out = _parked_plain_request()
    try:
        # A 正挂起在扫描中；取消 errors 一路。取页请求尚未出页。
        r = client.post(f"/sessions/{sid_a}/streams/errors/cancel")
        assert r.status_code == 200
        hold.set()
        th.join(15)
        assert not th.is_alive()
        resp = out["a"]
        assert isinstance(resp, sess_mod.SessionError), resp
        assert resp.status_code == 409
        assert "cancelled" in str(resp)
        # 取消成功后该请求不会再出页：没有消耗页号、没有建立页。
        st = client.get(f"/sessions/{sid_a}").json()
        assert st["streams"]["errors"]["cancelled"] is True
        assert st["streams"]["errors"]["delivered"] == 0
        assert st["streams"]["errors"]["unconfirmed_pages"] == []
        assert st["pending_requests"] == []
    finally:
        sa.test_step_hook = None
        stop(sid_a)


def test_delete_session_aborts_waiting_page_request():
    sid_a, sa, hold, th, out = _parked_plain_request()
    try:
        assert client.delete(f"/sessions/{sid_a}").status_code == 200
        hold.set()
        th.join(15)
        assert not th.is_alive()
        resp = out["a"]
        assert isinstance(resp, sess_mod.SessionError), resp
        assert resp.status_code == 409
        assert "deleted" in str(resp)
        assert client.get(f"/sessions/{sid_a}").status_code == 404
    finally:
        sa.test_step_hook = None


def test_cancel_other_stream_does_not_abort_this_stream():
    sid_a, sa, hold, th, out = _parked_plain_request()
    try:
        assert client.post(f"/sessions/{sid_a}/streams/slow/cancel").status_code == 200
        hold.set()
        th.join(15)
        assert not th.is_alive()
        resp = out["a"]
        # 取消的是另一路：errors 的取页照常出空页（A 文件全是不命中行）。
        assert isinstance(resp, dict), resp
        assert resp["rows"] == [] and resp["eof"] is True
    finally:
        sa.test_step_hook = None
        stop(sid_a)


# ---------------------------------------------------------------------------
# 5. 同一会话按受理顺序取页（只有一个在推进，后来的等前面完成）
# ---------------------------------------------------------------------------
def test_same_session_requests_are_serialized_in_arrival_order():
    sid = upload(
        [{"level": "ERROR", "msg": f"e{i}", "duration_ms": 1} for i in range(6)],
        page_size=2,
    )
    sess = manager.get(sid)
    order: list[str] = []
    started = threading.Event()
    hold = threading.Event()

    def hook(session: sess_mod.Session) -> None:
        if session is sess and not started.is_set():
            started.set()
            hold.wait(10)

    sess.test_step_hook = hook
    out: dict = {}
    try:
        t1 = run(lambda: (sess.next_page("errors"), order.append("1"))[0], out, "1")
        started.wait(5)
        t2 = run(lambda: (sess.next_page("errors"), order.append("2"))[0], out, "2")
        time.sleep(0.1)
        assert "1" not in out and "2" not in out  # 前面的还没出页，后面的不能先出
        hold.set()
        t1.join(15)
        t2.join(15)
        assert order == ["1", "2"]
        assert [r["line_no"] for r in out["1"]["rows"]] == [1, 2]
        assert [r["line_no"] for r in out["2"]["rows"]] == [3, 4]
        assert out["1"]["page_no"] == 1 and out["2"]["page_no"] == 2
    finally:
        sess.test_step_hook = None
        stop(sid)
