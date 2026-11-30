"""HTTP 层：上传 gzip JSONL，双路分页查询部署日志。

在 /docs（Swagger UI）里即可上传文件并配置：
  level             报错级别（默认 ERROR）
  min_duration_ms   慢请求耗时下限，毫秒（默认 1000）
  page_size         每页行数上限（默认 50）
  max_pending_bytes 待确认日志的暂存字节上限（默认 1_000_000）
"""
from __future__ import annotations

import asyncio
import os
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from pathlib import Path

import anyio.to_thread
from fastapi import FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.responses import JSONResponse, RedirectResponse
from starlette.concurrency import run_in_threadpool

from .session import STREAMS, Session, SessionError, SessionManager

DATA_DIR = Path(os.environ.get("DATA_DIR", "data"))
manager = SessionManager(DATA_DIR)

# 取页请求可能长时间等扫描权（占一个默认线程池线程）。默认线程池（anyio，40）
# 放大一些，避免大量排队取页把状态查询挤掉；即使仍被占满，控制类操作走下面的
# 独立小线程池，取消/删除永远拿得到线程，从而及时唤醒等待中的取页。
_PAGE_WAIT_THREADS = int(os.environ.get("PAGE_WAIT_THREADS", "256"))
_control_pool = ThreadPoolExecutor(max_workers=16, thread_name_prefix="logpager-control")


@asynccontextmanager
async def _lifespan(_app: FastAPI):
    anyio.to_thread.current_default_thread_limiter().total_tokens = _PAGE_WAIT_THREADS
    yield
    _control_pool.shutdown(wait=False, cancel_futures=True)


app = FastAPI(
    title="部署日志双路分页器",
    summary="同一份部署日志：按级别查报错、按耗时下限查慢请求；单次解压、字节上限背压。",
    version="0.2.0",
    lifespan=_lifespan,
)


async def _control(fn, *args):
    """在独立线程池里跑控制类操作（状态/重取/确认/取消/删除）。"""
    return await asyncio.get_running_loop().run_in_executor(_control_pool, fn, *args)


@app.exception_handler(SessionError)
async def _session_error_handler(_req, exc: SessionError) -> JSONResponse:
    return JSONResponse(status_code=exc.status_code, content={"detail": str(exc)})


@app.get("/", include_in_schema=False)
def index() -> RedirectResponse:
    return RedirectResponse("/docs")


def _get(sid: str) -> Session:
    sess = manager.get(sid)
    if sess is None:
        raise HTTPException(status_code=404, detail=f"session {sid!r} not found")
    return sess


@app.post("/sessions", status_code=201, tags=["session"])
async def create_session(
    file: UploadFile = File(..., description="gzip 压缩的 JSONL 部署日志（*.jsonl.gz）"),
    level: str = Form("ERROR", description="报错级别，按 level 字段精确匹配（忽略大小写）"),
    min_duration_ms: float = Form(1000.0, description="慢请求耗时下限（毫秒），按 duration_ms 字段过滤"),
    page_size: int = Form(50, description="每页行数上限"),
    max_pending_bytes: int = Form(1_000_000, description="待确认日志的暂存字节上限"),
):
    if page_size < 1:
        raise HTTPException(status_code=422, detail="page_size must be >= 1")
    if max_pending_bytes < 1:
        raise HTTPException(status_code=422, detail="max_pending_bytes must be >= 1")
    sess = await run_in_threadpool(
        manager.create,
        file.file,
        level=level,
        min_duration_ms=min_duration_ms,
        page_size=page_size,
        max_pending_bytes=max_pending_bytes,
    )
    return {
        "session_id": sess.id,
        "streams": list(STREAMS),
        "config": sess.status()["config"],
    }


@app.get("/sessions/{sid}", tags=["session"])
async def session_status(sid: str):
    sess = _get(sid)
    return await _control(sess.status)


@app.delete("/sessions/{sid}", tags=["session"])
async def delete_session(sid: str):
    """删除会话；排队中尚未出页的请求会收到 409（已取消）。"""
    sess = manager.get(sid)
    if sess is None:
        raise HTTPException(status_code=404, detail=f"session {sid!r} not found")
    ok = await _control(manager.close, sid)
    if not ok:
        raise HTTPException(status_code=404, detail=f"session {sid!r} not found")
    return {"deleted": sid}


@app.post("/sessions/{sid}/streams/{stream}/pages/next", tags=["pages"])
async def next_page(
    sid: str,
    stream: str,
    limit: int | None = Query(None, description="本页行数上限，缺省用会话 page_size"),
    urgent: bool = Query(
        False,
        description="紧急取页：优先抢占扫描权，按原规则出页（可能为空页）",
    ),
):
    """取下一页；可能触发续扫。暂停时返回 pause_line_no 与 staged_bytes。

    * 同一会话的取页请求按受理顺序处理；
    * ``urgent=true`` 时登记为紧急等待者，其他会话的普通取页最多再读 16 个
      原始行（未命中行、预读行都算）就让出扫描权，让紧急请求先出页；
    * 普通取页被抢占时保留暂存、预读行和页号，不会因抢占出短页，重新拿到
      扫描权后从原处续扫（不重新解压）。
    """
    sess = _get(sid)
    if limit is not None and limit < 1:
        raise HTTPException(status_code=422, detail="limit must be >= 1")
    # 可能在等扫描权，放到默认线程池执行，避免阻塞事件循环
    return await run_in_threadpool(sess.next_page, stream, limit, urgent)


@app.get("/sessions/{sid}/streams/{stream}/pages/{page_no}", tags=["pages"])
async def refetch_page(sid: str, stream: str, page_no: int):
    """按原页号重取未确认的页（等待取页期间仍可用）。"""
    sess = _get(sid)
    return await _control(sess.get_page, stream, page_no)


@app.post("/sessions/{sid}/streams/{stream}/pages/{page_no}/ack", tags=["pages"])
async def ack_page(sid: str, stream: str, page_no: int):
    """确认一页：释放该页中无人再等的正文，空间够了后续取页会接着扫。"""
    sess = _get(sid)
    return await _control(sess.ack_page, stream, page_no)


@app.post("/sessions/{sid}/streams/{stream}/cancel", tags=["pages"])
async def cancel_stream(sid: str, stream: str):
    """停读一路：释放其全部暂存，并取消该路尚未出页的排队请求（409）。"""
    sess = _get(sid)
    return await _control(sess.cancel_stream, stream)
