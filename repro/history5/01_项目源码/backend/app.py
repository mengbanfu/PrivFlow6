"""Single-machine teaching console. Operator views use synthetic data only."""

import collections
import json
import secrets
import threading
import time
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.trustedhost import TrustedHostMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field
from sqlalchemy import text

from agents.extension import ArchiveOrder
from agents.flow import run
from agents.local import Local, health
from business import Claim
from privacy.vault import Vault
from settings import ABLATIONS, ALL_PROFILES, OUT, POLICIES, TEAM_PROFILES, WORK, compact

app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)
app.add_middleware(TrustedHostMiddleware, allowed_hosts=["127.0.0.1", "localhost", "testserver"])
vault = Vault(WORK / "live.sqlite")
jobs = collections.OrderedDict()
lock = threading.RLock()
pool = threading.BoundedSemaphore(1)
dist = Path(__file__).resolve().parents[1] / "frontend" / "dist"


@app.middleware("http")
async def local(request: Request, call_next):
    origin = request.headers.get("origin")
    if origin and origin != "http://" + request.headers["host"]:
        return JSONResponse({"detail": "仅允许同源请求"}, status_code=403)
    if request.method != "GET" and request.headers.get("X-PrivFlow") != "local":
        return JSONResponse({"detail": "非控制台操作"}, status_code=403)
    if int(request.headers.get("content-length", "0") or 0) > 16384:
        return JSONResponse({"detail": "请求过大"}, status_code=413)
    res = await call_next(request)
    res.headers.update(
        {
            "Cache-Control": "no-store",
            "Referrer-Policy": "no-referrer",
            "X-Content-Type-Options": "nosniff",
            "Content-Security-Policy": "default-src 'self'; img-src 'self' data: blob:; style-src 'self' 'unsafe-inline'; frame-ancestors 'none'; object-src 'none'; base-uri 'none'",
        }
    )
    return res


@app.exception_handler(RequestValidationError)
async def invalid(request, exc):
    return JSONResponse({"detail": "请核对字段、范围与任务编号"}, status_code=422)


class Job(BaseModel):
    model_config = ConfigDict(extra="forbid")
    claim: Claim
    strategies: list[str] = Field(min_length=1, max_length=5)
    profile: Literal["qwen", "mini", "mixed", "five", "five_dual"] = "mixed"
    archive: ArchiveOrder | None = None
    compare: bool = Field(default=False, strict=True)
    k: int = Field(ge=1, le=4, default=2, strict=True)


@app.get("/api/health")
def status():
    return {"models": health(), "live": len(jobs), "sample_data": True, "edition": "PrivFlow5"}


def execute(job_id, data):
    job = jobs[job_id]
    llm = Local()
    try:
        plan = (
            [(p, "PF") for p in ("mixed", "five_dual", "five")]
            if data.compare
            else [(data.profile, p) for p in data.strategies]
        )
        for profile, policy in plan:

            def emit(msg, policy=policy, profile=profile):
                with lock:
                    job["stream"].append(dict(policy=policy, profile=profile, **msg))

            result = run(
                data.claim,
                policy,
                profile,
                llm,
                vault,
                emit,
                data.k,
                archive=data.archive if profile in TEAM_PROFILES else None,
            )
            with lock:
                job["outputs"].append(result)
                job["stream"].append({"kind": "finish", "policy": policy, "profile": profile})
    except Exception as exc:  # noqa: BLE001 -- keep raw exceptions inside the operator boundary
        with lock:
            job["failure"] = type(exc).__name__
    finally:
        llm.close()
        with lock:
            job["done"] = True
        pool.release()


@app.post("/api/jobs")
def launch(data: Job):
    if len(set(data.strategies)) != len(data.strategies) or not set(data.strategies) <= set(
        POLICIES + ABLATIONS
    ):
        raise HTTPException(422, "策略无效")
    if data.compare and (data.strategies != ["PF"] or data.profile != "five"):
        raise HTTPException(422, "三版对照固定联合检查，请以五角色三模型启动")
    if data.profile not in TEAM_PROFILES and data.archive is not None:
        raise HTTPException(422, "三角色模式没有摘要归档权限")
    online = health()
    if not all(online.get(m) for m in ALL_PROFILES[data.profile]):
        raise HTTPException(503, "模型服务未就绪，请使用一键启动")
    if not pool.acquire(blocking=False):
        raise HTTPException(409, "正在推理，请等当前任务完成")
    job_id = secrets.token_hex(12)
    with lock:
        jobs[job_id] = {
            "id": job_id,
            "ref": data.claim.ref,
            "stream": [],
            "outputs": [],
            "compare": data.compare,
            "done": False,
        }
        if len(jobs) > 40:
            jobs.popitem(last=False)
    threading.Thread(target=execute, args=(job_id, data), daemon=True).start()
    return {"id": job_id}


@app.get("/api/jobs/{key}")
def read_job(key: str):
    with lock:
        if key not in jobs:
            raise HTTPException(404, "此任务不可用")
        return json.loads(compact(jobs[key]))


@app.get("/api/audit")
def audit():
    return {"verified": vault.verify(), "items": vault.items(), "log": vault.recent(), "now": time.time()}


class Scope(BaseModel):
    task: str = Field(pattern="^[a-f0-9]{16}$")
    ref: str = Field(pattern="^[a-f0-9]{24}$")


@app.post("/api/revoke")
def revoke(item: Scope):
    try:
        vault.revoke(item.ref, item.task)
    except PermissionError:
        raise HTTPException(403, "任务不匹配")
    return {"revoked": True}


@app.post("/api/probe")
def probe(item: Scope):
    # No plaintext is returned by this operator-only diagnostic.
    checks = {}
    is_summary = any(x["id"] == item.ref and x["receiver"] == "归档库" for x in vault.items())
    probes = (
        [("审批", "摘要归档"), ("归档库", "差旅核验"), ("归档库", "摘要归档")]
        if is_summary
        else [("财务", "差旅核验"), ("审批", "留档"), ("审批", "差旅核验")]
    )
    for actor, purpose in probes:
        try:
            vault.read(item.ref, item.task, actor, purpose)
            ok = True
        except PermissionError:
            ok = False
        checks[actor + " / " + purpose] = ok
    return checks


@app.post("/api/integrity")
def integrity():
    isolated = Vault()
    isolated.put("sample", "行程", "审批", "核验", "演示", {"ok": True})
    before = isolated.verify()
    with isolated.engine.begin() as db:
        db.execute(text("UPDATE audit SET payload='{}'"))
    after = isolated.verify()
    isolated.engine.dispose()
    return {"before": before, "after": after}


@app.get("/api/results")
def results():
    def load(name):
        f = OUT / (name + ".json")
        return json.loads(f.read_text(encoding="utf-8")) if f.exists() else None

    return {"composition": load("composition"), "study": load("summary")}


@app.get("/api/risk")
def bounded_risk():
    path = OUT / "risk_s4.json"
    if not path.is_file():
        return {"travel": []}
    return {"travel": json.loads(path.read_text(encoding="utf8"))["travel"]}


@app.get("/api/priors")
def priors():
    # S1 is an exhaustive check of fictional location codes. No personal records.
    p = OUT / "side_info.jsonl"
    if not p.is_file():
        return []
    return [json.loads(line) for line in p.read_text(encoding="utf8").splitlines() if line.strip()]


@app.get("/api/export/{target}")
def export(target: Literal["summary", "composition", "metrics"]):
    path = OUT / (target + (".csv" if target == "metrics" else ".json"))
    if not path.is_file():
        raise HTTPException(404, "尚未完成实验")
    return FileResponse(path, filename=path.name)


@app.get("/api/replay")
def replay():
    f = OUT / "five_demo.json"
    if not f.exists():
        f = OUT / "demo.json"
    if not f.exists():
        return None
    return json.loads(f.read_text(encoding="utf-8"))


@app.get("/api/team")
def team_stats():
    f = OUT / "five_summary.json"
    return json.loads(f.read_text(encoding="utf8")) if f.is_file() else None


@app.get("/api/team/cases")
def team_cases():
    f = OUT / "five_explorer.json"
    if not f.is_file():
        return []
    return FileResponse(f, media_type="application/json")


@app.get("/api/team/csv")
def team_csv():
    f = OUT / "five_metrics.csv"
    if not f.is_file():
        raise HTTPException(404, "扩展实验尚未完成")
    return FileResponse(f, filename=f.name)


@app.get("/")
def home():
    return FileResponse(dist / "index.html")


app.mount("/assets", StaticFiles(directory=dist / "assets", check_dir=False), name="assets")
