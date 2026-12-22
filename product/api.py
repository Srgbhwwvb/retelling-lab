"""Loopback HTTP contract. Run from the repository root with python -m product."""

import itertools
import json
import secrets
import sqlite3
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Annotated, Literal

from fastapi import (
    APIRouter,
    FastAPI,
    Header,
    HTTPException,
    Request,
    Response,
    Security,
)
from fastapi import Path as Param
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse
from fastapi.security import HTTPBearer
from pydantic import (
    UUID4,
    BaseModel,
    ConfigDict,
    Field,
    StrictInt,
    field_validator,
    model_validator,
)
from starlette.middleware.trustedhost import TrustedHostMiddleware

from features import words
from product.engine import (
    ENGINE,
    ROOT,
    SLOTS,
    Engine,
    ModelUnavailable,
    evidence,
    score,
)

HERE = Path(__file__).parent
Profile = Literal["rules", "e5"]
State = Literal["draft", "ready", "review", "confirmed"]
Slot = Literal[0, 40, 240, 2880]
Tag = Annotated[
    str,
    Header(
        alias="If-Match",
        pattern=r'^"[1-9][0-9]*"$',
        description="ETag из последнего GET, включая кавычки",
    ),
]
Bit = Annotated[StrictInt, Field(ge=0, le=1)]


class Input(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Create(Input):
    case_id: UUID4
    protocol: Literal["loneliness-v1"]


class Text(Input):
    elapsed_min: Annotated[StrictInt, Field(ge=0, le=10080)]
    text: str = Field(min_length=1, max_length=6000)

    @field_validator("text")
    @classmethod
    def validate_text(cls, v):
        tokens = words(v)
        if not tokens or len(tokens) > 600 or max(map(len, tokens)) > 80 or "\x00" in v:
            raise ValueError("Check length and words")
        return v.strip()


class Run(Input):
    profile: Profile


class Edit(Input):
    slot: Slot
    kind: Literal["detail", "scene"]
    index: Annotated[StrictInt, Field(ge=1, le=24)]
    value: Bit | None

    @model_validator(mode="after")
    def check(self):
        if self.kind == "scene" and self.index > 6:
            raise ValueError("Six scenes")
        return self


class Review(Input):
    edits: list[Edit] = Field(min_length=1, max_length=120)

    @field_validator("edits")
    @classmethod
    def distinct(cls, v):
        if len({(e.slot, e.kind, e.index) for e in v}) != len(v):
            raise ValueError("Duplicate edit")
        return v


class Summary(BaseModel):
    id: UUID4
    version: int
    state: State
    created_at: datetime
    updated_at: datetime


class Sample(Text):
    slot: Slot


class Transition(BaseModel):
    from_min: Slot
    to_min: Slot
    lost: list[int]
    gained: list[int]


class Scores(BaseModel):
    bits: list[list[int]]
    counts: list[int]
    coverage_pct: list[float]
    loss_pp: float
    omission_pct: float | None
    scenes: list[list[int]]
    transitions: list[Transition]


class DiscourseScores(BaseModel):
    topic: float
    local: float
    progression: float


class Analysis(BaseModel):
    profile: Profile
    engine: str
    automatic: Scores
    current: Scores
    overrides: list[Edit]
    detail_names: list[str]
    scene_names: list[str]
    scene_checks: list[list[int]]
    discourse: list[DiscourseScores | None] | None


class Event(BaseModel):
    version: int
    action: str
    recorded_at: datetime
    edits: list[Edit]


class Case(Summary):
    retellings: list[Sample]
    analysis: Analysis | None
    evidence: list[list[str | None]] | None
    history: list[Event]


class Report(Summary):
    protocol: Literal["loneliness-v1"]
    slots: list[Slot]
    elapsed_min: list[int]
    analysis: Analysis


class Error(BaseModel):
    detail: str


def now():
    return datetime.now(UTC).isoformat()


def fail(status, detail):
    raise HTTPException(status, detail)


def dump(obj):
    return json.dumps(obj, ensure_ascii=False, allow_nan=False, separators=(",", ":"))


@contextmanager
def tx(db, write=False):
    conn = sqlite3.connect(db, timeout=3)
    conn.row_factory = sqlite3.Row
    try:
        conn.execute("PRAGMA foreign_keys=ON")
        conn.execute("PRAGMA secure_delete=ON")
        conn.execute("BEGIN IMMEDIATE" if write else "BEGIN")
        yield conn
        conn.commit()
    finally:
        conn.close()


def init(db):
    db.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    db.touch(mode=0o600, exist_ok=True)
    with tx(db, True) as c:
        if c.execute("PRAGMA user_version").fetchone()[0] not in (0, 1):
            raise RuntimeError("Unknown schema")
        c.executescript((HERE / "schema.sql").read_text())


def lookup(c, key, etag=None, states=None):
    row = c.execute("SELECT * FROM cases WHERE id=?", (str(key),)).fetchone()
    if not row:
        fail(404, "case_not_found")
    if etag is not None and etag != f'"{row["version"]}"':
        fail(412, "stale_version")
    if states and row["state"] not in states:
        fail(409, "invalid_state")
    return dict(row)


def event(c, row, action, changes):
    c.execute(
        "INSERT INTO events VALUES(?,?,?,?,?)",
        (row["id"], row["version"], action, dump(changes), row["updated_at"]),
    )


def advance(c, row, response, state, action, changes=None):
    row.update(version=row["version"] + 1, state=state, updated_at=now())
    c.execute(
        "UPDATE cases SET state=:state,version=:version,updated_at=:updated_at WHERE id=:id",
        row,
    )
    event(c, row, action, changes or [])
    response.headers["ETag"] = f'"{row["version"]}"'
    return row


def samples(c, row):
    return [
        dict(v)
        for v in c.execute(
            "SELECT slot,elapsed AS elapsed_min,body AS text FROM retellings WHERE case_id=? ORDER BY slot",
            (row["id"],),
        )
    ]


def content(c, row, report=False):
    snapshot = c.execute(
        "SELECT payload FROM reports WHERE case_id=?", (row["id"],)
    ).fetchone()
    if report and snapshot:
        return json.loads(snapshot["payload"])
    ts = samples(c, row)
    raw = c.execute("SELECT * FROM analyses WHERE case_id=?", (row["id"],)).fetchone()
    history = []
    overrides = {}
    for e in c.execute(
        "SELECT * FROM events WHERE case_id=? ORDER BY version", (row["id"],)
    ):
        edits = json.loads(e["changes"])
        history.append(
            {
                "version": e["version"],
                "action": e["action"],
                "recorded_at": e["recorded_at"],
                "edits": edits,
            }
        )
        for v in edits:
            k = (SLOTS.index(v["slot"]), v["kind"], v["index"] - 1)
            if v["value"] is None:
                overrides.pop(k, None)
            else:
                overrides[k] = v
    a = None
    if raw and not snapshot:
        a = json.loads(raw["payload"])
        a.update(
            profile=raw["profile"],
            engine=raw["engine"],
            overrides=list(overrides.values()),
            current=score(
                a["automatic"]["bits"], {k: v["value"] for k, v in overrides.items()}
            ),
        )
    if snapshot:
        a = json.loads(snapshot["payload"])["analysis"]
    if report:
        return {
            **row,
            "slots": list(SLOTS),
            "protocol": "loneliness-v1",
            "elapsed_min": [t["elapsed_min"] for t in ts],
            "analysis": a,
        }
    return {
        **row,
        "retellings": ts,
        "analysis": a,
        "history": history,
        "evidence": evidence([t["text"] for t in ts]) if a else None,
    }


bearer = HTTPBearer(auto_error=False)
credentials = Security(bearer)


def authorize(request: Request, auth=credentials):
    if not auth or not secrets.compare_digest(
        auth.credentials.encode(), request.app.state.key
    ):
        fail(401, "unauthorized")


ERRORS = {
    401: "unauthorized",
    404: "case_not_found",
    409: "invalid_state / duplicate_case",
    412: "stale_version",
    413: "body_too_large",
    415: "json_required",
    422: "invalid_input / time_order",
    429: "engine_busy",
    503: "e5_unavailable / storage_unavailable",
}


def create_app(db, token, engine=None):
    db = Path(db)
    if len(token) < 24:
        raise ValueError("Use a random local session token")
    init(db)
    engine = engine or Engine()
    api = FastAPI(
        title="Retelling Lab · локальная сверка",
        version="1.0.0",
        docs_url=None,
        redoc_url=None,
        openapi_url=None,
        description="Один оператор. Все изменения существующей цепочки требуют If-Match. Тексты и подсказки доступны только в карточке. Оценка содержания одного рассказа.",
    )
    api.state.key = token.encode()
    api.add_middleware(TrustedHostMiddleware, allowed_hosts=["127.0.0.1", "localhost"])

    @api.middleware("http")
    async def guard(request, call_next):
        h = request.headers
        origin = h.get("origin")
        err = None
        if origin and origin != "http://" + h.get("host", ""):
            err = (403, "origin_denied")
        elif request.method in ("POST", "PUT", "PATCH"):
            if h.get("transfer-encoding") or not h.get("content-length", "").isdigit():
                err = (411, "length_required")
            elif len(h["content-length"]) > 10 or int(h["content-length"]) > 65536:
                err = (413, "body_too_large")
            elif (
                int(h["content-length"])
                and h.get("content-type", "").split(";")[0] != "application/json"
            ):
                err = (415, "json_required")
        if err:
            res = JSONResponse({"detail": err[1]}, status_code=err[0])
        else:
            res = await call_next(request)
        res.headers.update(
            {
                "Cache-Control": "no-store",
                "Referrer-Policy": "no-referrer",
                "X-Content-Type-Options": "nosniff",
                "Content-Security-Policy": "default-src 'self'; frame-ancestors 'none'; base-uri 'none'; form-action 'none'; object-src 'none'",
            }
        )
        return res

    @api.exception_handler(RequestValidationError)
    async def invalid(request, exc):
        return JSONResponse({"detail": "invalid_input"}, 422)

    @api.exception_handler(sqlite3.Error)
    async def storage(request, exc):
        return JSONResponse({"detail": "storage_unavailable"}, 503)

    @api.get("/", include_in_schema=False)
    def home():
        return FileResponse(HERE / "index.html")

    @api.get("/ui.js", include_in_schema=False)
    def script():
        return FileResponse(HERE / "ui.js", media_type="text/javascript")

    @api.get("/ui.css", include_in_schema=False)
    def stylesheet():
        return FileResponse(HERE / "ui.css", media_type="text/css")

    @api.get("/example.json", include_in_schema=False)
    def synthetic():
        return FileResponse(ROOT / "example.json", media_type="application/json")

    @api.get(
        "/healthz",
        summary="Проверить процесс и доступ к базе",
        responses={503: {"model": Error, "description": "storage_unavailable"}},
    )
    def health() -> dict[str, bool]:
        with tx(db) as c:
            c.execute("SELECT id FROM cases LIMIT 1").fetchone()
        return {"ok": True}

    r = APIRouter(
        prefix="/v1/cases",
        dependencies=[Security(authorize)],
        responses={
            k: {"model": Error, "description": v}
            for k, v in {**ERRORS, 403: "origin_denied", 411: "length_required"}.items()
        },
    )

    @r.get("", summary="Список цепочек без текстов, последние изменения первыми")
    def listing(offset: int = 0, limit: int = 50) -> list[Summary]:
        if offset < 0 or offset > 1000000 or not 1 <= limit <= 100:
            fail(422, "invalid_input")
        with tx(db) as c:
            return [
                dict(x)
                for x in c.execute(
                    "SELECT * FROM cases ORDER BY updated_at DESC,id LIMIT ? OFFSET ?",
                    (limit, offset),
                )
            ]

    @r.post(
        "", status_code=201, summary="Начать цепочку по идентификатору UUIDv4 клиента"
    )
    def create(body: Create, response: Response) -> Summary:
        key = str(body.case_id)
        stamp = now()
        with tx(db, True) as c:
            if c.execute("SELECT 1 FROM cases WHERE id=?", (key,)).fetchone():
                fail(409, "duplicate_case")
            c.execute("INSERT INTO cases VALUES(?,1,'draft',?,?)", (key, stamp, stamp))
            row = lookup(c, key)
            event(c, row, "create", [])
        response.headers["ETag"] = '"1"'
        response.headers["Location"] = "/v1/cases/" + key
        return row

    @r.get("/{case_id}", summary="Открыть карточку с текстами, подсказками и историей")
    def get(case_id: UUID4, response: Response) -> Case:
        with tx(db) as c:
            row = lookup(c, case_id)
            response.headers["ETag"] = f'"{row["version"]}"'
            return content(c, row)

    @r.put(
        "/{case_id}/retellings/{slot}",
        summary="Сохранить или заменить пересказ до анализа",
    )
    def put(
        case_id: UUID4,
        slot: Annotated[
            int,
            Param(
                description="Плановая минута", json_schema_extra={"enum": list(SLOTS)}
            ),
        ],
        body: Text,
        response: Response,
        if_match: Tag,
    ) -> Summary:
        if slot not in SLOTS:
            fail(422, "invalid_input")
        with tx(db, True) as c:
            row = lookup(c, case_id, if_match, ("draft", "ready"))
            times = {s["slot"]: s["elapsed_min"] for s in samples(c, row)}
            times[slot] = body.elapsed_min
            ordered = [times[k] for k in sorted(times)]
            if (slot == 0) != (body.elapsed_min == 0) or any(
                b <= a for a, b in itertools.pairwise(ordered)
            ):
                fail(422, "time_order")
            c.execute(
                "INSERT OR REPLACE INTO retellings VALUES(?,?,?,?)",
                (str(case_id), slot, body.elapsed_min, body.text),
            )
            return advance(
                c, row, response, "ready" if len(times) == 4 else "draft", f"put_{slot}"
            )

    @r.post(
        "/{case_id}/analysis",
        summary="Рассчитать один неизменяемый автоматический результат",
    )
    def run(case_id: UUID4, body: Run, response: Response, if_match: Tag) -> Summary:
        with tx(db) as c:
            row = lookup(c, case_id, if_match, ("ready",))
            texts = [s["text"] for s in samples(c, row)]
        if not engine.gate.acquire(blocking=False):
            raise HTTPException(429, "engine_busy", headers={"Retry-After": "1"})
        try:
            try:
                result = engine.analyze(texts, body.profile)
            except ModelUnavailable:
                fail(503, "e5_unavailable")
            with tx(db, True) as c:
                row = lookup(c, case_id, if_match, ("ready",))
                c.execute(
                    "INSERT INTO analyses VALUES(?,?,?,?,?)",
                    (str(case_id), body.profile, ENGINE, dump(result), now()),
                )
                return advance(c, row, response, "review", "analysis")
        finally:
            engine.gate.release()

    @r.patch(
        "/{case_id}/review", summary="Уточнить детали или сцены, null сбрасывает правку"
    )
    def review(
        case_id: UUID4, body: Review, response: Response, if_match: Tag
    ) -> Summary:
        with tx(db, True) as c:
            row = lookup(c, case_id, if_match, ("review",))
            return advance(
                c, row, response, "review", "review", body.model_dump()["edits"]
            )

    @r.post(
        "/{case_id}/confirm",
        summary="Подтвердить текущую версию и закрыть редактирование",
    )
    def confirm(case_id: UUID4, response: Response, if_match: Tag) -> Summary:
        with tx(db, True) as c:
            row = lookup(c, case_id, if_match, ("review",))
            advance(c, row, response, "confirmed", "confirm")
            frozen = content(c, row, True)
            c.execute("INSERT INTO reports VALUES(?,?)", (row["id"], dump(frozen)))
            return row

    @r.get(
        "/{case_id}/report",
        summary="Получить подтверждённые показатели без исходных текстов",
    )
    def report(case_id: UUID4, response: Response) -> Report:
        with tx(db) as c:
            row = lookup(c, case_id, states=("confirmed",))
            response.headers["ETag"] = f'"{row["version"]}"'
            return content(c, row, True)

    @r.delete(
        "/{case_id}", status_code=204, summary="Удалить цепочку и все связанные записи"
    )
    def delete(case_id: UUID4, if_match: Tag):
        with tx(db, True) as c:
            lookup(c, case_id, if_match)
            c.execute("DELETE FROM cases WHERE id=?", (str(case_id),))
        return Response(status_code=204)

    api.include_router(r)
    original_schema = api.openapi

    def described_schema():
        schema = original_schema()
        for path, methods in schema["paths"].items():
            for method, operation in methods.items():
                if (
                    path == "/healthz"
                    or method == "delete"
                    or (method == "get" and path == "/v1/cases")
                ):
                    continue
                codes = operation["responses"]
                reply = codes.get("201", codes.get("200"))
                reply["headers"] = {
                    "ETag": {
                        "description": "Версия цепочки в двойных кавычках",
                        "schema": {"type": "string", "example": '"1"'},
                    }
                }
                if "201" in codes:
                    reply["headers"]["Location"] = {"schema": {"type": "string"}}
        return schema

    api.openapi = described_schema
    return api
