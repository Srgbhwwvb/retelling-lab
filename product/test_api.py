"""Run separately with python -m unittest product.test_api -v."""

import asyncio
import json
import secrets
import sqlite3
import tempfile
import threading
import unittest
import uuid
from pathlib import Path

import httpx

from product.api import HERE, ROOT, SLOTS, Engine, create_app
from product.contract import schema


class Workflow(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.db = Path(self.temp.name) / "test.sqlite3"
        self.key = secrets.token_urlsafe(32)
        self.engine = Engine(Path(self.temp.name))
        self.client = self.connect()
        self.id = str(uuid.uuid4())
        self.url = "/v1/cases/" + self.id
        self.payload = {"case_id": self.id, "protocol": "loneliness-v1"}
        self.demo = json.loads((ROOT / "example.json").read_text())
        response = await self.client.post("/v1/cases", json=self.payload)
        self.assertEqual(response.status_code, 201)
        self.tag = response.headers["ETag"]

    def connect(self):
        api = create_app(self.db, self.key, self.engine)
        c = httpx.AsyncClient(
            transport=httpx.ASGITransport(app=api),
            base_url="http://127.0.0.1",
            headers={"Authorization": "Bearer " + self.key},
        )
        self.addAsyncCleanup(c.aclose)
        return c

    async def change(self, method, path="", body=None, status=200, tag=None):
        response = await self.client.request(
            method, self.url + path, json=body, headers={"If-Match": tag or self.tag}
        )
        self.assertEqual(response.status_code, status, response.text[:150])
        if "ETag" in response.headers:
            self.tag = response.headers["ETag"]
        return response

    async def fill(self):
        for m, t in zip(SLOTS, self.demo, strict=True):
            await self.change("PUT", f"/retellings/{m}", {"elapsed_min": m, "text": t})

    async def analyze(self):
        await self.fill()
        await self.change("POST", "/analysis", {"profile": "rules"})

    async def card(self):
        r = await self.client.get(self.url)
        self.assertEqual(r.headers["ETag"], self.tag)
        return r.json()

    async def test_complete_and_frozen(self):
        await self.analyze()
        self.assertEqual((await self.client.get(self.url + "/report")).status_code, 409)
        await self.change("POST", "/confirm")
        await self.change("POST", "/confirm", status=409)
        await self.change(
            "PUT", "/retellings/0", {"text": "новый", "elapsed_min": 0}, 409
        )
        report = (await self.client.get(self.url + "/report")).json()
        self.assertEqual(report["analysis"]["current"]["counts"], [18, 11, 15, 12])
        self.assertAlmostEqual(report["analysis"]["current"]["loss_pp"], 200 / 9)
        self.assertAlmostEqual(report["analysis"]["current"]["omission_pct"], 100 / 3)
        self.assertFalse({"retellings", "history", "evidence"}.intersection(report))
        self.assertNotIn(self.demo[0][:20], json.dumps(report, ensure_ascii=False))
        self.assertEqual(report["analysis"], (await self.card())["analysis"])

    async def test_draft_survives_restart(self):
        await self.change("PUT", "/retellings/40", {"text": "Утро", "elapsed_min": 42})
        self.client = self.connect()
        self.assertEqual((await self.card())["retellings"][0]["elapsed_min"], 42)
        await self.change("POST", "/analysis", {"profile": "rules"}, 409)
        await self.change(
            "PUT", "/retellings/240", {"text": "Солнце", "elapsed_min": 41}, 422
        )

    async def test_duplicate_and_stale(self):
        self.assertEqual(
            (await self.client.post("/v1/cases", json=self.payload)).status_code, 409
        )
        await self.fill()
        await self.change(
            "PUT", "/retellings/0", {"text": "замена", "elapsed_min": 0}, 412, '"1"'
        )
        self.assertEqual((await self.card())["retellings"][0]["text"], self.demo[0])
        self.assertEqual((await self.client.delete(self.url)).status_code, 422)

    async def test_reject_unsafe_and_invalid_input(self):
        r = await self.client.get(self.url, headers={"Authorization": "Bearer wrong"})
        self.assertEqual(r.status_code, 401)
        self.assertEqual(
            (
                await self.client.get(
                    self.url, headers={"Origin": "https://example.org"}
                )
            ).status_code,
            403,
        )
        self.assertEqual(
            (
                await self.client.get(self.url, headers={"Host": "example.org"})
            ).status_code,
            400,
        )
        r = await self.change(
            "PUT",
            "/retellings/0",
            {"text": "private sentence", "name": "secret", "elapsed_min": 0},
            422,
        )
        self.assertNotIn("private", r.text)
        self.assertEqual(r.headers["cache-control"], "no-store")
        await self.change(
            "PUT", "/retellings/0", {"text": "   ", "elapsed_min": 0}, 422
        )
        await self.change(
            "PUT", "/retellings/0", {"text": "А" * 70000, "elapsed_min": 0}, 413
        )

    async def test_edits_and_revert(self):
        await self.analyze()

        def patch(k, v):
            return {"edits": [{"slot": 0, "kind": k, "index": 1, "value": v}]}

        orig = (await self.card())["analysis"]["automatic"]
        await self.change("PATCH", "/review", patch("scene", 0))
        changed = (await self.card())["analysis"]["current"]
        self.assertEqual(changed["loss_pp"], orig["loss_pp"])
        self.assertEqual(changed["scenes"][0][0], 0)
        await self.change("PATCH", "/review", patch("detail", 0))
        a = (await self.card())["analysis"]
        self.assertAlmostEqual(a["current"]["loss_pp"], orig["loss_pp"] - 100 / 24)
        self.assertEqual(a["automatic"], orig)
        for k in ("detail", "scene"):
            await self.change("PATCH", "/review", patch(k, None))
        self.assertEqual((await self.card())["analysis"]["current"], orig)
        await self.change("PATCH", "/review", patch("scene", 2), 422)
        await self.change("POST", "/confirm")
        await self.change("PATCH", "/review", patch("detail", 1), 409)

    async def test_no_start(self):
        self.demo[0] = "Ничего не помню"
        await self.analyze()
        self.assertIsNone((await self.card())["analysis"]["current"]["omission_pct"])

    async def test_missing_model_and_busy(self):
        await self.fill()
        await self.change("POST", "/analysis", {"profile": "e5"}, 503)
        self.assertEqual((await self.card())["state"], "ready")
        with self.engine.gate:
            await self.change("POST", "/analysis", {"profile": "rules"}, 429)
        await self.change("POST", "/analysis", {"profile": "rules"})
        await self.change("POST", "/analysis", {"profile": "rules"}, 409)

    async def test_edit_during_inference(self):
        await self.fill()
        entered, finish = threading.Event(), threading.Event()
        real = self.engine.analyze

        def wait(texts, profile):
            entered.set()
            finish.wait(5)
            return real(texts, profile)

        self.engine.analyze = wait
        job = asyncio.create_task(
            self.change("POST", "/analysis", {"profile": "rules"}, 412)
        )
        self.assertTrue(await asyncio.to_thread(entered.wait, 3))
        await self.change("PUT", "/retellings/40", {"text": "Лес", "elapsed_min": 40})
        finish.set()
        await job
        self.assertIsNone((await self.card())["analysis"])

    async def test_cascade(self):
        await self.analyze()
        await self.change("POST", "/confirm")
        await self.change("DELETE", status=204)
        self.assertEqual((await self.client.get(self.url)).status_code, 404)
        with sqlite3.connect(self.db) as c:
            for table in ("cases", "events", "retellings", "analyses", "reports"):
                self.assertEqual(
                    c.execute(f"SELECT count(*) FROM {table}").fetchone()[0], 0
                )

    async def test_index_and_list(self):
        for path in ("/", "/ui.js", "/ui.css", "/example.json", "/healthz"):
            self.assertEqual((await self.client.get(path)).status_code, 200)
        await self.fill()
        response = await self.client.get("/v1/cases")
        self.assertEqual(response.json()[0]["id"], self.id)
        self.assertNotIn("retellings", response.json()[0])


class Contract(unittest.TestCase):
    def test_published(self):
        self.assertEqual(schema(), json.loads((HERE / "openapi.json").read_text()))
