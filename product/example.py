"""Run the complete synthetic workflow against a running local instance."""

import getpass
import http.client
import json
import uuid
from pathlib import Path


def example(token, port=8765):
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=30)
    key = str(uuid.uuid4())
    base = "/v1/cases"
    path = f"{base}/{key}"
    version = None

    def send(method, url, obj=None):
        nonlocal version
        headers = {"Authorization": "Bearer " + token}
        if version and method != "GET":
            headers["If-Match"] = version
        if obj is not None:
            headers["Content-Type"] = "application/json"
        data = json.dumps(obj, ensure_ascii=False).encode() if obj is not None else None
        conn.request(method, url, body=data, headers=headers)
        r = conn.getresponse()
        raw = r.read()
        if r.status not in (200, 201, 204):
            raise RuntimeError(f"HTTP {r.status} {raw.decode()}")
        version = r.getheader("ETag", version)
        print(
            method, url.replace(key, "{id}"), r.status, "ETag", r.getheader("ETag", "—")
        )
        return json.loads(raw) if raw else None

    try:
        send("POST", base, {"case_id": key, "protocol": "loneliness-v1"})
        texts = json.loads(
            (Path(__file__).resolve().parents[1] / "example.json").read_text()
        )
        for m, t in zip((0, 40, 240, 2880), texts, strict=True):
            send("PUT", f"{path}/retellings/{m}", {"elapsed_min": m, "text": t})
        send("POST", path + "/analysis", {"profile": "rules"})
        before = send("GET", path)["analysis"]["current"]
        assert before["counts"] == [18, 11, 15, 12]
        for value in (0, None):
            send(
                "PATCH",
                path + "/review",
                {"edits": [{"slot": 0, "kind": "detail", "index": 1, "value": value}]},
            )
            after = send("GET", path)["analysis"]["current"]
            print("L", round(after["loss_pp"], 2))
            assert after["counts"][0] == (17 if value == 0 else 18)
        send("POST", path + "/confirm")
        out = send("GET", path + "/report")
        assert "retellings" not in out and "evidence" not in out
        assert out["analysis"]["current"] == before
        send("DELETE", path)
    finally:
        conn.close()


if __name__ == "__main__":
    example(getpass.getpass("Ключ запущенного локального сервера: ").strip())
