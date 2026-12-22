"""Loopback HTTP benchmark. Synthetic warm-up, one fresh database per run, no raw output."""

import argparse
import http.client
import json
import os
import platform
import secrets
import socket
import statistics
import subprocess
import sys
import tempfile
import time
import uuid
from pathlib import Path

BASE = Path(__file__).resolve().parents[1]
SLOTS = (0, 40, 240, 2880)
MB = 1024**2


def worker(folder):
    import resource

    import uvicorn

    from product.api import create_app
    from product.engine import Engine

    def rss():
        return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (
            MB if sys.platform == "darwin" else 1024
        )

    class Timed(Engine):
        def __init__(self):
            super().__init__()
            self.load_ms = None
            self.cpu = []

        def load(self):
            if self.model is not None:
                return self.model
            start = time.perf_counter()
            result = super().load()
            self.load_ms = (time.perf_counter() - start) * 1000
            return result

        def analyze(self, texts, profile):
            start = time.process_time()
            out = super().analyze(texts, profile)
            self.cpu.append((time.process_time() - start) * 1000)
            return out

    e = Timed()
    app = create_app(folder / "cases.sqlite3", sys.stdin.readline().strip(), e)
    server = uvicorn.Server(
        uvicorn.Config(app, access_log=False, log_level="error", proxy_headers=False)
    )
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        sock.listen(16)
        print(sock.getsockname()[1], flush=True)
        try:
            server.run(sockets=[sock])
        except (KeyboardInterrupt, SystemExit):
            pass
    (folder / "usage.json").write_text(
        json.dumps({"peak": rss(), "cpu": e.cpu, "load": e.load_ms})
    )


def run(profile, seqs):
    import signal

    temp = BASE / "private"
    temp.mkdir(mode=0o700, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=temp) as path:
        root = Path(path)
        key = secrets.token_urlsafe(32)
        t0 = time.perf_counter()
        proc = subprocess.Popen(
            [sys.executable, "-m", "product.benchmark", "--worker", path],
            cwd=BASE,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            text=True,
        )
        try:
            proc.stdin.write(key + "\n")
            proc.stdin.close()
            port = int(proc.stdout.readline().strip())
            conn = http.client.HTTPConnection("127.0.0.1", port, timeout=60)
            hdr = {"Authorization": "Bearer " + key, "Content-Type": "application/json"}

            def send(method, url, obj=None, tag=None):
                body = (
                    json.dumps(obj, ensure_ascii=False).encode()
                    if obj is not None
                    else None
                )
                start = time.perf_counter()
                conn.request(
                    method, url, body, {**hdr, **({"If-Match": tag} if tag else {})}
                )
                res = conn.getresponse()
                data = res.read()
                ms = (time.perf_counter() - start) * 1000
                if res.status not in (200, 201, 204):
                    raise RuntimeError(f"HTTP {res.status} during {method}")
                return ms, res.getheader("ETag"), data

            send("GET", "/healthz")
            startup = (time.perf_counter() - t0) * 1000
            db = root / "cases.sqlite3"
            empty = db.stat().st_size
            elapsed = []
            sizes = []
            reads = []
            demo = json.loads((BASE / "example.json").read_text())
            for i, texts in enumerate([demo] + seqs):
                cid = str(uuid.uuid4())
                url = "/v1/cases/" + cid
                _, tag, _ = send(
                    "POST", "/v1/cases", {"case_id": cid, "protocol": "loneliness-v1"}
                )
                for m, t in zip(SLOTS, texts, strict=True):
                    _, tag, _ = send(
                        "PUT",
                        f"{url}/retellings/{m}",
                        {"elapsed_min": m, "text": t},
                        tag,
                    )
                ms, tag, _ = send("POST", url + "/analysis", {"profile": profile}, tag)
                dur, _, case = send("GET", url)
                if i == 0:
                    assert json.loads(case)["analysis"]["current"]["counts"] == [
                        18,
                        11,
                        15,
                        12,
                    ]
                _, tag, _ = send("POST", url + "/confirm", tag=tag)
                _, _, report = send("GET", url + "/report")
                assert not {"retellings", "evidence", "history"}.intersection(
                    json.loads(report)
                )
                if i:
                    elapsed.append(ms)
                    sizes.append(len(report))
                    reads.append(dur)
                else:
                    cold = ms
                    send("DELETE", url, tag=tag)
            conn.close()
            final = db.stat().st_size
        finally:
            if proc.poll() is None:
                proc.send_signal(signal.SIGINT)
            proc.wait(timeout=15)
        usage = json.loads((root / "usage.json").read_text())
        assert len(usage["cpu"]) == len(seqs) + 1
        return {
            "startup": startup,
            "cold": cold,
            "peak": usage["peak"],
            "load": usage["load"],
            "cpu": usage["cpu"][1:],
            "analysis": elapsed,
            "card": reads,
            "report": sizes,
            "empty": empty,
            "final": final,
        }


def summarize(rows, n):
    import numpy as np

    result = {}
    for key in (
        "startup",
        "cold",
        "peak",
        "load",
        "cpu",
        "analysis",
        "card",
        "report",
        "empty",
        "final",
    ):
        if rows[0][key] is None:
            continue
        samples = np.array([v[key] for v in rows]).flatten()
        result[key] = {
            "n": len(samples),
            "median": round(float(np.median(samples)), 3),
            "max": round(float(samples.max()), 3),
        }
        if len(samples) >= 20:
            result[key]["p95"] = round(float(np.percentile(samples, 95)), 3)
    result["growth_per_case_bytes"] = round(
        statistics.mean(v["final"] - v["empty"] for v in rows) / n, 1
    )
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--worker", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--docx", type=Path)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--rules-only", action="store_true")
    args = parser.parse_args()
    if args.worker:
        return worker(args.worker)
    if args.repeats < 1:
        parser.error("--repeats must be positive")
    import importlib.metadata as md
    import random

    from corpus import read
    from features import words

    if args.docx:
        texts = read(args.docx)[1]
    else:
        texts = [json.loads((BASE / "example.json").read_text())]
    profiles = ["rules"] if args.rules_only else ["rules", "e5"]
    data = {name: [] for name in profiles}
    for i in range(args.repeats):
        seqs = list(texts)
        random.Random(20261019 + i).shuffle(seqs)
        for profile in profiles[:: (-1 if i % 2 else 1)]:
            row = run(profile, seqs)
            data[profile].append(row)
            print(
                profile,
                i + 1,
                round(statistics.median(row["analysis"]), 2),
                "ms",
                flush=True,
            )
    out = {
        "dataset": "course" if args.docx else "synthetic",
        "cases": len(texts),
        "words": sum(len(words(t)) for seq in texts for t in seq),
        "repeats": args.repeats,
        "platform": platform.system(),
        "release": platform.mac_ver()[0] or platform.release(),
        "arch": platform.machine(),
        "python": platform.python_version(),
        "cores": os.cpu_count(),
        "packages": {
            name: md.version(name)
            for name in ["fastapi", "uvicorn", "pydantic", "numpy", "scipy"]
            + ([] if args.rules_only else ["onnxruntime", "tokenizers"])
        },
        "metrics": {k: summarize(rows, len(texts)) for k, rows in data.items()},
    }
    if not args.rules_only:
        out["files_bytes"] = {
            name: (BASE / ".models" / name).stat().st_size
            for name in ("model.onnx", "tokenizer.json")
        }
    path = BASE / "private" / "benchmark.json"
    path.write_text(json.dumps(out, indent=2) + "\n")
    print("Aggregates written to private/benchmark.json")


if __name__ == "__main__":
    main()
