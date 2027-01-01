"""Time a private loopback tkm_serve instance. Each client call opens a new connection."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import http.client
import json
import math
import os
from pathlib import Path
import secrets
import shutil
import socket
import subprocess
import threading
import time

from inventory import DATA, models, require
from llm import asset
from pairs import environment
from protocol import digest, finite, parse, positive_int, read, write

HOST = "127.0.0.1"
COUNTERS = ("requests_total", "requests_completed_total", "requests_cancelled_total",
            "requests_auth_failed_total", "requests_503_total", "prompt_tokens_total",
            "completion_tokens_total", "prefill_chunks_total", "kv_prefix_cache_hits_total")
GAUGES = ("queue_depth", "active_prefill_slots", "active_decode_slots", "kv_blocks_total")


def quantile(values, probability):
    """Nearest rank. The minimum count controls display, not confidence."""
    if len(values) < {0.5: 1, 0.95: 20, 0.99: 100}[probability]:
        return None
    return sorted(values)[math.ceil(probability * len(values)) - 1]


def distribution(values):
    return {f"p{int(p*100)}": quantile(values, p) for p in (0.5, 0.95, 0.99)}


def metrics(text):
    out = {}
    for line in text.splitlines():
        if not line.startswith("tokamak_"):
            continue
        name, val = line.split()
        name = name.removeprefix("tokamak_")
        require(name not in out, "duplicate metric")
        if name in COUNTERS + GAUGES:
            out[name] = int(val)
            require(out[name] >= 0, "negative metric")
    require(set(COUNTERS + GAUGES) == set(out), "missing server metrics or Paged KV disabled")
    return out


def prompt(index, repeats, shared):
    key = "same" if shared else f"variant {index:04d}"
    return key + ": " + ("The quick brown fox jumps over a log. " * repeats) + "Continue this story."


def read_stream(response):
    """Time complete SSE data lines. Ignore the initial empty role announcement."""
    rid, finish, first, last = None, None, None, None
    chunks = []
    while True:
        line = response.readline(65536)
        stamp = time.perf_counter_ns()
        require(line.endswith(b"\n"), "truncated SSE line")
        if not line.strip():
            continue
        if line.rstrip() == b"data: [DONE]":
            require(chunks and finish in ("length", "stop"), "incomplete SSE response")
            return dict(id=rid, finish=finish, first_ns=first, last_ns=last, body_ns=stamp,
                        chunks=len(chunks), output=hashlib.sha256("".join(chunks).encode()).hexdigest())
        require(line.startswith(b"data: ") and finish is None, "unexpected SSE frame")
        frame = parse(line[6:].decode("utf8"))
        choice, = frame["choices"]
        delta = choice["delta"]
        require(choice["index"] == 0, "invalid choice")
        if rid is None:
            rid = frame["id"]
            require(rid and delta.get("role") == "assistant" and not delta.get("content")
                    and choice["finish_reason"] is None, "missing opening SSE frame")
            continue
        require(frame["id"] == rid and "role" not in delta, "mixed SSE responses")
        finish = choice["finish_reason"]
        if finish is None:
            content = delta.get("content")
            require(isinstance(content, str) and content, "empty text frame")
            first = first or stamp
            last = stamp
            chunks.append(content)
        else:
            require(not delta, "bad final SSE frame")


class Client:
    def __init__(self, port, token):
        self.port = port
        self.headers = {"Authorization": "Bearer " + token, "Connection": "close",
                        "Content-Type": "application/json"}

    def get(self, path):
        conn = http.client.HTTPConnection(HOST, self.port, timeout=5)
        try:
            conn.request("GET", path, headers=self.headers)
            resp = conn.getresponse()
            require(resp.status == 200, f"{path}: HTTP {resp.status}")
            return resp.read().decode("utf8")
        finally:
            conn.close()

    def drain(self, expected):
        end = time.perf_counter() + 30
        while time.perf_counter() < end:
            data = metrics(self.get("/metrics"))
            finished = data["requests_completed_total"] + data["requests_cancelled_total"]
            if (finished >= expected and data["queue_depth"] == data["active_prefill_slots"]
                    == data["active_decode_slots"] == 0):
                return data
            time.sleep(.05)
        raise ValueError(f"incomplete server counters or unreclaimed slots after {expected} requests: {data}")

    def post(self, job, cancel=False):
        payload = json.dumps(dict(model="local", temperature=0, max_tokens=job["limit"],
                                  messages=[dict(role="user", content=job["prompt"])],
                                  stream=cancel or job.get("stream", False))).encode()
        conn = http.client.HTTPConnection(HOST, self.port, timeout=120)
        started = time.perf_counter_ns()
        result = {"index": job["index"], "start_ns": started, "cancel": cancel}
        try:
            conn.request("POST", "/v1/chat/completions", body=payload, headers=self.headers)
            response = conn.getresponse()
            result["status"] = response.status
            require(response.status == 200, f"HTTP {response.status}")
            if cancel:
                line = response.readline(65536)
                require(line.startswith(b"data: "), "missing initial SSE frame")
                result["id"] = parse(line[6:].decode())["id"]
            elif job.get("stream"):
                result.update(read_stream(response))
            else:
                body = response.read()
                result["body_ns"] = time.perf_counter_ns()
                obj = parse(body.decode("utf8"))
                choice, = obj["choices"]
                usage = obj["usage"]
                text = choice["message"]["content"]
                require(isinstance(text, str) and text, "missing completion")
                result.update(id=obj["id"], finish=choice["finish_reason"],
                              output=hashlib.sha256(text.encode()).hexdigest(),
                              generated=usage["completion_tokens"], prompt=usage["prompt_tokens"],
                              total=usage["total_tokens"], cached=usage["prompt_tokens_details"]["cached_tokens"])
        except Exception as exc:
            result["error"] = f"{type(exc).__name__}: {exc}"
        finally:
            conn.close()
            result["end_ns"] = time.perf_counter_ns()
        return result


def measure(client, jobs, concurrency):
    barrier = threading.Barrier(concurrency + 1, timeout=30)

    def worker(chunk):
        barrier.wait()
        return [client.post(job) for job in chunk]

    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        futures = [pool.submit(worker, jobs[i::concurrency]) for i in range(concurrency)]
        utc, start = time.time_ns(), time.perf_counter_ns()
        barrier.wait()
        rows = [r for f in futures for r in f.result()]
        stop, end_utc = time.perf_counter_ns(), time.time_ns()
    return dict(start_ns=start, end_ns=stop, start_utc_ns=utc, end_utc_ns=end_utc,
                rows=sorted(rows, key=lambda r: r["index"]))


def summarize(plan, result, traces):
    before, after = result["before"], result["after"]
    jobs, rows = plan["jobs"], result["rows"]
    warm, cancel, last = (result[k] for k in ("warmup", "cancel", "shutdown"))
    items = [warm, cancel, *rows, last]
    require(all(r.get("status") == 200 and "error" not in r for r in items), "failed HTTP request")
    require(len(rows) == len(jobs) > 0 and len(traces) == len(items)
            and len({r["id"] for r in items}) == len(items), "missing or duplicate response")
    by_id = {t["id"]: t for t in traces}
    require(set(by_id) == {r["id"] for r in items}, "server trace mismatch")
    require(by_id[cancel["id"]]["mode"] == 1 and cancel["cancel"] is True
            and before["requests_cancelled_total"] == 1, "unconfirmed client cancellation")
    require(all(t["sample_failed"] == 0 for t in traces), "sampling failure")
    for data in before, after:
        require(data["kv_blocks_total"] == plan["pages"] and data["requests_auth_failed_total"] == 0
                and data["requests_503_total"] == 0 and data["queue_depth"] == 0
                and data["active_decode_slots"] == data["active_prefill_slots"] == 0, "server error")
    diff = {k: after[k] - before[k] for k in COUNTERS}
    require(min(diff.values()) >= 0 and diff["requests_total"] == diff["requests_completed_total"] == len(rows)
            and diff["requests_cancelled_total"] == 0, "request counters disagree")
    streaming = plan.get("stream", False)
    require(all(job.get("stream", False) == streaming for job in jobs), "mixed transport")
    if streaming:
        # This server does not send token counts over SSE. Reconcile its per-ID
        # traces against the independently collected metrics snapshots.
        converted = []
        for r in rows:
            t = by_id[r["id"]]
            require(r["start_ns"] < r["first_ns"] <= r["last_ns"] <= r["body_ns"]
                    and positive_int(r["chunks"]), "bad SSE timing")
            converted.append(dict(r, prompt=t["prompt"], generated=t["generated"],
                                  cached=t["cached"], total=t["prompt"] + t["generated"]))
        rows = converted
    else:
        require(all("first_ns" not in r for r in rows), "wrong transport")
    require(sum(r["generated"] for r in rows) == diff["completion_tokens_total"]
            and sum(r["prompt"] for r in rows) == diff["prompt_tokens_total"], "token counters disagree")
    for r in (warm, last):
        require(by_id[r["id"]]["mode"] == 0 and r["generated"] > 0, "control failed")
    queue, first, wall, peaks = [], [], [], []
    for job, r in zip(jobs, rows):
        t = by_id[r["id"]]
        require(r["index"] == job["index"] and not r["cancel"] and t["mode"] == 0,
                "wrong terminal state")
        require(positive_int(r["prompt"]) and positive_int(r["generated"])
                and r["total"] == r["prompt"] + r["generated"] <= plan["context"]
                and 0 <= r["cached"] <= r["prompt"], "bad usage")
        require((r["finish"] == "stop" and r["generated"] <= job["limit"])
                or (r["finish"] == "length" and r["generated"] == job["limit"]), "truncated completion")
        require(all(r[k] == t[k] for k in ("prompt", "generated", "cached")), "trace usage mismatch")
        require(1 <= t["batch"] <= plan["batch"] and all(finite(t[k]) for k in (
            "queue_ms", "ttft_ms", "elapsed_ms")) and 0 <= t["queue_ms"] <= t["ttft_ms"] <= t["elapsed_ms"]
            and t["ttft_ms"] > 0, "invalid admission or first-token timing")
        require(result["start_ns"] <= r["start_ns"] < r["body_ns"] <= r["end_ns"] <= result["end_ns"],
                "client timestamp outside measured batch")
        queue.append(t["queue_ms"])
        first.append(t["ttft_ms"])
        wall.append((r["body_ns"] - r["start_ns"]) / 1e6)
        peaks.append(t["batch"])
    seconds = (result["end_ns"] - result["start_ns"]) / 1e9
    return dict(completed=len(rows), seconds=seconds, generated=diff["completion_tokens_total"],
                tokens_per_second=diff["completion_tokens_total"] / seconds, peak_batch=max(peaks),
                server_queue_ms=distribution(queue), server_first_ms=distribution(first),
                client_ms=distribution(wall), counters=diff, stream=streaming,
                client_first_content_ms=distribution([(r["first_ns"] - r["start_ns"]) / 1e6
                                                      for r in rows]) if streaming else None,
                client_last_content_ms=distribution([(r["last_ns"] - r["start_ns"]) / 1e6
                                                     for r in rows]) if streaming else None)


def replay(folder):
    record = read(folder / "process.json")
    require(type(record["exit_code"]) is int and record["exit_code"] == 0
            and "error" not in record, "server failed")
    for name in ("stdout.log", "stderr.log", "plan.json", "raw.json"):
        require(digest(folder / name) == record[name], f"changed {name}")
    with (folder / "stdout.log").open(encoding="utf-8", errors="replace") as stream:
        rows = [parse(s.removeprefix("TKM_SERVICE ")) for s in stream if s.startswith("TKM_SERVICE ")]
    return summarize(read(folder / "plan.json"), read(folder / "raw.json"), rows)


def collect(o):
    require(o.batch in (1, 4, 8) and o.batch <= o.clients <= 32 and o.clients <= o.requests <= 512
            and o.requests % o.clients == 0, "invalid batch, concurrency or number of requests")
    require(16 <= o.pages <= 2048 and o.pages >= o.batch * 8
            and 0 <= o.chunk <= 128 and 1 <= o.repeats <= 24 and 2 <= o.limit <= 128, "invalid dimensions")
    folder = o.folder.resolve()
    root = o.assets.resolve(strict=True)
    source, inputs, revision = asset(o.model, root, shutil.disk_usage(root).free, models(DATA / "models.csv"))
    exe = o.exe.resolve(strict=True)
    paths = {str(p): digest(p) for p in [exe, *inputs]}
    folder.mkdir(parents=True, exist_ok=False)
    with socket.socket() as probe:
        probe.bind((HOST, 0))
        port = probe.getsockname()[1]
    env = environment(folder / "cache", "isolated")
    token = secrets.token_hex(24)
    env.update(TKM_API_KEY=token, TKM_BENCH_TRACE="1")
    context = 512
    argv = [str(exe), "--model-dir", str(source), "--host", HOST, "--port", str(port),
            "--model-id", "local", "--paged-kv", "--kv-quant", "int8", "--quant", o.quant,
            "--max-seq", str(context), "--max-batch", str(o.batch), "--kv-blocks", str(o.pages),
            "--prefill-chunk", str(o.chunk), "--max-requests", str(o.requests + 3)]
    jobs = [dict(index=i, limit=o.limit, stream=o.stream, prompt=prompt(i, o.repeats, o.shared))
            for i in range(o.requests)]
    plan = dict(schema=1, argv=argv, assets=paths, revision=revision, model=o.model, context=context,
                jobs=jobs, clients=o.clients, batch=o.batch, shared=o.shared, pages=o.pages,
                chunk=o.chunk, connection="new", quant=o.quant, stream=o.stream)
    write(folder / "plan.json", plan)
    record = dict(exit_code=None, start_utc_ns=time.time_ns(), plan=digest(folder / "plan.json"))
    raw = {}
    client = Client(port, token)
    proc = None
    try:
        with (folder / "stdout.log").open("xb") as out, (folder / "stderr.log").open("xb") as err:
            start = time.perf_counter()
            proc = subprocess.Popen(argv, cwd=folder, env=env, stdout=out, stderr=err)
            try:
                while True:
                    require(proc.poll() is None and time.perf_counter() - start < 300,
                            "server exited or timed out during startup")
                    try:
                        client.get("/readyz")
                        break
                    except (OSError, ValueError, http.client.HTTPException):
                        time.sleep(.1)
                raw["ready_seconds"] = time.perf_counter() - start
                raw["warmup"] = client.post(dict(index=-1, limit=6, prompt=prompt(-1, 1, False)))
                require("error" not in raw["warmup"], "warmup request failed")
                raw["cancel"] = client.post(dict(index=-2, limit=96, prompt=prompt(-2, 4, False)), True)
                require("error" not in raw["cancel"], "SSE cancellation control failed")
                raw["before"] = client.drain(2)
                raw.update(measure(client, jobs, o.clients))
                raw["after"] = client.drain(o.requests + 2)
                raw["shutdown"] = client.post(dict(index=-3, limit=4, prompt=prompt(-3, 1, False)))
                record["exit_code"] = proc.wait(timeout=30)
            finally:
                if proc.poll() is None:
                    proc.terminate()
                    try:
                        proc.wait(timeout=5)
                    except subprocess.TimeoutExpired:
                        proc.kill()
                        proc.wait(timeout=5)
        require(record["exit_code"] == 0, "server did not exit normally")
        require(all(digest(p) == h for p, h in paths.items()), "input or executable changed")
    except Exception as exc:
        record["error"] = str(exc)
        raise
    finally:
        record["end_utc_ns"] = time.time_ns()
        write(folder / "raw.json", raw)
        for name in ("stdout.log", "stderr.log", "plan.json", "raw.json"):
            if (folder / name).is_file():
                record[name] = digest(folder / name)
        write(folder / "process.json", record)
    result = replay(folder)
    write(folder / "result.json", result)
    return result


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("folder", type=Path)
    ap.add_argument("--exe", type=Path)
    ap.add_argument("--assets", type=Path)
    ap.add_argument("--model", default="HuggingFaceTB/SmolLM2-135M")
    ap.add_argument("--quant", choices=("fp16", "w8a16", "w4a16"), default="w8a16")
    ap.add_argument("--shared", action="store_true")
    ap.add_argument("--stream", action="store_true", help="measure first and last visible SSE content")
    for key, value in dict(batch=4, clients=4, requests=24, pages=256,
                           chunk=64, repeats=4, limit=32).items():
        ap.add_argument("--" + key, type=int, default=value)
    args = ap.parse_args()
    if args.exe and not args.assets:
        ap.error("--assets is required")
    result = collect(args) if args.exe else replay(args.folder)
    print(json.dumps(result, allow_nan=False))


if __name__ == "__main__":
    main()
