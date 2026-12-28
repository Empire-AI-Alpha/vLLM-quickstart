#!/usr/bin/env python3
"""Closed-loop latency/throughput benchmark for a running vLLM OpenAI server.

Standard library only (Python 3.8+), so it runs with the host python3 on the
login node; no container and no GPU needed.

For each concurrency level it sends N streaming /v1/completions requests,
keeping `concurrency` requests in flight, and records per request:
  TTFT  time to first token      (queueing + prefill)
  TPOT  time per output token    (e2e - ttft) / (output_tokens - 1)
  ITL   inter-token latency      gap between consecutive streamed chunks
  E2E   end-to-end latency
and per level: request/s, output tokens/s, total (input+output) tokens/s.

Each prompt starts with a unique random prefix, so prefix caching can't hit.
Output length is fixed with ignore_eos + min_tokens, so every request
produces exactly --output-len tokens.
"""
import argparse
import asyncio
import json
import os
import random
import statistics
import sys
import time

WORDS = ("time year people way day man thing woman life child world school state family "
         "student group country problem hand part place case week company system program "
         "question work government number night point home water room mother area money "
         "story fact month lot right study book eye job word business issue side kind head "
         "house service friend father power hour game line end member law car city community "
         "name president team minute idea kid body information back parent face others level "
         "office door health person art war history party result change morning reason research").split()


# ---------------------------------------------------------------- HTTP -----
class HTTPError(Exception):
    pass


def auth_header():
    """Authorization header line if the server was started with VLLM_API_KEY."""
    key = os.environ.get("VLLM_API_KEY")
    return "Authorization: Bearer %s\r\n" % key if key else ""


async def _read_headers(reader):
    status_line = (await reader.readline()).decode("latin-1").strip()
    parts = status_line.split(" ", 2)
    if len(parts) < 2:
        raise HTTPError("bad status line: %r" % status_line)
    status = int(parts[1])
    headers = {}
    while True:
        line = (await reader.readline()).decode("latin-1")
        if line in ("\r\n", "\n", ""):
            break
        k, _, v = line.partition(":")
        headers[k.strip().lower()] = v.strip()
    return status, headers


async def _iter_body(reader, headers):
    """Yield body bytes as they arrive, handling chunked transfer encoding."""
    if "chunked" in headers.get("transfer-encoding", "").lower():
        while True:
            size_line = await reader.readline()
            if not size_line:
                return
            size = int(size_line.split(b";")[0].strip() or b"0", 16)
            if size == 0:
                await reader.readline()
                return
            data = await reader.readexactly(size)
            await reader.readexactly(2)  # CRLF after chunk
            yield data
    elif "content-length" in headers:
        yield await reader.readexactly(int(headers["content-length"]))
    else:
        while True:
            data = await reader.read(65536)
            if not data:
                return
            yield data


async def http_request(host, port, method, path, payload=None, timeout=600):
    """Non-streaming request; returns (status, parsed JSON or text)."""
    body = json.dumps(payload).encode() if payload is not None else b""
    reader, writer = await asyncio.wait_for(asyncio.open_connection(host, port), 30)
    try:
        writer.write(("%s %s HTTP/1.1\r\nHost: %s:%d\r\nContent-Type: application/json\r\n"
                      "%sContent-Length: %d\r\nConnection: close\r\n\r\n"
                      % (method, path, host, port, auth_header(), len(body))).encode() + body)
        await writer.drain()
        status, headers = await asyncio.wait_for(_read_headers(reader), timeout)
        chunks = []
        async for c in _iter_body(reader, headers):
            chunks.append(c)
        text = b"".join(chunks).decode("utf-8", "replace")
        try:
            return status, json.loads(text)
        except ValueError:
            return status, text
    finally:
        writer.close()


# ------------------------------------------------------------ request ------
async def stream_completion(host, port, payload, timeout):
    """Send one streaming completion; return a per-request result dict."""
    res = {"ok": False, "ttft": None, "e2e": None, "itl": [], "chunks": 0,
           "prompt_tokens": None, "output_tokens": None, "error": None}
    body = json.dumps(payload).encode()
    t0 = time.perf_counter()
    try:
        reader, writer = await asyncio.wait_for(asyncio.open_connection(host, port), 30)
    except Exception as e:  # noqa: BLE001
        res["error"] = "connect: %r" % e
        return res
    try:
        writer.write(("POST /v1/completions HTTP/1.1\r\nHost: %s:%d\r\n"
                      "Content-Type: application/json\r\nAccept: text/event-stream\r\n"
                      "%sContent-Length: %d\r\nConnection: close\r\n\r\n"
                      % (host, port, auth_header(), len(body))).encode() + body)
        await writer.drain()
        status, headers = await asyncio.wait_for(_read_headers(reader), timeout)
        if status != 200:
            err = b""
            async for c in _iter_body(reader, headers):
                err += c
            res["error"] = "HTTP %d: %s" % (status, err[:300].decode("utf-8", "replace"))
            return res

        buf = b""
        last = None
        done = False
        deadline = t0 + timeout
        body_iter = _iter_body(reader, headers).__aiter__()
        while not done:
            remaining = deadline - time.perf_counter()
            if remaining <= 0:
                raise asyncio.TimeoutError()
            try:
                data = await asyncio.wait_for(body_iter.__anext__(), remaining)
            except StopAsyncIteration:
                break
            buf += data
            while b"\n\n" in buf:
                event, buf = buf.split(b"\n\n", 1)
                for line in event.split(b"\n"):
                    line = line.strip()
                    if not line.startswith(b"data:"):
                        continue
                    data_s = line[5:].strip()
                    if data_s == b"[DONE]":
                        done = True
                        break
                    msg = json.loads(data_s)
                    now = time.perf_counter()
                    choices = msg.get("choices") or []
                    if choices and choices[0].get("text"):
                        if last is None:
                            res["ttft"] = now - t0
                        else:
                            res["itl"].append(now - last)
                        last = now
                        res["chunks"] += 1
                    if msg.get("usage"):
                        res["prompt_tokens"] = msg["usage"].get("prompt_tokens")
                        res["output_tokens"] = msg["usage"].get("completion_tokens")
        res["e2e"] = time.perf_counter() - t0
        if res["ttft"] is None:
            res["error"] = "no tokens received"
        else:
            res["ok"] = True
            if res["output_tokens"] is None:  # server didn't send usage
                res["output_tokens"] = res["chunks"]
    except asyncio.TimeoutError:
        res["error"] = "timeout after %ss" % timeout
    except Exception as e:  # noqa: BLE001
        res["error"] = repr(e)
    finally:
        writer.close()
    return res


# ------------------------------------------------------------- stats -------
def pct(values, p):
    if not values:
        return None
    s = sorted(values)
    k = (len(s) - 1) * p / 100.0
    lo, hi = int(k), min(int(k) + 1, len(s) - 1)
    return s[lo] + (s[hi] - s[lo]) * (k - lo)


def summarize_ms(values):
    if not values:
        return {"mean": None, "p50": None, "p90": None, "p99": None, "max": None}
    ms = [v * 1000 for v in values]
    return {"mean": statistics.mean(ms), "p50": pct(ms, 50), "p90": pct(ms, 90),
            "p99": pct(ms, 99), "max": max(ms)}


def make_prompt(rng, n_words):
    # Unique numeric prefix defeats prefix caching across requests
    prefix = "Request %d-%d. " % (rng.randrange(10**9), rng.randrange(10**9))
    return prefix + " ".join(rng.choice(WORDS) for _ in range(n_words))


# -------------------------------------------------------------- main -------
async def run_level(args, host, port, model, concurrency, n_prompts, words, rng):
    sem = asyncio.Semaphore(concurrency)
    payloads = [{
        "model": model, "prompt": make_prompt(rng, words),
        "max_tokens": args.output_len, "min_tokens": args.output_len,
        "ignore_eos": True, "temperature": 0.0, "stream": True,
        "stream_options": {"include_usage": True},
    } for _ in range(n_prompts)]

    async def one(p):
        async with sem:
            return await stream_completion(host, port, p, args.timeout)

    t0 = time.perf_counter()
    results = await asyncio.gather(*(one(p) for p in payloads))
    duration = time.perf_counter() - t0
    return results, duration


def level_summary(concurrency, results, duration):
    ok = [r for r in results if r["ok"]]
    out_tok = sum(r["output_tokens"] or 0 for r in ok)
    in_tok = sum(r["prompt_tokens"] or 0 for r in ok)
    tpot = [(r["e2e"] - r["ttft"]) / (r["output_tokens"] - 1)
            for r in ok if r["output_tokens"] and r["output_tokens"] > 1]
    return {
        "concurrency": concurrency,
        "requests": len(results), "completed": len(ok), "failed": len(results) - len(ok),
        "errors": sorted({r["error"] for r in results if r["error"]})[:5],
        "duration_s": duration,
        "request_throughput_per_s": len(ok) / duration,
        "output_tokens_per_s": out_tok / duration,
        "total_tokens_per_s": (in_tok + out_tok) / duration,
        "mean_prompt_tokens": in_tok / len(ok) if ok else None,
        "mean_output_tokens": out_tok / len(ok) if ok else None,
        "ttft_ms": summarize_ms([r["ttft"] for r in ok]),
        "tpot_ms": summarize_ms(tpot),
        "itl_ms": summarize_ms([x for r in ok for x in r["itl"]]),
        "e2e_ms": summarize_ms([r["e2e"] for r in ok]),
    }


def fmt(v, nd=1):
    return "-" if v is None else ("%.*f" % (nd, v))


def print_table(rows):
    hdr = ("conc", "ok/req", "req/s", "out tok/s", "tot tok/s",
           "TTFT p50", "TTFT p99", "TPOT p50", "TPOT p99", "ITL p50", "ITL p99", "E2E p50", "E2E p99")
    print("  ".join("%9s" % h for h in hdr))
    for r in rows:
        print("  ".join("%9s" % x for x in (
            r["concurrency"], "%d/%d" % (r["completed"], r["requests"]),
            fmt(r["request_throughput_per_s"], 2), fmt(r["output_tokens_per_s"]),
            fmt(r["total_tokens_per_s"]),
            fmt(r["ttft_ms"]["p50"]), fmt(r["ttft_ms"]["p99"]),
            fmt(r["tpot_ms"]["p50"], 2), fmt(r["tpot_ms"]["p99"], 2),
            fmt(r["itl_ms"]["p50"], 2), fmt(r["itl_ms"]["p99"], 2),
            fmt(r["e2e_ms"]["p50"]), fmt(r["e2e_ms"]["p99"]))))
    print("(latencies in ms; tok/s = tokens per second across all requests)")


async def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--endpoint", required=True, help="host:port of the vLLM server")
    ap.add_argument("--model", default=None, help="default: first model from /v1/models")
    ap.add_argument("--input-len", type=int, default=1024, help="target prompt tokens")
    ap.add_argument("--output-len", type=int, default=256, help="output tokens per request")
    ap.add_argument("--concurrency", default="1,4,16,64", help="comma-separated levels")
    ap.add_argument("--prompts-per-level", type=int, default=0,
                    help="requests per level (default: max(16, 4*concurrency))")
    ap.add_argument("--warmup", type=int, default=4, help="warmup requests (not recorded)")
    ap.add_argument("--timeout", type=float, default=600, help="per-request timeout, s")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--label", default="", help="free text saved with the results")
    args = ap.parse_args()

    host, _, port = args.endpoint.rpartition(":")
    port = int(port)
    rng = random.Random(args.seed)
    os.makedirs(args.out_dir, exist_ok=True)

    status, models = await http_request(host, port, "GET", "/v1/models")
    if status != 200:
        sys.exit("GET /v1/models failed: HTTP %s %s" % (status, models))
    model = args.model or models["data"][0]["id"]
    max_len = models["data"][0].get("max_model_len")
    print("endpoint %s  model %s  max_model_len %s" % (args.endpoint, model, max_len))
    if max_len and args.input_len + args.output_len > max_len:
        sys.exit("input_len + output_len exceeds max_model_len")

    # Calibrate words -> tokens with a 1-token request
    calib_words = 500
    status, r = await http_request(host, port, "POST", "/v1/completions", {
        "model": model, "prompt": make_prompt(rng, calib_words), "max_tokens": 1})
    if status != 200:
        sys.exit("calibration request failed: HTTP %s %s" % (status, r))
    tok_per_word = r["usage"]["prompt_tokens"] / float(calib_words)
    fingerprint = r.get("system_fingerprint")
    words = max(1, int(args.input_len / tok_per_word))
    print("calibration: %.2f tokens/word -> %d words for ~%d input tokens; fingerprint %s"
          % (tok_per_word, words, args.input_len, fingerprint))

    if args.warmup:
        print("warmup: %d requests" % args.warmup)
        await run_level(args, host, port, model, args.warmup, args.warmup, words, rng)

    levels = [int(c) for c in args.concurrency.split(",") if c.strip()]
    rows, per_request = [], []
    for c in levels:
        n = args.prompts_per_level or max(16, 4 * c)
        print("concurrency %d: %d requests ..." % (c, n), flush=True)
        results, duration = await run_level(args, host, port, model, c, n, words, rng)
        row = level_summary(c, results, duration)
        rows.append(row)
        for r in results:
            r2 = dict(r, concurrency=c)
            r2["itl_ms_mean"] = statistics.mean(r["itl"]) * 1000 if r["itl"] else None
            del r2["itl"]
            per_request.append(r2)
        if row["failed"]:
            print("  %d failed, e.g. %s" % (row["failed"], row["errors"][:2]))

    print()
    print_table(rows)

    meta = {"endpoint": args.endpoint, "model": model, "max_model_len": max_len,
            "system_fingerprint": fingerprint, "label": args.label,
            "input_len_target": args.input_len, "output_len": args.output_len,
            "tokens_per_word": tok_per_word, "seed": args.seed,
            "started": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
    with open(os.path.join(args.out_dir, "summary.json"), "w") as f:
        json.dump({"meta": meta, "levels": rows}, f, indent=2)
    with open(os.path.join(args.out_dir, "requests.jsonl"), "w") as f:
        for r in per_request:
            f.write(json.dumps(r) + "\n")
    cols = ["concurrency", "completed", "failed", "duration_s", "request_throughput_per_s",
            "output_tokens_per_s", "total_tokens_per_s", "mean_prompt_tokens", "mean_output_tokens"]
    lat = [(m, s) for m in ("ttft_ms", "tpot_ms", "itl_ms", "e2e_ms") for s in ("mean", "p50", "p90", "p99")]
    with open(os.path.join(args.out_dir, "summary.csv"), "w") as f:
        f.write(",".join(cols + ["%s_%s" % (m, s) for m, s in lat]) + "\n")
        for r in rows:
            vals = [r[c] for c in cols] + [r[m][s] for m, s in lat]
            f.write(",".join("" if v is None else str(v) for v in vals) + "\n")
    print("results: %s/{summary.json,summary.csv,requests.jsonl}" % args.out_dir)


if __name__ == "__main__":
    asyncio.run(main())
