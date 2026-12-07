# Local API latency benchmark

Run a bounded, synthetic HTTP load probe against a **local** instance of the fraud API:

```bash
make run
# separate shell:
python scripts/latency_benchmark.py --requests 1000 --concurrency 8 --warmup 50
```

The script requires only Python's standard library. It reports throughput, successful response latency (mean, p50, p95, p99, maximum), total requests and failure categories. It exits nonzero on any measured failure. Warmup responses are excluded from measurements; failures during warmup are not reported. The synthetic account identifiers are unique per request, preventing artificial velocity buildup, but they do not exercise realistic repeated-account fraud patterns.

**Safety:** The CLI only accepts loopback HTTP targets; do not direct load at public or production systems. A local deployment may still depend on remote Redis or other services: isolate those dependencies first. No real PaySim records or customer data are transmitted.

**Interpretation:** These are client-observed round-trip times, not server-only inference latencies. Results depend on host CPU, worker count, network stack, request concurrency, loaded model and external state backend. Throughput includes failed requests; latency percentiles include only successes. The script is not a distributed load generator or capacity certification. Compare runs with identical hardware, environment, model, traffic and concurrency. Record the Git commit, Python version and container configuration alongside measurements. No performance claims are made without measured results.

## Inline vs threadpool scoring (`FRE_SCORE_EXECUTION`)

`POST /v1/score` is an `async` endpoint. With in-memory velocity and idempotency stores
(the default), `FRE_SCORE_EXECUTION=auto` scores **inline** on the event loop instead of
hopping to Starlette's worker-thread pool on every request; with a Redis backend it uses the
pool (blocking network clients must never run on the loop), and `inline` + Redis is refused
at startup. Responses are identical in both modes (tested); only where the code runs changes.

One measurement on a shared cloud dev container (Python 3.13, one uvicorn worker, rules-only,
in-memory state, 3000 requests, concurrency 16, warmup 200, two alternating runs each):

| `FRE_SCORE_EXECUTION` | p50 ms | p95 ms | throughput rps |
|---|---|---|---|
| `threadpool` | 7.6–8.0 | 10.5–11.2 | ~1,920–1,960 |
| `inline` | 5.3–5.8 | 6.0–9.6 | ~2,380–2,890 |

Treat this as indicative only (noisy shared host, client on the same machine). The gain
shrinks as per-request engine work grows: with a GBT model and `FRE_EXPLAIN_MODE=all`,
TreeSHAP dominates and inline scoring also keeps the loop busy for those milliseconds, so
`threadpool` can be the better choice there if `/health` latency under load matters.

### Async Redis velocity (`FRE_SCORE_EXECUTION=async`)

With `FRE_VELOCITY_BACKEND=redis`, `auto` uses the worker pool, so every request pays the
thread hop *and* holds a pool slot for the whole Redis round trip; concurrency per process
is capped by the pool's capacity limiter. `async` awaits the round trip on the event loop
instead (`AsyncRedisVelocityStore`, `redis.asyncio`), and runs the CPU part of scoring
inline. With `FRE_IDEMPOTENCY_BACKEND=redis` the idempotency claim and completion are
awaited too (`AsyncRedisIdempotencyStore`), so the request never leaves the loop; that adds
the same two Redis round trips per scored request as the blocking client (a `SET NX` claim
and a `WATCH`/`MULTI` completion) and has not been benchmarked separately yet. Responses and Redis state are identical
to the sync client (tested on fakeredis, and run against a real Redis below). Keep the same
Redis Cluster caveat (orig, dest and sequence keys on one node).

One measurement on a shared cloud dev container (Python 3.13, Redis 7.0 on localhost, one
uvicorn worker, rules-only, Lua velocity mode, in-memory idempotency,
`scripts/latency_benchmark.py` with 3000 requests, warmup 200, two alternating runs each):

| Concurrency | `FRE_SCORE_EXECUTION` | p50 ms | p95 ms | throughput rps |
|---|---|---|---|---|
| 16 | `threadpool` | 19.3–19.7 | 28.1–28.8 | ~790–800 |
| 16 | `async` | 13.4–13.6 | 18.9–19.4 | ~1,120–1,130 |
| 64 | `threadpool` | 77.3–78.5 | 100–103 | ~790–805 |
| 64 | `async` | 57.4 | 66–80 | ~1,080–1,110 |

Indicative only: an earlier warm-up pair on the same host showed the two modes level
(~980 rps each), and Redis on localhost hides network latency. A real network round trip
is where awaiting rather than parking a pool thread should matter more, so benchmark both
modes against your own Redis before switching.

For realistic capacity engineering, add mixed account distributions, burst tests, sustained soak tests, Redis concurrency tests, error budgets, and resource utilisation monitoring. Crucially, v1 uses post-transaction balances and is **not safe for live pre-authorisation decisions**.
