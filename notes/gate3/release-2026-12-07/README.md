# Gate 3 re-run: the release image, 2026-12-07

Measured: `localhost/docs-bridge:gpu-2769aabb8079` (server) + `docs-bridge-embedder:gpu-2769aabb8079`,
the release with async tools, `rerank.concurrency: 1`, `server.search_timeout_s: 30`,
stateless HTTP. Same host, subject, questions, driver, reference (`../reference.json`)
and run set as `../baseline-2026-12-07.md`, so the two tables compare row by row.
Raw runs: the JSON files in this folder.

Numbers are worst over the 3 repetitions (burst) or the whole run (realistic).

| Run | search p50 / p95 / max (s) | errors / timeouts | /healthz worst (s), failures | list_subjects worst (s) | answers changed | GPU mem peak |
|---|---|---|---|---|---|---|
| burst 1 | 0.52 / 0.52 / 0.52 | 0 / 0 | 0.09, 0 | 0.04 | 0/3 | 4641 MiB |
| burst 5 | 1.54 / 2.45 / 2.45 | 0 / 0 | 0.21, 0 | 0.09 | 0/15 | 4727 MiB |
| burst 10 | 3.02 / 5.09 / 5.09 | 0 / 0 | 0.38, 0 | 0.11 | 0/30 | 4837 MiB |
| burst 20 | 5.34 / 10.09 / 10.09 | 0 / 0 | 0.71 (*), 0 | 0.29 | 0/60 | 5017 MiB |
| burst 30 | 8.13 / 14.31 / 14.70 | 0 / 0 | 1.05 (*), 0 | 0.42 | 2/90 | 5131 MiB |
| realistic 20 (10 min, 840 searches) | 0.86 / 2.28 / 6.95 | 0 / 0 | 0.70 (*), 0 | 0.07 | 11/840 | 5051 MiB |
| realistic 30 (10 min, 1165 searches) | 1.71 / 4.46 / 12.49 | 0 / 0 | 1.03 (*), 0 | 0.10 | 13/1165 | 4947 MiB |

(*) The driver's first poll only, sent while its own event loop opens the N user
sessions; it grows with N (0.71 at 20, 1.05 at 30). Every later poll in every run is
<= 0.05 s. An independent `curl` loop on the host (every 100 ms) during one more
30-user burst: 214 polls, worst 0.055 s, none over 0.2 s, while the driver's first poll
read 1.05 s again. The server answers /healthz promptly throughout.

## Against the pass bars

| Bar | Baseline | Release |
|---|---|---|
| /healthz never > 1 s | FAIL: 6.6 s | pass: server-side worst 0.055 s (driver's first poll 1.05 s, see (*)) |
| /healthz never fails | pass | pass: 0 failures |
| list_subjects < 1 s throughout | FAIL: 15.4 s | pass: worst 0.42 s (burst 30) |
| burst 30: no timeouts, last search < 30 s | pass: 15.45 s | pass: 14.70 s, 0 timeouts |
| realistic 30: p95 < 5 s, no timeouts | FAIL: 6.11 s | pass: 4.46 s, 0 timeouts |
| answers unchanged | rank swap in one question | the same: 0 set changes; tc142-027 ranks 1/2 swap |
| no GPU out-of-memory | pass | pass: peak 5131 MiB of 15 GiB |

## Observations

- Searches still go through the reranker one at a time (`rerank.concurrency: 1`), at
  ~0.5 s each: the last of a 30-user burst lands at 14.7 s, as before. What changed is
  the order they come back in: they finish one by one (burst 30 p50 8.1 s vs 15.4 s),
  and /healthz and list_subjects are served beside the queue instead of behind it.
- Realistic 30 is the bar that decides capacity: p95 4.46 s against 5 s, with 8% more
  searches served in the same 10 minutes (1165 vs 1083; 840 vs 819 at 20 users).
- GPU memory now moves with load (4641 -> 5131 MiB) where the baseline sat flat at
  4371 MiB: more requests are in flight at once (embed and Qdrant run beside the rerank).
- "Answers changed" is the same near-tie as in the baseline (tc142-027, ranks 1 and 2,
  same 5 chunks); 0 set changes in every run.
- Not measured here: pool statelessness (§6.2 item 4, two server containers behind a
  round-robin proxy).
