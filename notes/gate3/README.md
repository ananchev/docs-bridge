# notes/gate3

Load test of the docs-bridge search server (plan `notes/multi-user-rollout-plan.md` §6.2).

| File | What |
|---|---|
| `baseline-<date>.md` | Results table against the pass bars, the image measured, observations |
| `burst-<N>-r<rep>.json` | One burst run: N users call `search` at the same instant |
| `realistic-<N>.json` | One realistic run: N users, agent-style loop, 10 min |
| `reference.json` | Single-user top-k of every question (what "answers changed" compares to) |
| `release-<date>/` | The same run set on a later image: its own README (table, bars, observations) and run JSONs |

Each run JSON holds `summary`, every `searches` record (user, question id, start,
latency, ok/error, top-k), `healthz` and `list_subjects` probes, merged `gpu` samples.

## Run

Driver: `tools/eval/load_test.py` (header has all flags). It runs in a throwaway
container of the server image on the stack's docker network, token from the environment
only, and changes nothing deployed (read-only searches).

```bash
# host: GPU sampler (epoch,MiB,util%), one line a second
while true; do echo "$(date +%s.%N),$(nvidia-smi --query-gpu=memory.used,utilization.gpu \
  --format=csv,noheader,nounits | tr -d ' ')" >> $W/gpu.csv; sleep 1; done &

# host: driver
export DOCS_BRIDGE_TOKEN=...   # one of the server's DOCS_BRIDGE_TOKENS
sudo -E docker run --rm -i --network docs-bridge -e DOCS_BRIDGE_TOKEN -v $W:/w \
  --entrypoint python <SERVER_IMAGE> - \
  --url http://docs-bridge:8080 --subject teamcenter-14.2 \
  --questions /w/questions-teamcenter-14.2.yaml --users 30 --mode burst \
  --out /w/burst-30-r1.json --reference /w/reference.json --gpu-log /w/gpu.csv \
  < tools/eval/load_test.py
```

`--mode realistic --duration 600` for the sustained run. The reference is computed on
the first run (idle server) and reused when the file exists.
