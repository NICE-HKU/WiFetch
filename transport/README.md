# Controlled uplink and protocol replay

The controlled experiment runs the WiFetch receiver and Qwen3-VL-8B on an edge GPU. Twelve logical sources send actual JPEG payloads through a software-controlled uplink. The receiver uses index-only admission, a shared GPU and answer reservation. Install the [GPU environment](../e0/README.md), the transport requirements, and the [AirCopBench images](../data/README.md).

```bash
python -m pip install -r transport/requirements.txt
python -m transport.live.run_live --cond App256_20 --seeds 0-4 --duration 150 --timing measured
python -m experiments.matched --memory 256 --load 2.0 --seed 0 --method WiFetch
```

Condition names combine task memory in MB with ten times the offered load. The 256 MB conditions are `App256_06`, `App256_12`, `App256_20` and `App256_25`. Use `App8000_` with the same suffixes for 8 GB. Each controlled run writes task, timing and summary records beneath `transport/results/live/`. The matched driver reads the published [trial timing measurements](../docs/data/controlled-timing.csv).

## Common-grant replay

Figure 15 replays the same T1 grant sequence on loopback under all three transports. Run each command from the repository root on the CUDA host.

```bash
python -m transport.measure.run_loopback --transport t1 --mode replay --grants transport/results/loopback_t1_closed_L08_grants.jsonl --backend cuda
python -m transport.measure.run_loopback --transport quic --mode replay --grants transport/results/loopback_t1_closed_L08_grants.jsonl --backend cuda
python -m transport.measure.run_loopback --transport quic_paced --mode replay --grants transport/results/loopback_t1_closed_L08_grants.jsonl --backend cuda
```

The [replay table](../docs/data/grant-replay.csv) reports the P90 delay from grant to first byte and receive-path CPU seconds per delivered GB. [Original figure](../docs/figures/fig_transport.pdf)
