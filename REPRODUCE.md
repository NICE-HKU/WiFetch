# Reproducing the WiFetch experiments

Run commands from the repository root. The application has four offered loads (0.6, 1.2, 2.0, 2.5) and two task-memory pools (256 MB and 8 GB, decimal). DCA is the fraction of all arrivals answered correctly before their deadline. WTU uses the same denominator and weights each timely correct answer by its task priority.

## Recorded outcomes

```bash
python -m pip install -r requirements.txt
python -m experiments.aggregate
python -m experiments.tables
python site/build_data.py
```

`site/build_data.py` groups runs by platform, budget, load and scheduler. It reconstructs the ten [Fig. 19 timelines](docs/data/wifi-timeline.csv) from recorded grants and answers. The live WTU comparison gives equal weight to each of the eight setting means on a platform. [Application seeds](docs/data/application-runs.csv) · [Platform means](docs/data/mean-utility.csv)

The same command runs the [three-request simulation](site/decisions.py) for the [interactive scheduler](https://nice-hku.github.io/WiFetch/#scheduler). The 24 schedules vary input dependencies, link rate, answer deadline and memory using the deployed index-only policy. They are stored separately in `docs/data/decisions.js`.

`experiments.aggregate` groups the recorded Fig. 8 observations and computes Tables II and III. `experiments.tables` prints the three manuscript tables. [Task and trial records](experiments/records/)

The [figures and data page](https://nice-hku.github.io/WiFetch/data.html) displays the original manuscript figures. The independent plotting entry point writes to `runs/figures/` and accepts a different output directory with `--out`.

```bash
python -m experiments.plot
```

## Figure and table index

| Paper item | Measurement or design | Data and reproduction |
| --- | --- | --- |
| Figs. 1–5 | Progressive access, system model, receive slots, scheduling and remote writes | [Original illustrations](https://nice-hku.github.io/WiFetch/data.html#system-design) · [Online policy](sim/wrsim/wifetch.py) · [Write protocol](transport/t1/) · [Interactive walkthrough](https://nice-hku.github.io/WiFetch/#scheduler) |
| Fig. 6 | Application WTU and DCA at both memory budgets | [Per-seed outcomes](docs/data/application-runs.csv) · `python -m experiments.application --memory 256 --load 1.2 --seed 0` |
| Fig. 7 | On-time completion by task class at load 2.0, 256 MB | [Per-seed class outcomes](docs/data/application-classes.csv) · `python site/build_data.py` |
| Fig. 8 | Held-out questions, admission estimates, utility noise and channel observation age | [Experiment settings and commands](#figure-8) · [Held-out WTU](docs/data/heldout-means.csv) · [Admission bins](docs/data/admission-bins.csv) · [Sensitivity](docs/data/sensitivity.csv) |
| Fig. 9 | Accuracy by view count and camera subset | [View-count accuracy](docs/data/view-accuracy.csv) · [Comparison questions](docs/data/comparison-views.csv) · [Model measurements](e0/README.md) |
| Fig. 10 | Heterogeneous link rates and joint task membership | [Rates](docs/data/link-rates.csv) · [Membership](docs/data/task-membership.csv) · `python -m sim.experiments.e1` and `python -m sim.experiments.e2` |
| Fig. 11 | Progressive latency and stage deadlines | [Overlap](docs/data/progressive-latency.csv) · [Feasible instances](docs/data/stage-deadlines.csv) · `python -m sim.experiments.e3` |
| Fig. 12 | Three continuation rules at loads 0.6 and 2.0 | [Stopping records](docs/data/stopping-runs.csv) · `python -m experiments.stopping --load 2.0 --seed 0` |
| Fig. 13 | Common view information, selective admission and inference speed | [All-real](docs/data/common-information.csv) · [Mixed, 8 GB](docs/data/mixed-workload.csv) · [Mixed, 256 MB and timing](docs/data/selective-admission.csv) · `python -m experiments.scheduling all-real`, `mixed` or `inference-speed` |
| Fig. 14 | Full and index-only scheduling | [CPU latency](docs/data/scheduler-cost.csv) · [WTU](docs/data/index-admission.csv) · `python -m experiments.measure_cpu` and `python -m experiments.scheduling index --load 2.0` |
| Fig. 15 | Controlled uplink and matched simulation | [Trial timings](docs/data/controlled-timing.csv) · [Controlled experiment](transport/README.md) · `python -m experiments.matched --memory 256 --load 2.0 --seed 0` |
| Fig. 16 | Response and receiver CPU cost on common grants | [Measured costs](docs/data/grant-replay.csv) · [Replay commands](transport/README.md#common-grant-replay) |
| Fig. 17 | Physical deployment and device locations | [Original testbed figure](docs/figures/fig_testbed.pdf) |
| Fig. 18 | Application WTU on shared Wi-Fi | [Run scores](docs/data/application-runs.csv) · [Class outcomes](docs/data/wireless-classes.csv) · [Deployment](ota/README.md) |
| Fig. 19 | Link rates, cumulative distinct payload and timely answer utility | [Wi-Fi replay](https://nice-hku.github.io/WiFetch/#demo) · [PHY schedule](docs/data/wifi-phy.csv) · [Grant and task events](ota/recordings/trace/) · [Timeline](docs/data/wifi-timeline.csv) |
| Table I | Online and priced policies relative to the offline optimum | [Ratios](docs/data/offline-optimum.csv) · `python -m experiments.exact_reference --seeds 100 --workers 4` |
| Table II | Reserving GPU time for ready answers | [GPU results](docs/data/gpu-reservation.csv) · `python -m experiments.scheduling gpu --load 1.2` |
| Table III | Component ablations at loads 1.2 and 2.0 | [Paired differences](docs/data/ablation.csv) · `python -m experiments.scheduling ablation --load 2.0` |

## Figure 8

All four panels use 256 MB of task memory, Qwen3-VL-8B timings and the five schedulers from Fig. 6. Each configuration uses seeds 0–79 with 40 arrivals per seed. The error bars show two-sided 95% Student t intervals for mean WTU across seeds.

### Held-out comparison questions (a)

Fit view utilities once on the 71 comparison questions in the training and validation sets. Draw comparison tasks only from the 12 test questions. Camera-specific tasks still use the same 601 test questions. WTU covers **all arrivals**, including the camera-specific tasks.

```bash
python -m experiments.scheduling held-out --load 2.0 --seed 0
```

Use loads 1.2, 2.0 and 2.5. [Task rewards](experiments/records/heldout.csv.gz) · [Per-seed WTU and DCA](docs/data/heldout-runs.csv) · [WTU and intervals](docs/data/heldout-means.csv)

### Admission estimates and sensitivity (b–d)

The following command runs both sweeps for one seed of the Fig. 6(a) application workload at load 2.0. Each comparison question uses estimates from the other 82 questions. The two sweeps share the same unperturbed run.

```bash
python -m experiments.scheduling sensitivity --seed 0 --out runs/sensitivity-0.json
```

- **(b) Admission estimates.** Compare WiFetch predictions at admission with outcomes in the unperturbed run. Timely utility counts admission events before task weighting. Commit rates count writes. The kept series excludes writes that WiFetch later revokes. The plot shows bins with at least 20 samples. [Samples](docs/data/admission-samples.csv) · [Bin means](docs/data/admission-bins.csv)
- **(c) Utility noise.** Add zero-mean Gaussian noise with standard deviation 0, 0.05, 0.10, 0.15 or 0.20 to each fitted accuracy estimate, then clip it to [0, 1]. Each seed reuses the same standard normal draw per fitted cell across methods and noise levels. Actual answers stay fixed.
- **(d) Channel observations.** Keep the utility estimates and channel traces fixed. Delay the observations by 0, 48, 100 or 248 ms. [Per-seed results for both sweeps](docs/data/sensitivity-runs.csv) · [WTU and intervals](docs/data/sensitivity.csv)

### Run all 80 seeds

```bash
python -m experiments.figure8 --workers 4 --out runs/figure8
```

This command runs the simulations and writes the task rewards, per-seed scores, admission samples, summary CSVs and four-panel PDF under `runs/figure8/`. To draw the figure directly from the recorded results, use `python -m experiments.aggregate` followed by `python -m experiments.plot`.

## Running the configurations

Application simulations use seeds 0–79. All-real and mixed load sweeps use seeds 0–59. In Fig. 13 the all-real panel uses 8 GB. The mixed panels use 256 MB and 8 GB. The timing comparison uses 256 MB at load 2.0, with 80 paired seeds per timing profile. Select `--memory`, `--load`, `--timing` and `--seed` on the [scheduling driver](experiments/scheduling.py).

The controlled and physical deployments each cover 40 configurations, with five paired 150-second trials per configuration. The matched simulation uses one shared GPU and the measured processing times from the corresponding controlled trial. The three-device replay uses the physical workload at load 1.2, seed 1, including the five-second drain period. Its time series credit each grant’s distinct bytes at the last-byte timestamp and each timely correct answer at its answer timestamp.
