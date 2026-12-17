<h1 align="center">WiFetch: Progressive Wireless Data Access<br>for Interactive&nbsp;AI</h1>

<p align="center">
  <strong>Zongxi Liu &nbsp;·&nbsp; Hongyang Du</strong><br>
  The University of Hong Kong
</p>
<p align="center">
  <a href="https://nice-hku.github.io/WiFetch/">Project page</a> &nbsp;·&nbsp;
  arXiv (coming soon) &nbsp;·&nbsp;
  <a href="sim/wrsim/wifetch.py">Scheduler code</a> &nbsp;·&nbsp;
  <a href="https://nice-hku.github.io/WiFetch/#demo">Wi-Fi replay</a> &nbsp;·&nbsp;
  <a href="https://nice-hku.github.io/WiFetch/data.html">Figures and data</a> &nbsp;·&nbsp;
  <a href="REPRODUCE.md">Reproduction guide</a>
</p>
<p align="center">
  <a href="#quick-start"><img src="https://img.shields.io/badge/Python-3.12%20%7C%203.13-3776ab?logo=python&amp;logoColor=white" alt="Python 3.12 or 3.13"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-19765e" alt="MIT License"></a>
</p>

**Which observations should an edge model wait for?** Devices send observations over a shared wireless link. The model can process the first arrivals while the rest are in transit. As inference progresses, WiFetch lets the receiver choose which inputs to fetch together, when they must arrive and when to stop fetching and answer.

<p align="center">
  <a href="https://nice-hku.github.io/WiFetch/#scheduler"><img src="site/wifetch.gif" width="720" alt="WiFetch reserves two inputs for A, overlaps the second write with GPU processing of the first input, then releases memory for another request."></a><br>
  <em>Three requests share one uplink and one GPU. The simulation uses the scheduler deployed on the testbed.</em><br>
  <a href="https://nice-hku.github.io/WiFetch/#scheduler">Explore the interactive scheduler</a> &nbsp;·&nbsp; <a href="https://nice-hku.github.io/WiFetch/#protocol">Step through a wireless write</a>
</p>

## Why progressive access?

A short transfer may add little to an answer. Two observations may be useful only together. Even if both arrive before the deadline, the GPU still needs time to process them and generate the response. Under contention, waiting for one more input can also make another request miss its deadline.

WiFetch gives the receiver control over individual writes. It can use the model’s progress and the state of the shared resources to revisit the decision after each input arrives.

## How WiFetch works

1. **Choose inputs together.** The scheduler estimates how much a set of observations can improve the chance of a timely correct answer. It accounts for the airtime and memory the set would occupy.
2. **Work back from the answer deadline.** WiFetch assigns delivery deadlines to individual inputs, leaving time for the remaining GPU work. The GPU can process a committed input as the next write proceeds.
3. **Continue or answer.** As link conditions and task state change, the receiver can extend a grant, cancel an unfinished write or proceed with the inputs it already has.

[![Figure 4. WiFetch scheduling decisions from input selection through transmission.](docs/figures/fig_method.webp)](docs/figures/fig_method.pdf)

[Scheduling algorithm](sim/wrsim/wifetch.py) · [Shared GPU](sim/wrsim/engine.py) · [Receiver-authorized writes](transport/t1/) · [Protocol sequence, Fig. 5](docs/figures/fig_write_sequence.pdf)

## Live inference

We run multi-view question answering with Qwen3-VL-8B on a shared edge GPU. On the [controlled uplink](transport/README.md), twelve logical sources send JPEG images. On the [physical testbed](ota/README.md), a Jetson AGX and two Jetson Nanos share a Wi-Fi channel.

[![Figure 17. The three Jetsons and access point in the HKU testbed, with their positions on the floor plan.](docs/figures/fig_testbed.webp)](docs/figures/fig_testbed.pdf)

The [recorded Wi-Fi replay](https://nice-hku.github.io/WiFetch/#demo) follows five schedulers on the same arrivals and target radio schedule. Compare the bytes each delivers with the value of the answers it returns on time.

## Results

The objective is **weighted timely-correct utility (WTU)**. Each correct answer returned by its deadline contributes its task priority, and we divide the total by all arrivals. Deadline-constrained accuracy (DCA) counts each timely correct answer equally.

WiFetch achieves the highest mean WTU in **all eight simulated settings** across four loads and two memory budgets. Mean DCA rises from 43.5% for the strongest baseline to 45.8% for WiFetch. In live inference, mean WTU improves by **2.7% on the controlled uplink** and **4.5% on three-device Wi-Fi** over the strongest baseline averaged across the eight settings on each platform.

[![Figure 6. WTU and deadline-constrained accuracy across loads at 256 MB and 8 GB.](docs/figures/fig_e2e.webp)](docs/figures/fig_e2e.pdf)

[Held-out questions and estimation errors, Fig. 8](https://nice-hku.github.io/WiFetch/data.html#fig-8) · [Controlled uplink, Fig. 15](docs/figures/fig_live_sim.pdf) · [Wi-Fi, Fig. 18](docs/figures/fig_ota.pdf) · [Per-run results](docs/data/application-runs.csv) · [Platform means](docs/data/mean-utility.csv)

## Quick start

Run the application simulation on a CPU with Python 3.12 or 3.13. The repository includes the measured model outputs and timings.

```bash
git clone https://github.com/NICE-HKU/WiFetch.git
cd WiFetch
python -m pip install -r requirements.txt
python -m experiments.application --memory 256 --load 1.2 --seed 0
```

The command runs all five schedulers on the same 40 arrivals. Figure 6 averages 80 paired seeds per setting.

<details>
<summary>Expected output for seed 0</summary>

```csv
memory_mb,load,method,seed,dca,wtu
256,1.2,WiFetch,0,0.53125,0.68125
256,1.2,Bundle-SRPT,0,0.55625,0.70625
256,1.2,Airtime-SRPT,0,0.53125,0.65625
256,1.2,Smith bundle-SRPT,0,0.53125,0.65625
256,1.2,Value-aware SEDF-SAF,0,0.55625,0.70625
```

</details>

## Reproduce the paper

Explore the [experimental results](https://nice-hku.github.io/WiFetch/#results) or [compare the five schedulers](https://nice-hku.github.io/WiFetch/data.html#scores) by platform, load and memory budget. The [figure and table index](REPRODUCE.md#figure-and-table-index) maps all 19 figures and three tables to their inputs and commands.

| Directory | What to look for |
| --- | --- |
| [sim](sim/) · [experiments](experiments/) | WiFetch, baselines, the offline optimum and experiment drivers |
| [data](data/README.md) · [e0](e0/README.md) | AirCopBench splits, measured view utilities and GPU timings |
| [transport](transport/README.md) · [ota](ota/README.md) | Receiver protocol, controlled live inference and Wi-Fi deployment |
| [docs](docs/) · [site](site/) | Interactive page, [original figures](docs/figures/), [measurements](docs/data/) and replay code |

For offline use, [download the repository](https://github.com/NICE-HKU/WiFetch/archive/refs/heads/main.zip), extract it and open `docs/index.html`.

## Citation

```bibtex
@software{liu2026wifetch,
  author = {Liu, Zongxi and Du, Hongyang},
  title  = {{WiFetch}: Progressive Wireless Data Access for Interactive {AI}},
  year   = {2026},
  url    = {https://github.com/NICE-HKU/WiFetch}
}
```

[GitHub citation metadata](CITATION.cff) · [MIT License](LICENSE) · [Dataset attribution](data/README.md) · [Model sources](e0/models/README.md)
