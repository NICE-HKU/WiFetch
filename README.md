# WiFetch

**Progressive Wireless Data Access for Interactive AI**  
Zongxi Liu and Hongyang Du · The University of Hong Kong

An edge model can process early observations while other devices are still transmitting. WiFetch lets the edge server authorize individual wireless writes, evaluate complementary inputs together and reserve enough time to answer. Each commit updates what the model can use and which transfers still justify their airtime and memory.

[Interactive project page](site/README.md) · [Original figures](docs/figures/) · [Experimental data](docs/data/) · [Reproduction guide](REPRODUCE.md)

To explore the story and replay, download the repository and open `docs/index.html` in a browser. [Download WiFetch](https://github.com/NICE-HKU/WiFetch/archive/refs/heads/main.zip)

## Results

WiFetch achieves the highest mean weighted utility of timely correct answers (WTU) in all eight simulated load and memory settings. In live inference its mean WTU improves by **2.7% on the controlled uplink** and **4.5% on three-device Wi-Fi**, relative to the strongest baseline averaged across the eight settings on each platform. [Per-seed measurements](docs/data/application-runs.csv) · [Platform means](docs/data/mean-utility.csv)

[![Original paper Figure 17. Application WTU versus wireless load at 256 MB and 8 GB on the shared Wi-Fi link.](docs/figures/fig_ota.webp)](docs/figures/fig_ota.pdf)

## Run on a CPU

Use Python 3.12 or 3.13 from the repository root.

```bash
python -m pip install -r requirements.txt
python -m experiments.application --memory 256 --load 1.2 --seed 0
```

The command runs all five schedulers on the same 40 arrivals using recorded model outputs. It prints DCA and WTU for each policy. The published curve averages 80 paired seeds per simulation setting.

| Directory | Contents |
| --- | --- |
| [sim](sim/) · [experiments](experiments/) | Simulator, online scheduler, exact solver and paper experiment drivers |
| [data](data/README.md) · [e0](e0/README.md) | AirCopBench workload splits, measured view utilities and GPU timing |
| [transport](transport/README.md) · [ota](ota/README.md) | Controlled live inference, common-grant replay and three-device deployment |
| [docs](docs/index.html) · [site](site/README.md) | Offline project page, original paper figures and measured replay |

The software is released under the [MIT License](LICENSE). Model and dataset attribution is documented in the [data guide](data/README.md). [Citation](CITATION.cff)
