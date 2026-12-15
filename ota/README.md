# Three-device Wi-Fi deployment

One Jetson AGX and two Jetson Nanos share a 20 MHz Wi-Fi channel. The access point connects by Ethernet to the GPU host in HKU CB806A. Each device independently selects one of five PHY settings for 1–3 seconds. Five paired seeds share task arrivals and target radio schedules across policies. [Device placement](../docs/figures/fig_testbed.pdf) · [Measured utility](../docs/figures/fig_ota.pdf)

Open `docs/index.html` and select **Replay** for the [recorded Wi-Fi experiment](../site/README.md#recorded-wi-fi-replay). The ten grant and task traces cover five schedulers at 256 MB and 8 GB. Rebuild the per-device activity, cumulative payload and WTU with `python site/build_data.py` from the repository root. [Trace events](recordings/trace/) · [Calibrated rates](../docs/data/wifi-phy.csv)

## Live measurements

Use a CUDA host with the Qwen3-VL-8B NF4 model and original AirCopBench images. The Jetson clients run Linux with RTL8822CE transmit-rate and bandwidth controls.

1. Install `ota/requirements-host.txt` on the host. Set `WIFETCH_MODELS` and `WIFETCH_IMAGES` if the [model](../e0/models/README.md) and [image dataset](../data/README.md) are outside their default locations.
2. Copy `ota/config.example.json` to `ota/config.json`. Set the Ethernet host address, Jetson addresses, login names, remote directories and interfaces. The source IDs are 0 for AGX, 1 for Nano 1 and 2 for Nano 2. Supply the local SSH/sudo passwords in `ota/.credentials.json` keyed by `agx`, `nano1` and `nano2`.
3. Run the paired campaign from the repository root. Use `--install` on the first run to prepare the clients.

```bash
python ota/run.py --install --memory 256 --loads 1.2 --seeds 1 --methods WiFetch
python ota/run.py
```

The driver uses the measured [calibration and rate trajectories](recordings/) and the on-device workload calibration in [utility](utility/). It rebuilds the same task stream under both budgets. Actual inference and retransmissions are measured anew. Run outputs are written beneath `ota/results/`.
