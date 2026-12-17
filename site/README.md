# WiFetch project page

[Project page](https://nice-hku.github.io/WiFetch/) · [Scheduler simulation](https://nice-hku.github.io/WiFetch/#scheduler) · [Wi-Fi replay](https://nice-hku.github.io/WiFetch/#demo) · [Figures and data](https://nice-hku.github.io/WiFetch/data.html)

## Scheduler simulation

Use **Batch** and **Progressive** to [compare the same transfers and GPU work](https://nice-hku.github.io/WiFetch/#idea). In the [scheduler simulation](https://nice-hku.github.io/WiFetch/#scheduler), follow three requests as they compete for the uplink, memory and one GPU. Select a decision to jump to it, drag the time slider or use the arrow buttons to step through events.

- With both inputs required, set A’s deadline to **0.9 s**. Change the source 2 link from **Steady** to **Slows down**. The receiver revokes the second write and gives the link to B.
- Make A₂ optional, set a **1.2 s** deadline and restore the steady link. Switching from **256 MB** to **8 GB** lets the receiver reserve A₂ while other requests hold memory.

The [three-request workload](decisions.py) uses the [index-only WiFetch scheduler](../transport/live/schedulers.py), measured 8B inference times and calibrated device rates. The page reads [24 precomputed schedules](../docs/data/decisions.js). The **Commit** and **Revoke** controls below the simulation show how the receiver manages a single write.

## Recorded Wi-Fi replay

[Replay the physical testbed](https://nice-hku.github.io/WiFetch/#demo) from [Fig. 19](../docs/figures/fig_timeline.pdf). The ten recordings cover five policies and two memory budgets at load 1.2, seed 1. Select a policy to highlight its curves and see the last second of device activity on the photo or floor plan.

The payload plot counts distinct bytes. The utility plot credits a correct answer at the time it returns if it meets its deadline. Each contribution is weighted by task priority and normalized by all 1,696 arrivals.

[Grant and answer events](../ota/recordings/trace/) · [Per-device activity](../docs/data/wifi-activity.csv) · [Cumulative measurements](../docs/data/wifi-timeline.csv)

## Figures and data

Choose a platform, memory budget and load to [compare the five schedulers](https://nice-hku.github.io/WiFetch/data.html#scores). The [figure and table index](../REPRODUCE.md#figure-and-table-index) links the 19 original figures and three tables to their measurements.

## Offline use

[Download WiFetch](https://github.com/NICE-HKU/WiFetch/archive/refs/heads/main.zip), extract the archive and open **`docs/index.html`** in a browser. The complete page runs offline, including its fonts, interactive diagrams, Wi-Fi recordings and paper figures.

## Rebuild the page data

From the repository root, install the CPU dependencies and regenerate the figure data, paper tables, schedules and replay timelines.

```bash
python -m pip install -r requirements.txt
python -m experiments.aggregate
python site/build_data.py
```

To serve the site locally, run `python -m http.server 8000 --bind 127.0.0.1 --directory docs` and open [localhost:8000](http://127.0.0.1:8000/).
