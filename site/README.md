# Project page

Open [the homepage](../docs/index.html) directly or serve the release with `python -m http.server 8000 --directory docs`. The site includes its fonts, diagrams, recordings and experimental figures.

The execution model compares batch and progressive inference on the same transfers. The testbed replay reads measured per-device grants, distinct payload and timely answers. Its ten traces correspond to Fig. 18. The [data explorer](../docs/data.html) covers all 19 figures and four tables.

Run `python site/build_data.py` to regenerate the replay and operating-point data from the published observations. Numerical reproduction and hardware commands are in the [reproduction guide](../REPRODUCE.md).
