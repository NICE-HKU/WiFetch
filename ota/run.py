"""Run the paired three-device Wi-Fi deployment with live Qwen inference."""

import argparse
import asyncio
import json
import os
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parent
RECORDINGS = ROOT / "recordings"
sys.path.append(str(ROOT.parent))
METHODS = ("WiFetch", "bundle-SRPT", "Airtime-SRPT", "Smith-ordered bundle-SRPT", "Value-aware SEDF-SAF")
LOADS = (0.6, 1.2, 2.0, 2.5)


async def measure(args):
    from testbed.channel import apply_phy_model
    from testbed.phy import RadioRun, restore_all
    from testbed.remote import deploy, power_save_off
    from testbed.runs import live_run, measure_executor
    from transport.live.workload import build_manifest, task_records
    from testbed.workload import phy_instance
    from transport.common.timing import raise_timer_resolution
    from transport.live.executor import RemoteExecutor

    os.environ["OTA_CALIBRATION"] = str(RECORDINGS / "profile.json")
    profile = json.loads((RECORDINGS / "profile.json").read_text(encoding="utf-8"))
    timing = json.loads((RECORDINGS / "timing.json").read_text(encoding="utf-8"))
    raise_timer_resolution()
    deploy(install=args.install)
    executor = None
    try:
        power_save_off()
        executor = RemoteExecutor()
        warmed = False
        for seed in args.seeds:
            trajectory = json.loads((RECORDINGS / f"trajectories/s{seed}.json").read_text(encoding="utf-8"))
            for load in args.loads:
                for memory in args.memory:
                    condition = f"App{memory}_{round(10 * load):02d}"
                    methods = args.methods if seed % 2 == 0 else reversed(args.methods)
                    for method in methods:
                        folder = args.out / condition / str(seed)
                        folder.mkdir(parents=True, exist_ok=True)
                        inst, cfg = phy_instance(condition, seed, 150, profile, timing)
                        if not warmed:
                            records = task_records(inst)
                            warmup = measure_executor(
                                executor, inst, records, build_manifest(inst, records)
                            )
                            print(
                                f"GPU warm-up: stage {warmup['g'] * 1000:.1f} ms, answer {warmup['h'] * 1000:.1f} ms",
                                flush=True,
                            )
                            warmed = True
                        apply_phy_model(inst, profile, "multi_dynamic")
                        radio = RadioRun(
                            profile, "multi_dynamic", folder / f"{method}-radio.json", trajectory
                        )
                        await live_run(
                            executor,
                            "t1",
                            condition,
                            method,
                            seed,
                            150,
                            folder,
                            timing,
                            instance=(inst, cfg),
                            radio=radio,
                            input_dir=folder,
                        )
    finally:
        if executor is not None:
            executor.close()
        restore_all()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--memory", type=int, nargs="+", choices=(256, 8000), default=[256, 8000])
    parser.add_argument("--loads", type=float, nargs="+", choices=LOADS, default=list(LOADS))
    parser.add_argument("--seeds", type=int, nargs="+", choices=range(5), default=list(range(5)))
    parser.add_argument("--methods", nargs="+", choices=METHODS, default=list(METHODS))
    parser.add_argument("--out", type=Path, default=ROOT / "results")
    parser.add_argument(
        "--install", action="store_true", help="install the client environment on the Jetsons"
    )
    asyncio.run(measure(parser.parse_args()))
