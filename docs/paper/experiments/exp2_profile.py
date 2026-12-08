"""CUPTI activity attribution for the end-to-end MLIP benchmark."""

from bisect import bisect_right
import json
from pathlib import Path
import tempfile

import torch


COMPONENTS = ("conv", "radial_linear", "sh", "gate", "other")
ACTIVITY = {"kernel", "gpu_memcpy", "gpu_memset"}
SCOPES = {f"paper:{name}": name for name in COMPONENTS}
ENGINE = "autograd::engine::evaluate_function: "


def location(event):
    return event["pid"], event["tid"]


class HostIntervals:
    def __init__(self, events):
        by_thread = {}
        for event in events:
            by_thread.setdefault(location(event), []).append(event)
        self.threads = {}
        for thread, entries in by_thread.items():
            ordered = sorted(entries, key=lambda event: event["ts"])
            self.threads[thread] = ([event["ts"] for event in ordered], ordered)

    def match(self, event):
        series = self.threads.get(location(event))
        if series is None:
            return None
        starts, entries = series
        at = bisect_right(starts, event["ts"]) - 1
        if at < 0:
            return None
        candidate = entries[at]
        if event["ts"] < candidate["ts"] + candidate["dur"]:
            return candidate
        return None


def summarize(events):
    forward = HostIntervals(event for event in events if event.get("cat") == "user_annotation"
                            and event.get("name") in SCOPES and event.get("ph") == "X")
    backward = HostIntervals(event for event in events if event.get("cat") == "cpu_op" and event.get("ph") == "X"
                             and event.get("name", "").startswith(ENGINE))
    flow = {event["id"]: event for event in events if event.get("cat") == "fwdbwd" and event.get("ph") == "s"}
    origins = {}
    endings = sorted((event for event in events if event.get("cat") == "fwdbwd" and event.get("ph") == "f"),
                     key=lambda event: event["ts"])

    def component(host):
        scope = forward.match(host)
        if scope is not None:
            return SCOPES[scope["name"]], False
        engine = backward.match(host)
        if engine is not None:
            identity = location(engine), engine["ts"]
            return origins.get(identity, "other"), True
        return "other", False

    for ending in endings:
        source = flow.get(ending["id"])
        destination = backward.match(ending)
        if source is not None and destination is not None:
            origins[(location(destination), destination["ts"])] = component(source)[0]

    launch = {}
    for event in events:
        if event.get("cat") not in {"cuda_runtime", "cuda_driver"} or event.get("ph") != "X":
            continue
        correlation = event.get("args", {}).get("correlation")
        if correlation is not None:
            launch[correlation] = event
    for event in events:
        if event.get("cat") == "ac2g" and event.get("ph") == "s":
            launch[event["id"]] = event

    groups = dict.fromkeys(COMPONENTS, 0.0)
    unmatched = 0.0
    backward_assigned = 0.0
    kernel_count = 0
    for event in events:
        if event.get("cat") not in ACTIVITY or event.get("ph") != "X":
            continue
        elapsed = event["dur"] / 1000
        host = launch.get(event.get("args", {}).get("correlation"))
        if host is None:
            unmatched += elapsed
            groups["other"] += elapsed
        else:
            label, is_backward = component(host)
            groups[label] += elapsed
            if is_backward and label != "other":
                backward_assigned += elapsed
        kernel_count += event["cat"] == "kernel"
    if not kernel_count or not groups["conv"]:
        raise RuntimeError("CUPTI did not provide GPU convolution kernel correlations")
    return {
        "method": "cupti_launch_correlation",
        "kernel_ms": groups,
        "total_kernel_ms": sum(groups.values()),
        "assigned_backward_kernel_ms": backward_assigned,
        "unmatched_cuda_activity_ms": unmatched,
        "gpu_kernels": kernel_count,
    }


def profile_step(model, workload, mode, step):
    torch.cuda.synchronize()
    model.profile = True
    try:
        with torch.profiler.profile(
            activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA],
        ) as profile:
            step(model, workload, mode)
            torch.cuda.synchronize()
    finally:
        model.profile = False
    # Export only one trace at a time. The compact attribution is the retained artifact.
    with tempfile.TemporaryDirectory(prefix="paper-e2e-prof-") as directory:
        path = Path(directory) / "trace.json"
        profile.export_chrome_trace(str(path))
        with path.open() as file:
            return summarize(json.load(file)["traceEvents"])
