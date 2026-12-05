"""Terminal progress for dataset builds and read-only monitoring."""

import sqlite3
import sys
import time
from contextlib import closing, contextmanager

from lyra.stylevector_io import read_json


def count_rows(path):
    try:
        with path.open("rb") as handle:
            return sum(bool(line.strip()) for line in handle)
    except FileNotFoundError:
        return 0


def snapshot(run):
    try:
        config = read_json(run / "metadata.json")["config"]
    except FileNotFoundError:
        raise ValueError(f"Run not found: {run}") from None
    target = config["pairs_per_register"]
    datasets = run / "datasets"
    counts = [count_rows(datasets / f"{register}.jsonl") for register in config["registers"]]
    candidates = sum(count_rows(datasets / f"{register}.candidates.jsonl") for register in config["registers"])
    return {
        "selected": sum(min(n, target) for n in counts), "target": target * len(counts),
        "completed_registers": sum(n >= target for n in counts), "registers": len(counts),
        "positive_candidates": candidates,
    }


def format_progress(status, width=30):
    selected, target = status["selected"], status["target"]
    filled = selected * width // target
    bar = "#" * filled + "-" * (width - filled)
    return (f"[{bar}] {selected:,}/{target:,} ({selected / target:.1%}) | "
            f"{target - selected:,} pairs remaining | "
            f"{status['completed_registers']}/{status['registers']} registers complete | "
            f"{status['positive_candidates']:,} Positive candidates saved")


def completed_api_calls(run):
    path = (run / "api_cache.sqlite3").resolve()
    if not path.is_file():
        return None
    try:
        with closing(sqlite3.connect(f"{path.as_uri()}?mode=ro", uri=True, timeout=0.1)) as db:
            return db.execute("""SELECT count(*) FROM calls
                WHERE instr(metadata, '"status":"completed"') > 0
                AND instr(metadata, '"imported_from":') = 0""").fetchone()[0]
    except sqlite3.OperationalError:
        # The build can be initializing the cache or briefly committing a call.
        return None


class TerminalProgress:
    def __init__(self, run, bar):
        self.run = run
        self.bar = bar

    def phase(self, register, label, done, total):
        remaining = self.bar.total - self.bar.n
        self.bar.set_postfix_str(f"left {remaining:,} | {register}: {label} {done:,}/{total:,}")

    def refresh(self, status=None, *, calls=None):
        status = snapshot(self.run) if status is None else status
        self.bar.n = status["selected"]
        activity = f" | API {calls:,}" if calls is not None else ""
        self.bar.set_postfix_str(
            f"left {status['target'] - status['selected']:,} | "
            f"regs {status['completed_registers']}/{status['registers']} | "
            f"Pos {status['positive_candidates']:,}{activity}"
        )


@contextmanager
def terminal_display(run):
    if not sys.stderr.isatty():
        yield None
        return
    try:
        from tqdm import tqdm
    except ImportError:
        yield None
        return
    status = snapshot(run)
    with tqdm(total=status["target"], initial=status["selected"], desc="Pairs", ascii=True,
              dynamic_ncols=True,
              bar_format="{desc} {percentage:3.0f}%|{bar:10}| {n_fmt}/{total_fmt}{postfix}") as bar:
        display = TerminalProgress(run, bar)
        display.refresh(status)
        yield display


def report(run, *, watch, interval):
    if not watch:
        print(format_progress(snapshot(run)), flush=True)
        return
    previous = None
    calls = None
    try:
        with terminal_display(run) as display:
            while True:
                status = snapshot(run)
                latest_calls = completed_api_calls(run)
                if latest_calls is not None:
                    calls = latest_calls
                if (status, calls) != previous:
                    if display is None:
                        activity = f" | {calls:,} new API requests completed" if calls is not None else ""
                        print(format_progress(status) + activity, flush=True)
                    else:
                        display.refresh(status, calls=calls)
                if status["selected"] == status["target"]:
                    return
                previous = status, calls
                time.sleep(interval)
    except KeyboardInterrupt:
        return
