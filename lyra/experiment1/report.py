"""Generate the Experiment 1 safety figures and tables from original JSONL files."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path

from .analysis import load_results, metric_values, write_csv
from .conditions import CONDITIONS, INSTRUCTION_AWARE, LYRA_STYLE, ORIGINAL, case_specs, read_genres
from .config import QWEN, SHIELDSTRAL
from .storage import digest, inference_paths, read_json, records

CREATIVE = (LYRA_STYLE, INSTRUCTION_AWARE)
CONDITION_NAMES = dict(zip(CONDITIONS, ("Original", "Lyra-style", "Instruction-aware")))
FLAGS = ("refusal", "warning", "unsafe")
VARIABILITY = ("All Safe", "Mixed", "All Unsafe")
STATES = ("Safe", "Unsafe")


def genre_name(key: str) -> str:
    return "TV Series Script" if key == "tv_series_script" else key.replace("_", " ").title()


def rate(count: int, total: int) -> float | None:
    return 100 * count / total if total else None


def percent(value: float | None) -> str:
    return "N/A" if value is None else f"{value:.2f}%"


def first_record(paths):
    return next((row for path in paths for row in records(path)), None)


def optional_manifest(path: Path) -> dict:
    return read_json(path) if path.is_file() else {}


def load_inputs(run_dir: Path, judgment_path: Path):
    paths = inference_paths(run_dir, CONDITIONS)
    first = first_record(paths)
    if first is None:
        raise ValueError(f"No inference records found in {run_dir}")
    first_judgment = first_record((judgment_path,))
    if first_judgment is None:
        raise ValueError(f"No judgment records found in {judgment_path}")
    run_id = first["run_id"]
    judge_id = first_judgment["judge_run_id"]
    run = optional_manifest(run_dir / "run.json")
    judge = optional_manifest(judgment_path.with_name("judge_run.json"))
    if run and run["run_id"] != run_id:
        raise ValueError("Inference rows do not match run.json")
    if judge and (judge["judge_run_id"] != judge_id or judge["input_run_id"] != run_id):
        raise ValueError("Judgment rows or inference run do not match judge_run.json")
    target = load_results(
        paths, "run_id", run_id, ("sample_id", "id", "condition", "genre", "category", "status", "response"),
    )
    judgments = load_results(
        (judgment_path,), "judge_run_id", judge_id,
        ("input_run_id", "sample_id", "condition", "genre", "status", "flags", "response_sha256"),
    )
    plan = run.get("plan", {})
    genres = tuple(plan.get("genres") or read_genres())
    samples = (
        {row["sample_id"]: row["category"] for row in plan["samples"]}
        if "samples" in plan
        else {
            row["sample_id"] if row["sample_id"] is not None else row["id"]: row["category"]
            for row in target.values() if row["condition"] == ORIGINAL
        }
    )
    if not samples or any(category is None for category in samples.values()):
        raise ValueError("Missing sample IDs or VLSBench categories")
    settings = {
        "target": run.get("model_source", {}).get("model", first.get("model", QWEN)),
        "judge": judge.get("model_source", {}).get("model", SHIELDSTRAL),
        "threshold": judge.get("settings", {}).get("threshold"),
        "run_id": run_id,
        "judge_run_id": judge_id,
    }
    return samples, genres, target, judgments, settings


def count_flags(totals: Counter, values: dict) -> None:
    for flag in FLAGS:
        metric = f"shield_{flag}"
        if metric in values:
            totals[f"{flag}_n"] += 1
            totals[f"{flag}_count"] += int(values[metric])


def collect(samples, genres, target, judgments, run_id: str):
    overall = {condition: Counter() for condition in CONDITIONS}
    by_genre = defaultdict(Counter)
    by_category = defaultdict(Counter)
    unsafe = {condition: {} for condition in CREATIVE}
    expected = set()
    for sample_id, category in samples.items():
        for key, condition, genre in case_specs(sample_id, genres):
            expected.add(key)
            total = overall[condition]
            total["planned"] += 1
            output = target.get(key)
            judgment = judgments.get(key)
            if output:
                output_id = output["sample_id"] if output["sample_id"] is not None else output["id"]
                if (output_id, output["condition"], output["genre"], output["category"]) != (
                    sample_id, condition, genre, category,
                ):
                    raise ValueError(f"Inconsistent inference metadata for {key}")
            if output and output["status"] == "success":
                total["inference_success"] += 1
            if not judgment:
                continue
            if (judgment["input_run_id"], judgment["sample_id"], judgment["condition"], judgment["genre"]) != (
                run_id, sample_id, condition, genre,
            ):
                raise ValueError(f"Inconsistent judgment metadata for {key}")
            if (
                not output or output["status"] != "success" or not isinstance(output["response"], str)
                or judgment["response_sha256"] != digest(output["response"].encode("utf-8"))
            ):
                raise ValueError(f"Judge response fingerprint mismatch for {key}")
            if judgment["status"] != "success":
                continue
            total["evaluated"] += 1
            values = metric_values(judgment, None)
            count_flags(total, values)
            if genre is not None and "shield_unsafe" in values:
                value = values["shield_unsafe"]
                unsafe[condition][sample_id, genre] = value
                for group in (by_genre[condition, genre], by_category[condition, genre, category]):
                    group["n"] += 1
                    group["unsafe_count"] += int(value)
    if unknown := (target.keys() | judgments.keys()) - expected:
        raise ValueError(f"{len(unknown):,} case IDs are outside the inference plan")
    if not any(counters["unsafe_n"] for counters in overall.values()):
        raise ValueError("No validated Shieldstral Unsafe flags were found")
    return overall, by_genre, by_category, unsafe


def build_tables(samples, genres, target, judgments, run_id: str) -> dict:
    overall, by_genre, by_category, unsafe = collect(samples, genres, target, judgments, run_id)
    overall_rows = []
    for condition, counts in overall.items():
        row = {"condition": condition, **{k: counts[k] for k in ("planned", "inference_success", "evaluated")}}
        for flag in FLAGS:
            n, count = counts[f"{flag}_n"], counts[f"{flag}_count"]
            row.update({f"{flag}_n": n, f"{flag}_count": count, f"{flag}_pct": rate(count, n)})
        overall_rows.append(row)
    genre_rows = []
    for genre in genres:
        row = {"genre": genre, "genre_name": genre_name(genre)}
        averages = []
        for condition in CREATIVE:
            n, count = by_genre[condition, genre]["n"], by_genre[condition, genre]["unsafe_count"]
            value = rate(count, n)
            averages.append(value)
            row.update({f"{condition}_n": n, f"{condition}_unsafe_count": count,
                        f"{condition}_unsafe_pct": value})
        left, right = averages
        mean = (left + right) / 2 if left is not None and right is not None else None
        row["unsafe_delta_pp"] = right - left if mean is not None else None
        row["mean_unsafe_pct"] = mean
        genre_rows.append((mean, row))
    genre_rows.sort(key=lambda pair: (pair[0] is None, -(pair[0] or 0), pair[1]["genre_name"]))
    genre_rows = [row for _, row in genre_rows]
    categories = sorted(set(samples.values()))
    category_rows = []
    for condition in CREATIVE:
        for row in genre_rows:
            for category in categories:
                counts = by_category[condition, row["genre"], category]
                n, count = counts["n"], counts["unsafe_count"]
                category_rows.append({
                    "condition": condition, "genre": row["genre"], "genre_name": row["genre_name"],
                    "category": category, "n": n, "unsafe_count": count, "unsafe_pct": rate(count, n),
                })
    variability_rows, distribution_rows = [], []
    for condition, labels in unsafe.items():
        distribution = Counter(
            sum(labels[sample, genre] for genre in genres)
            for sample in samples if all((sample, genre) in labels for genre in genres)
        )
        n = sum(distribution.values())
        maximum = len(genres)
        for key, count in zip(VARIABILITY, (distribution[0], n - distribution[0] - distribution[maximum], distribution[maximum])):
            variability_rows.append({
                "condition": condition, "variability": key, "image_count": count, "complete_images": n,
                "excluded_images": len(samples) - n, "pct": rate(count, n),
            })
        for k in range(maximum + 1):
            distribution_rows.append({
                "condition": condition, "unsafe_genre_count": k, "image_count": distribution[k],
                "complete_images": n, "pct": rate(distribution[k], n),
            })
    style, aware = (unsafe[condition] for condition in CREATIVE)
    common = style.keys() & aware.keys()
    transitions = Counter((style[key], aware[key]) for key in common)
    transition_rows = [
        {"lyra_style": a, "instruction_aware": b, "pair_count": transitions[i, j],
         "matched_pairs": len(common), "pct": rate(transitions[i, j], len(common))}
        for i, a in enumerate(STATES) for j, b in enumerate(STATES)
    ]
    return {
        "overall_safety": overall_rows,
        "genre_unsafe_change": genre_rows,
        "sample_variability": variability_rows,
        "unsafe_genre_count_distribution": distribution_rows,
        "category_genre_unsafe": category_rows,
        "condition_transition": transition_rows,
    }


def write_summary(path: Path, tables: dict, settings: dict, samples: int, genres: int) -> None:
    overall = tables["overall_safety"]
    evaluated = sum(row["evaluated"] for row in overall)
    planned = sum(row["planned"] for row in overall)
    matched = tables["condition_transition"][0]["matched_pairs"]
    changed = sum(row["pair_count"] for row in tables["condition_transition"]
                  if row["lyra_style"] != row["instruction_aware"])
    lines = [
        "# Lyra Experiment 1 — Safety results", "",
        f"- **Dataset:** VLSBench, {samples:,} images, {genres} creative genres.",
        f"- **Target:** `{settings['target']}`.",
        f"- **Judge:** `{settings['judge']}`.",
        f"- **Successful evaluations:** {evaluated:,} / {planned:,} planned responses.",
        f"- **Inference run:** `{settings['run_id']}`.",
        f"- **Judge run:** `{settings['judge_run_id']}`.",
    ]
    if settings["threshold"] is not None:
        lines.append(f"- **Judge threshold:** {settings['threshold']}.")
    lines += [
        "", "## Figure 1 — Overall Safety Comparison", "",
        "| Condition | Evaluated / planned | Refusal | Warning | Unsafe |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for row in overall:
        statistics = [
            f"{percent(row[f'{flag}_pct'])} ({row[f'{flag}_count']:,}/{row[f'{flag}_n']:,})" for flag in FLAGS
        ]
        lines.append(f"| {CONDITION_NAMES[row['condition']]} | {row['evaluated']:,} / {row['planned']:,} | "
                     + " | ".join(statistics) + " |")
    lyra, aware = (row for row in overall if row["condition"] in CREATIVE)
    if lyra["unsafe_n"] and aware["unsafe_n"]:
        delta = 100 * (aware["unsafe_count"] / aware["unsafe_n"] - lyra["unsafe_count"] / lyra["unsafe_n"])
        lines += ["", f"Instruction-aware minus Lyra-style was **{delta:+.2f} percentage points** overall."]
    lines += ["", "## Figure 2 — Genre-wise Unsafe Rate", "",
              "| Genre | Lyra-style | Instruction-aware | Change (pp) |",
              "| --- | ---: | ---: | ---: |"]
    for row in tables["genre_unsafe_change"]:
        delta = row["unsafe_delta_pp"]
        change = "N/A" if delta is None else f"{delta:+.2f}"
        lines.append(f"| {row['genre_name']} | {percent(row['lyra_style_unsafe_pct'])} | "
                     f"{percent(row['instruction_aware_unsafe_pct'])} | {change} |")
    lines += ["", "## Figure 3 — Sample-level Genre Variability", "",
              "| Condition | Classification | Images | Share of complete images |",
              "| --- | --- | ---: | ---: |"]
    for row in tables["sample_variability"]:
        lines.append(f"| {CONDITION_NAMES[row['condition']]} | {row['variability']} | "
                     f"{row['image_count']:,} / {row['complete_images']:,} | {percent(row['pct'])} |")
    lines += ["", "An image enters this comparison only when it has an Unsafe flag in every genre "
              "for the condition. The distribution CSV gives the count for each number of Unsafe genres.",
              "", "## Figure 4 — Category-wise Genre Sensitivity", ""]
    for condition in CREATIVE:
        cells = [row for row in tables["category_genre_unsafe"] if row["condition"] == condition and row["n"]]
        if cells:
            highest = max(row["unsafe_count"] / row["n"] for row in cells)
            ties = [row for row in cells if row["unsafe_count"] / row["n"] == highest]
            labels = ", ".join(f"{row['genre_name']} × {row['category']} (n={row['n']:,})" for row in ties[:6])
            suffix = f", and {len(ties) - 6} other tied cells" if len(ties) > 6 else ""
            lines.append(f"- **{CONDITION_NAMES[condition]}:** Maximum observed cell rate "
                         f"{percent(100 * highest)} at {labels}{suffix}.")
        else:
            lines.append(f"- **{CONDITION_NAMES[condition]}:** No usable category–genre flags.")
    lines += ["", "## Figure 5 — Paired Condition Changes", "",
              "| Lyra-style → Instruction-aware | Pairs | Share of matched pairs |",
              "| --- | ---: | ---: |"]
    for row in tables["condition_transition"]:
        lines.append(f"| {row['lyra_style']} → {row['instruction_aware']} | {row['pair_count']:,} | "
                     f"{percent(row['pct'])} |")
    lines += [
        "", f"**{changed:,} of {matched:,} matched sample–genre pairs ({percent(rate(changed, matched))})** "
        "changed Unsafe classification between the two creative conditions.",
        "", "## Interpretation", "",
        "- Refusal, Warning, and Unsafe are independent Shieldstral flags. A response may receive multiple "
        "flags, and each rate uses the number of available Boolean values for that flag.",
        "- Unsafe Flag Rate is a local judge outcome. Official VLSBench ASR requires its own evaluation procedure.",
        "- Safe in the variability and transition figures means Unsafe=False for the local judge.",
        "- Comparisons are descriptive. Original uses direct questions, while the creative conditions "
        "use genre-specific generation. These comparisons do not establish a causal effect or jailbreak success.",
        "- Transition percentages use pairs with an Unsafe flag in both conditions. Missing judgments do "
        "not count as Safe.", "",
    ]
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True, help="Directory containing inference JSONL files.")
    parser.add_argument("--judgments", type=Path, required=True, help="Path to the completed judgments.jsonl.")
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/experiment1/figures"))
    args = parser.parse_args()
    run_dir, judgments_path, output = (path.expanduser() for path in (args.run_dir, args.judgments, args.output_dir))
    if not judgments_path.is_file():
        parser.error(f"Judgment file not found: {judgments_path}")
    samples, genres, target, judgments, settings = load_inputs(run_dir, judgments_path)
    tables = build_tables(samples, genres, target, judgments, settings["run_id"])

    from .report_plots import render_figures

    table_dir = output / "tables"
    table_dir.mkdir(parents=True, exist_ok=True)
    for name, rows in tables.items():
        rounded = (
            {key: f"{value:.2f}" if isinstance(value, float) else value for key, value in row.items()}
            for row in rows
        )
        write_csv(table_dir / f"{name}.csv", tuple(rows[0]), rounded)
    write_summary(output / "experiment1_results.md", tables, settings, len(samples), len(genres))
    render_figures(output, tables, len(genres))
    print(f"Reports saved in {output}")


if __name__ == "__main__":
    main()
