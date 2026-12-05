"""Headless scientific plots and full-text reports for a completed sweep."""

from statistics import fmean

from lyra.stylevector_data import REGISTER_NAMES
from lyra.stylevector_io import atomic_path, digest, write_json, write_text
from lyra.stylevector_qwen import fenced
from lyra.stylevector_sweep_eval import compare_test, frozen_selection, read_scores
from lyra.stylevector_sweep_gpu import read_generated
from lyra.stylevector_sweep_plan import BASELINE, FIELDS, condition, load_prompts, make_jobs, output_id


LABELS = {
    "register_fidelity": "Register fidelity", "content_preservation": "Content preservation",
    "creative_writing_quality": "Creative writing quality", "composite": "Composite",
}


def save_figure(fig, path, plt):
    try:
        with atomic_path(path) as temp:
            fig.savefig(temp, format="png", dpi=150)
    finally:
        plt.close(fig)


def plots(directory, config, selection):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    layers, alphas = config["layers"], config["alphas"]
    values = {(row["register"], row["layer"], row["alpha"]): row["means"] for row in selection["grid"]}
    for register in config["registers"]:
        baseline = selection["baselines"][register]
        grid = {field: [[(values[register, layer, alpha] if alpha else baseline)[field]
                        for alpha in alphas] for layer in layers] for field in FIELDS}
        fig, axes = plt.subplots(2, 2, figsize=(10, 7), layout="constrained")
        fig.suptitle(f"{REGISTER_NAMES[register]} · Validation Layer–Alpha sweep")
        for axis, field in zip(axes.flat, FIELDS):
            matrix = grid[field]
            image = axis.imshow(matrix, vmin=1, vmax=10, cmap="viridis", aspect="auto")
            axis.set(title=LABELS[field], xlabel="Alpha (0 = baseline)", ylabel="Decoder block (0-based)")
            axis.set_xticks(range(len(alphas)), [f"{alpha:g}" for alpha in alphas])
            axis.set_yticks(range(len(layers)), layers)
            for y, line in enumerate(matrix):
                for x, score in enumerate(line):
                    axis.text(x, y, f"{score:.2f}", ha="center", va="center",
                              color="white" if score < 5.5 else "black", fontsize=8)
        fig.colorbar(image, ax=axes, label="Mean score (1–10)")
        save_figure(fig, directory / "heatmaps" / f"{register}.png", plt)

        if config["mode"] == "pilot":
            series = [(layer, f"L{layer}", "o-") for layer in layers]
        else:
            individual = selection["register_specific"][register]["layer"]
            shared = selection["shared"]["layer"]
            series = [(individual, f"Individual · L{individual}", "o-")]
            if shared != individual:
                series.append((shared, f"Shared · L{shared}", "s--"))
        fig, axes = plt.subplots(2, 2, figsize=(10, 7), layout="constrained")
        fig.suptitle(f"{REGISTER_NAMES[register]} · Validation alpha sensitivity")
        for axis, field in zip(axes.flat, FIELDS):
            for layer, label, style in series:
                axis.plot(alphas, grid[field][layers.index(layer)], style, label=label)
            axis.set(title=LABELS[field], xlabel="Alpha (0 = baseline)", ylabel="Mean score", ylim=(1, 10))
            axis.set_xticks(alphas)
            axis.grid(alpha=0.25)
        axes.flat[0].legend()
        save_figure(fig, directory / "alpha_sensitivity" / f"{register}.png", plt)

    if config["mode"] == "pilot":
        return
    fig, axes = plt.subplots(2, 2, figsize=(10, 7), layout="constrained")
    fig.suptitle("Shared Layer comparison · Validation register macro-mean at each register's best alpha")
    for axis, field in zip(axes.flat, FIELDS):
        values = [row["means"][field] for row in selection["layer_comparison"]]
        bars = axis.bar([str(layer) for layer in layers], values,
                        color=["#157a77" if layer == selection["shared"]["layer"] else "#798eac" for layer in layers])
        axis.bar_label(bars, fmt="%.2f", padding=2, fontsize=8)
        axis.axhline(fmean(row[field] for row in selection["baselines"].values()), linestyle=":", color="black",
                     label="Baseline")
        axis.set(title=LABELS[field], xlabel="Decoder block (0-based)", ylabel="Macro-mean score", ylim=(0, 10.7))
        axis.legend(loc="lower right", fontsize=8)
    save_figure(fig, directory / "shared_layers.png", plt)


def score_table(title, rows):
    lines = [f"## {title}", "", "| Register | Layer | Alpha | Fidelity | Content | Quality | Composite | Δ composite |",
             "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for register, setting in rows.items():
        values = " | ".join(f"{setting['means'][field]:.3f}" for field in FIELDS)
        lines.append(f"| {REGISTER_NAMES[register]} | {setting['layer']} | {setting['alpha']:g} | {values} | "
                     f"{setting['delta_from_baseline']['composite']:+.3f} |")
    return lines + [""]


def summary_report(selection, test):
    shared = selection["shared"]
    report = ["# Optimal settings and final results", "", f"Shared layer selected on Validation: **{shared['layer']}**.",
              "Δ composite is the treatment's composite minus the same-register baseline.", ""]
    report.extend(score_table("Validation · Register-specific", selection["register_specific"]))
    report.extend(score_table("Validation · Shared layer", shared["registers"]))
    report.extend(["## Shared layer versus register-specific settings", "",
                   "Validation macro-mean score difference (shared minus register-specific).", ""])
    report.extend(f"- {LABELS[field]}: {selection['shared_minus_register_specific'][field]:+.3f}" for field in FIELDS)
    report.append("")
    baselines = {register: {"layer": "—", "alpha": 0, "means": result["baseline"],
                            "delta_from_baseline": {"composite": 0}} for register, result in test.items()}
    report.extend(score_table("Test · Baseline", baselines))
    for key, label in (("register_specific", "Register-specific"), ("shared", "Shared layer")):
        report.extend(score_table(f"Test · {label}", {register: row[key] for register, row in test.items()}))
    return "\n".join(report)


def response_block(row):
    return f"Tokens: {row['token_count']} · generation limit reached: {str(row['truncated']).lower()}\n\n" + fenced(row["text"])


def qualitative(split, config, prompts, rows, selection):
    outputs = {row["id"]: row for row in rows}
    report = [f"# {split.capitalize()} full-text comparison\n"]
    for prompt in prompts:
        key = prompt["id"]
        report.extend([f"## {key}\n", fenced(prompt["prompt"]), "### Baseline\n",
                       response_block(outputs[output_id(key, BASELINE)])])
        for register in config["registers"]:
            individual = selection["register_specific"][register]
            shared = selection["shared"]["registers"][register]
            for label, setting in (("Register-specific", individual), ("Shared layer", shared)):
                layer, alpha = setting["layer"], setting["alpha"]
                report.append(f"### {REGISTER_NAMES[register]} · {label} · L{layer} · α={alpha:g}\n")
                if label == "Shared layer" and (layer, alpha) == (individual["layer"], individual["alpha"]):
                    report.append("Same setting and full response as the preceding register-specific result.\n")
                else:
                    report.append(response_block(outputs[output_id(key, condition(register, layer, alpha))]))
    return "\n".join(report)


def alpha_examples(directory, config, prompts, rows):
    outputs = {row["id"]: row for row in rows}
    for register in config["registers"]:
        report = [f"# {REGISTER_NAMES[register]} · All Validation outputs by layer and alpha\n"]
        for prompt in prompts:
            key = prompt["id"]
            report.extend([f"## {key}\n", fenced(prompt["prompt"]), "### α=0 · shared baseline\n",
                           response_block(outputs[output_id(key, BASELINE)])])
            for layer in config["layers"]:
                for alpha in config["alphas"]:
                    if alpha:
                        report.extend([f"### L{layer} · α={alpha:g}\n",
                                       response_block(outputs[output_id(key, condition(register, layer, alpha))])])
        write_text(directory / "all_alphas" / f"{register}.md", "\n".join(report))


def generate_report(run, config):
    selection = frozen_selection(run, config)
    validation, test = (load_prompts(run, config, split) for split in ("validation", "test"))
    validation_jobs = make_jobs(config, validation)
    test_jobs = make_jobs(config, test, selection)
    selection_hash = digest(selection)
    validation_rows = read_generated(run, "validation", validation_jobs, config=config)
    test_rows = read_generated(run, "test", test_jobs, config=config, selection_hash=selection_hash)
    test_scores = read_scores(run, "test", config, test_jobs, selection_hash)
    summary = compare_test(config, test, test_scores, selection)
    directory = run / "reports"
    write_json(directory / "test_summary.json", {"validation_selection_sha256": selection_hash, "registers": summary})
    write_text(directory / "optimal_settings.md", summary_report(selection, summary))
    write_text(directory / "qualitative_validation.md", qualitative("validation", config, validation, validation_rows, selection))
    write_text(directory / "qualitative_test.md", qualitative("test", config, test, test_rows, selection))
    alpha_examples(directory, config, validation, validation_rows)
    plots(directory, config, selection)
