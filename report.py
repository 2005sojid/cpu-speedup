"""Build the tables and the charts from results/ and put the summary in README.md. Usage: python -m report"""
import json

import matplotlib

matplotlib.use("svg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

from common import RESULTS, ROOT

TASKS = {
    "detection": ("Object detection", "YOLOX-s", "mAP", "openvino_int8", ["onnxruntime", "openvino"]),
    "search": ("Document search", "bge-small-en-v1.5", "nDCG@10", "openvino_int8", ["openvino"]),
    "rerank": ("Re-ranking", "ms-marco-MiniLM-L6-v2", "nDCG@10", "openvino_int8", ["openvino"]),
    "speech": ("Speech to text", "Whisper small", "WER", "combined_int8", ["ctranslate2", "ctranslate2_int8"]),
}
NAMES = {
    "pytorch": "PyTorch (before)", "onnxruntime": "ONNX Runtime", "openvino": "OpenVINO",
    "openvino_int8": "OpenVINO INT8", "ctranslate2": "CTranslate2", "ctranslate2_int8": "CTranslate2 INT8",
    "combined_int8": "OpenVINO + CTranslate2, INT8",
}
# The headline speed: (key, unit, higher is better, chart caption)
HEADLINE = {
    "detection": ("fps", "images/s", "One camera frame at a time"),
    "search": ("documents_per_second", "documents/s", "Indexing documents"),
    "rerank": ("queries_per_second", "queries/s", "Ordering 50 found documents"),
    "speech": ("times_faster_than_real_time", "x real time", "Transcribing recordings"),
}


def read(task, variant):
    folder = RESULTS / task
    result = json.loads((folder / f"{variant}.accuracy.json").read_text())
    runs = [json.loads(p.read_text()) for p in sorted(folder.glob(f"{variant}.speed-*.json"))]
    for key in runs[0]:
        result[key] = sum(r[key] for r in runs) / len(runs)
    result["fps"] = result["queries_per_second"] = 1000 / result["median_ms"]
    result["runs"] = [r["median_ms"] for r in runs]
    return result


def number(value):
    return f"{value:,.0f}" if value >= 20 else f"{value:.1f}"


def charts(data, dark):
    surface, ink, soft, axis, grey, blue = (
        ("#191919", "#efefef", "#9c9c9c", "#474747", "#6b6b6b", "#338ced") if dark
        else ("#ffffff", "#191919", "#666666", "#c2c2c2", "#a8a8a8", "#257de0")
    )
    plt.rcParams.update({"font.family": "DejaVu Sans", "svg.fonttype": "path", "svg.hashsalt": "cpu-speedup"})
    figure, axes = plt.subplots(2, 2, figsize=(9.6, 4.9), facecolor=surface)
    for plot, (task, (title, model, _, after, _)) in zip(axes.flat, TASKS.items()):
        key, unit, caption = HEADLINE[task]
        values = [data[task]["pytorch"][key], data[task][after][key]]
        plot.set_facecolor(surface)
        plot.set_xlim(0, 100)
        plot.set_ylim(0, 100)
        plot.axis("off")
        plot.text(0, 92, title, fontsize=13, weight="bold", color=ink)
        plot.text(0, 78, f"{caption}, {unit}", fontsize=9, color=soft)
        for y, value, name, colour in zip((48, 18), values, ("Before", "After"), (grey, blue)):
            width = 62 * value / max(values)
            plot.text(0, y + 7, name, fontsize=10, color=soft, va="center")
            box = FancyBboxPatch((16, y), width, 14, boxstyle="round,pad=0,rounding_size=1", linewidth=0, facecolor=colour, mutation_aspect=2)
            plot.add_patch(box)
            plot.add_patch(plt.Rectangle((16, y), min(2, width), 14, linewidth=0, facecolor=colour))
            plot.text(18 + width, y + 7, number(value), fontsize=11, weight="bold", color=ink, va="center")
        plot.plot([16, 16], [12, 68], color=axis, linewidth=1)
    figure.subplots_adjust(0.03, 0.02, 0.99, 0.98, 0.08, 0.1)
    name = ROOT / "assets" / f"speed-{'dark' if dark else 'light'}.svg"
    figure.savefig(name, facecolor=surface, metadata={"Date": None})
    plt.close(figure)


def summary_table(data):
    lines = ["| Task | Model | Speed before | Speed after | Gain | Quality before | Quality after | Size |", "|---|---|---:|---:|---:|---:|---:|---:|"]
    for task, (title, model, metric, after, _) in TASKS.items():
        a, b, (key, unit, _) = data[task]["pytorch"], data[task][after], HEADLINE[task]
        lines.append(
            f"| {title} | {model} | {number(a[key])} {unit} | {number(b[key])} {unit} | **{b[key] / a[key]:.1f}x** "
            f"| {metric} {a[metric]:.1f} | {b[metric]:.1f} | {a['size_mb']:.0f} → {b['size_mb']:.0f} MB |"
        )
    return "\n".join(lines) + "\n"


def full_tables(data):
    lines = ["# All results", "", "Before is the original model in PyTorch. Median and 95th percentile: time of one request.", "For document search the request is one query, and documents/s is the indexing speed."]
    for task, (title, model, metric, after, middle) in TASKS.items():
        key, unit, _ = HEADLINE[task]
        lines += ["", f"## {title}: {model}", "", f"| Version | {unit} | Median, ms | 95th percentile, ms | {metric} | Size, MB |", "|---|---:|---:|---:|---:|---:|"]
        for variant in ["pytorch", *middle, after]:
            r = data[task][variant]
            lines.append(f"| {NAMES[variant]} | {number(r[key])} | {number(r['median_ms'])} | {number(r['p95_ms'])} | {r[metric]:.2f} | {r['size_mb']:.0f} |")
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    data = {task: {v: read(task, v) for v in ["pytorch", *middle, after]} for task, (_, _, _, after, middle) in TASKS.items()}
    charts(data, dark=False)
    charts(data, dark=True)
    (RESULTS / "tables.md").write_text(full_tables(data), encoding="utf-8", newline="\n")
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    head, rest = readme.split("<!-- summary -->\n")
    tail = rest.split("<!-- /summary -->")[1]
    readme = f"{head}<!-- summary -->\n{summary_table(data)}<!-- /summary -->{tail}"
    (ROOT / "README.md").write_text(readme, encoding="utf-8", newline="\n")
    print(summary_table(data), full_tables(data), sep="\n")
    for task in data:
        print(task, {v: r["runs"] for v, r in data[task].items()})
