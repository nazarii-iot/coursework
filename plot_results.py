from pathlib import Path
import json
import sys
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle


def draw_map(folder, cfg, output):
    data = np.genfromtxt(folder / "telemetry.csv", names=True, delimiter=",")
    grid = np.load(folder / "map.npy")
    fig, ax = plt.subplots(figsize=(7.5, 5.8))
    colors = np.where(grid < 0, 0.72, np.where(grid == 100, 0.15, 1))
    ax.imshow(
        colors, extent=(-11, 11, -11, 11), origin="lower", cmap="gray", vmin=0, vmax=1
    )
    for i, path in enumerate(json.loads((folder / "paths.json").read_text())):
        ax.plot(
            *zip(*path),
            lw=0.8,
            alpha=0.55,
            ls="--",
            color="tab:orange",
            label="Опублікований шлях" if i == 0 else None,
        )
    ax.plot(data["x"], data["y"], color="tab:blue", lw=1.6, label="Одометрія")
    scenario = json.loads((folder / "result.json").read_text())["scenario"]
    blocks = []
    if scenario in ("static", "combined"):
        blocks.append((cfg["obstacle"], 0.6, "royalblue", "До зльоту"))
    if (folder / "placement.json").exists():
        block = json.loads((folder / "placement.json").read_text())
        blocks.append((block["center"], block["width"], "firebrick", "Під час польоту"))
    for center, width, color, label in blocks:
        x, y = center
        ax.add_patch(
            Rectangle(
                (x - width / 2, y - width / 2),
                width,
                width,
                facecolor=color,
                label=label,
            )
        )
    ax.scatter(*cfg["start"], marker="s", color="darkgreen", s=24, label="Старт (0; 0)")
    for i, (x, y) in enumerate(cfg["offsets"], 1):
        x, y = cfg["start"][0] - x, cfg["start"][1] - y
        ax.scatter(x, y, color="black", s=14)
        label_offset = (-14, -9) if i in (1, 2) else (4, 4)
        ax.annotate(f"P{i}", (x, y), xytext=label_offset, textcoords="offset points")
    ax.set(
        xlim=(-10.5, 10.5),
        ylim=(-10.5, 10.5),
        xlabel="x, м",
        ylabel="y, м",
        title="Iris Maze. Карта LiDAR і траєкторія в зоні польоту",
    )
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(output / "map.png", dpi=160)
    plt.close(fig)


def compare_smoothing(rows, output):
    series = ["T5-off", "T5-once", "T3"]
    labels = ["Вимкнене", "Один прохід", "До стабілізації"]
    fig, axes = plt.subplots(1, 2, figsize=(8, 3.5))
    for ax, field, title in zip(
        axes,
        ["duration_s", "actual_m"],
        ["Тривалість місії, с", "Пройдена відстань, м"],
    ):
        bars = ax.bar(
            labels,
            [rows[k][field] for k in series],
            color=["#688494", "#488983", "#315e79"],
        )
        ax.bar_label(bars, fmt="%.2f")
        ax.set_ylim(0, max(b.get_height() for b in bars) * 1.18)
        ax.set_title(title)
        ax.tick_params(axis="x", labelsize=8)
    fig.tight_layout()
    fig.savefig(output / "comparison.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    if len(sys.argv) == 2:
        folder = Path(sys.argv[1])
        draw_map(folder, json.loads((folder / "config.json").read_text()), folder)
        sys.exit(0)
    results = Path("results")
    rows = {
        key: json.loads((results / key / "result.json").read_text())
        for key in ("T5-off", "T5-once", "T3")
    }
    config = json.loads(Path("config/mission.json").read_text())
    for folder in sorted(results.iterdir()):
        if (folder / "result.json").is_file() and folder.name != "T1":
            draw_map(folder, config, folder)
    compare_smoothing(rows, results)
