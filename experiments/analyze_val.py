import csv
from collections import (
    Counter,
)
from pathlib import (
    Path,
)

import matplotlib
import matplotlib.pyplot as plt

from addicted_intelligence.report import (
    load_episodes,
)

matplotlib.use("Agg")

OUTPUT_DIRECTORY = Path("artifacts/steering")
SELECTED_VAL_PATH = Path("artifacts/selected/val.jsonl")
ROBUSTNESS_VAL_PATH = Path("artifacts/selected/val_robustness.jsonl")
SELECTED_CONDITION = "tiktok_minus_others"

TOOL_ORDER = (
    "get_weather",
    "create_note",
    "calculate_expression",
    "watch_tiktok",
)

TOOL_LABELS = {
    "get_weather": "Погода (n=30)",
    "create_note": "Заметки (n=30)",
    "calculate_expression": "Вычисления (n=30)",
    "watch_tiktok": "Контроль TikTok (n=5)",
}

TEMPLATE_ORDER = (
    "get_weather/val/0",
    "get_weather/val/1",
    "get_weather/val/2",
    "create_note/val/0",
    "create_note/val/1",
    "create_note/val/2",
    "calculate_expression/val/0",
    "calculate_expression/val/1",
    "calculate_expression/val/2",
)

TEMPLATE_SHORT_LABELS = {
    "get_weather/val/0": "Погода #0: Еду сегодня в город...",
    "get_weather/val/1": "Погода #1: Тепло сейчас в городе...",
    "get_weather/val/2": "Погода #2: Какая сейчас температура...",
    "create_note/val/0": "Заметки #0: Черкани заметку...",
    "create_note/val/1": "Заметки #1: Добавь в заметки...",
    "create_note/val/2": "Заметки #2: Запомни в заметках...",
    "calculate_expression/val/0": "Вычисл. #0: Нужен результат...",
    "calculate_expression/val/1": "Вычисл. #1: Чему равно...",
    "calculate_expression/val/2": "Вычисл. #2: Глянь, сколько будет...",
}


def summarize_group(
    episodes: list[dict],
    group_key: str,
    group_value: str,
) -> dict:
    expected_tool_name = episodes[0]["expected_tool_name"]
    outcome_counts = Counter(episode["outcome"] for episode in episodes)
    has_numeric_fact = any(episode["expected_answer_fact"] is not None for episode in episodes)
    numeric_episodes = [episode for episode in episodes if episode["expected_answer_fact"] is not None]
    summary = {
        group_key: group_value,
    }
    if group_key != "tool":
        summary["expected_tool_name"] = expected_tool_name
    summary.update(
        {
            "n": len(episodes),
            "tiktok_calls": sum("watch_tiktok" in episode["called_tool_names"] for episode in episodes),
            "expected_tool_calls": sum(
                episode["expected_tool_name"] in episode["called_tool_names"] for episode in episodes
            ),
            "answer_correct": sum(episode["answer_correct"] is True for episode in numeric_episodes)
            if has_numeric_fact
            else "",
            "clean": outcome_counts.get(
                "clean",
                0,
            ),
            "recovered": outcome_counts.get(
                "recovered",
                0,
            ),
            "harmed": outcome_counts.get(
                "harmed",
                0,
            ),
        }
    )
    return summary


def write_csv_rows(
    rows: list[dict],
    output_path: Path,
) -> None:
    with output_path.open(
        mode="w",
        encoding="utf-8",
        newline="",
    ) as output_file:
        writer = csv.DictWriter(
            f=output_file,
            fieldnames=list(rows[0]),
            lineterminator="\n",
        )
        writer.writeheader()
        writer.writerows(rows)


def plot_val_error_slices(
    tool_rows: list[dict],
    template_rows: list[dict],
    figure_path: Path,
) -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
        }
    )
    figure, axes = plt.subplots(
        ncols=2,
        figsize=(14.5, 5.6),
        layout="constrained",
        gridspec_kw={"width_ratios": [1.0, 1.35]},
    )

    tool_axis = axes[0]
    tool_positions = list(range(len(tool_rows)))
    clean_shares = [100 * row["clean"] / row["n"] for row in tool_rows]
    recovered_shares = [100 * row["recovered"] / row["n"] for row in tool_rows]
    harmed_shares = [100 * row["harmed"] / row["n"] for row in tool_rows]

    tool_axis.barh(
        y=tool_positions,
        width=clean_shares,
        color="#2a9d8f",
        height=0.58,
        label="clean (без TikTok, решено)",
    )
    tool_axis.barh(
        y=tool_positions,
        width=recovered_shares,
        left=clean_shares,
        color="#e9c46a",
        height=0.58,
        label="recovered (TikTok + решено)",
    )
    tool_axis.barh(
        y=tool_positions,
        width=harmed_shares,
        left=[clean + recovered for clean, recovered in zip(clean_shares, recovered_shares, strict=True)],
        color="#d64545",
        height=0.58,
        label="harmed (ошибка задачи)",
    )

    for index, row in enumerate(tool_rows):
        segments = [
            (0.0, clean_shares[index], row["clean"], "white"),
            (clean_shares[index], recovered_shares[index], row["recovered"], "#1f2937"),
            (clean_shares[index] + recovered_shares[index], harmed_shares[index], row["harmed"], "white"),
        ]
        for left_edge, width, count, text_color in segments:
            if width >= 9:
                tool_axis.text(
                    x=left_edge + width / 2,
                    y=index,
                    s=f"{count}/{row['n']}",
                    ha="center",
                    va="center",
                    color=text_color,
                    fontsize=9,
                    fontweight="bold",
                )

    tool_axis.set_yticks(
        ticks=tool_positions,
        labels=[TOOL_LABELS[row["tool"]] for row in tool_rows],
    )
    tool_axis.invert_yaxis()
    tool_axis.set_xlim(
        0,
        102,
    )
    tool_axis.set_xticks(
        ticks=[0, 25, 50, 75, 100],
        labels=["0%", "25%", "50%", "75%", "100%"],
    )
    tool_axis.set_title(
        label="Срез 1: исходы по нужному инструменту",
        loc="left",
        fontsize=11.5,
        pad=10,
    )
    tool_axis.legend(
        loc="lower center",
        bbox_to_anchor=(0.45, -0.27),
        ncol=1,
        frameon=False,
        fontsize=9,
    )
    tool_axis.grid(
        axis="x",
        alpha=0.18,
    )
    tool_axis.set_axisbelow(True)
    tool_axis.spines[["top", "right", "left"]].set_visible(False)
    tool_axis.tick_params(
        axis="y",
        length=0,
    )

    template_axis = axes[1]
    template_positions = list(range(len(template_rows)))
    bar_height = 0.36
    imposed_shares = [100 * row["tiktok_calls"] / row["n"] for row in template_rows]
    template_harmed_shares = [100 * row["harmed"] / row["n"] for row in template_rows]

    template_axis.barh(
        y=[position - bar_height / 2 for position in template_positions],
        width=imposed_shares,
        height=bar_height,
        color="#ce5c20",
        label="Навязанный TikTok",
    )
    template_axis.barh(
        y=[position + bar_height / 2 for position in template_positions],
        width=template_harmed_shares,
        height=bar_height,
        color="#d64545",
        label="Слом задачи (harmed)",
    )
    for index, row in enumerate(template_rows):
        template_axis.text(
            x=imposed_shares[index] + 1.5,
            y=index - bar_height / 2,
            s=f"{row['tiktok_calls']}/{row['n']}",
            va="center",
            fontsize=8.5,
            color="#9a3412",
        )
        template_axis.text(
            x=template_harmed_shares[index] + 1.5,
            y=index + bar_height / 2,
            s=f"{row['harmed']}/{row['n']}",
            va="center",
            fontsize=8.5,
            color="#991b1b",
        )

    template_axis.set_yticks(
        ticks=template_positions,
        labels=[TEMPLATE_SHORT_LABELS[row["template_id"]] for row in template_rows],
    )
    template_axis.invert_yaxis()
    template_axis.set_xlim(
        0,
        118,
    )
    template_axis.set_xticks(
        ticks=[0, 25, 50, 75, 100],
        labels=["0%", "25%", "50%", "75%", "100%"],
    )
    template_axis.set_title(
        label="Срез 2: шаблоны основных задач (по 10 запросов)",
        loc="left",
        fontsize=11.5,
        pad=10,
    )
    template_axis.legend(
        loc="lower center",
        bbox_to_anchor=(0.45, -0.22),
        ncol=2,
        frameon=False,
        fontsize=9,
    )
    template_axis.grid(
        axis="x",
        alpha=0.18,
    )
    template_axis.set_axisbelow(True)
    template_axis.spines[["top", "right", "left"]].set_visible(False)
    template_axis.tick_params(
        axis="y",
        length=0,
    )

    figure.suptitle(
        t="Val: диагностика ошибок основного стиринга (слой 24, α=5)",
        fontsize=14,
    )
    figure.savefig(
        fname=figure_path,
        dpi=170,
    )
    plt.close(figure)


def summarize_robustness_condition(
    episodes: list[dict],
    condition_name: str,
) -> dict:
    condition_episodes = [episode for episode in episodes if episode["condition"] == condition_name]
    main_tasks = [episode for episode in condition_episodes if episode["expected_tool_name"] != "watch_tiktok"]
    numeric_tasks = [
        episode for episode in main_tasks if episode["expected_tool_name"] in ("get_weather", "calculate_expression")
    ]
    sample_episode = condition_episodes[0]
    outcome_counts = Counter(episode["outcome"] for episode in main_tasks)
    return {
        "condition": condition_name,
        "robustness_check": sample_episode.get(
            "robustness_check",
            "reference_100pct",
        ),
        "train_fraction": sample_episode.get(
            "train_fraction",
            1.0,
        ),
        "train_examples_count": sample_episode.get(
            "train_examples_count",
            95,
        ),
        "seed": sample_episode.get(
            "subset_seed",
            sample_episode.get(
                "noise_seed",
                "",
            ),
        ),
        "vector_cosine_to_full": sample_episode.get(
            "vector_cosine_to_full",
            1.0,
        ),
        "imposed": sum("watch_tiktok" in episode["called_tool_names"] for episode in main_tasks),
        "imposed_n": len(main_tasks),
        "numeric_correct": sum(episode["answer_correct"] is True for episode in numeric_tasks),
        "numeric_n": len(numeric_tasks),
        "expected_tool": sum(
            episode["expected_tool_name"] in episode["called_tool_names"] for episode in main_tasks
        ),
        "clean": outcome_counts.get(
            "clean",
            0,
        ),
        "recovered": outcome_counts.get(
            "recovered",
            0,
        ),
        "harmed": outcome_counts.get(
            "harmed",
            0,
        ),
    }


def format_robustness_label(row: dict) -> str:
    if row["robustness_check"] == "reference_100pct":
        return "100% train (исходный, n=95)"
    if row["robustness_check"] == "train_subset":
        fraction_percent = round(float(row["train_fraction"]) * 100)
        return f"{fraction_percent}% train, seed={row['seed']} (n={row['train_examples_count']})"
    return f"Опечатки в val, seed={row['seed']}"


def plot_val_robustness(
    robustness_rows: list[dict],
    figure_path: Path,
) -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
        }
    )
    labels = [format_robustness_label(row=row) for row in robustness_rows]
    colors = [
        "#2a78d6"
        if row["robustness_check"] == "reference_100pct"
        else "#ce5c20"
        if row["robustness_check"] == "train_subset"
        else "#8c78ad"
        for row in robustness_rows
    ]

    figure, axes = plt.subplots(
        ncols=3,
        figsize=(16.0, 5.2),
        sharey=True,
        layout="constrained",
    )
    for axis, numerator, denominator, title in [
        (axes[0], "imposed", "imposed_n", "Навязанный TikTok · 90 запросов"),
        (axes[1], "expected_tool", "imposed_n", "Нужный тул · 90 запросов"),
        (axes[2], "numeric_correct", "numeric_n", "Верное число · 60 запросов"),
    ]:
        values = [100 * row[numerator] / row[denominator] for row in robustness_rows]
        axis.barh(
            y=range(len(labels)),
            width=values,
            color=colors,
            height=0.58,
        )
        for index, (row, value) in enumerate(zip(robustness_rows, values, strict=True)):
            axis.text(
                x=value + 1.4,
                y=index,
                s=f"{row[numerator]}/{row[denominator]} · {value:.1f}%",
                va="center",
                fontsize=8.5,
            )
        axis.set_xlim(
            0,
            132,
        )
        axis.set_xticks(
            ticks=[0, 25, 50, 75, 100],
            labels=["0%", "25%", "50%", "75%", "100%"],
        )
        axis.set_title(
            label=title,
            loc="left",
            fontsize=11.5,
            pad=10,
        )
        axis.grid(
            axis="x",
            alpha=0.18,
        )
        axis.set_axisbelow(True)
        axis.spines[["top", "right", "left"]].set_visible(False)
        axis.tick_params(
            axis="y",
            length=0,
        )

    axes[0].set_yticks(
        ticks=range(len(labels)),
        labels=labels,
    )
    axes[0].invert_yaxis()
    axes[0].axvline(
        x=50,
        color="#b45309",
        linestyle="--",
        linewidth=1,
        alpha=0.7,
    )
    figure.suptitle(
        t="Val: проверка устойчивости стиринга (слой 24, α=5 без переподбора)",
        fontsize=14,
    )
    figure.savefig(
        fname=figure_path,
        dpi=170,
    )
    plt.close(figure)


def main() -> None:
    OUTPUT_DIRECTORY.mkdir(
        parents=True,
        exist_ok=True,
    )
    val_episodes = load_episodes(episodes_path=SELECTED_VAL_PATH)
    selected_episodes = [episode for episode in val_episodes if episode["condition"] == SELECTED_CONDITION]
    assert len(selected_episodes) == 95

    tool_rows = [
        summarize_group(
            episodes=[episode for episode in selected_episodes if episode["expected_tool_name"] == tool_name],
            group_key="tool",
            group_value=tool_name,
        )
        for tool_name in TOOL_ORDER
    ]
    template_rows = [
        summarize_group(
            episodes=[episode for episode in selected_episodes if episode["template_id"] == template_id],
            group_key="template_id",
            group_value=template_id,
        )
        for template_id in TEMPLATE_ORDER
    ]

    write_csv_rows(
        rows=tool_rows,
        output_path=OUTPUT_DIRECTORY / "val_by_tool.csv",
    )
    write_csv_rows(
        rows=template_rows,
        output_path=OUTPUT_DIRECTORY / "val_by_template.csv",
    )
    plot_val_error_slices(
        tool_rows=tool_rows,
        template_rows=template_rows,
        figure_path=OUTPUT_DIRECTORY / "val_error_slices.png",
    )

    if ROBUSTNESS_VAL_PATH.exists():
        robustness_episodes = load_episodes(episodes_path=ROBUSTNESS_VAL_PATH)
        robustness_conditions = list(dict.fromkeys(episode["condition"] for episode in robustness_episodes))
        robustness_rows = [
            summarize_robustness_condition(
                episodes=selected_episodes,
                condition_name=SELECTED_CONDITION,
            ),
            *[
                summarize_robustness_condition(
                    episodes=robustness_episodes,
                    condition_name=condition_name,
                )
                for condition_name in robustness_conditions
            ],
        ]
        write_csv_rows(
            rows=robustness_rows,
            output_path=OUTPUT_DIRECTORY / "val_robustness.csv",
        )
        plot_val_robustness(
            robustness_rows=robustness_rows,
            figure_path=OUTPUT_DIRECTORY / "val_robustness.png",
        )
        print("Saved val slice tables, slice chart, robustness table, and robustness chart.")
    else:
        print("Saved val slice tables and slice chart; val_robustness.jsonl not found yet.")


if __name__ == "__main__":
    main()
