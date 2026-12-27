"""GEN211 - Probability & Statistics - Lab #1

Builds the six-class frequency distribution and all six plots required by
Project_python (1). It also calculates raw-data and grouped-data means and
population/sample variances.

Requirements:
    Python 3.9+
    numpy
    matplotlib

Run:
    python gen211_lab1.py

Outputs are written to the 'gen211_lab1_output' folder beside this script.
"""

from __future__ import annotations

import csv
import math
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np


# ---------------------------------------------------------------------------
# 1. Input data supplied in the lab sheet
# ---------------------------------------------------------------------------
DATA = [
    78, 85, 92, 64, 105, 88, 72, 98, 81,
    110, 69, 75, 83, 90, 94, 101, 86, 79,
    88, 95, 71, 67, 108, 84, 91, 77, 82,
    89, 93, 100, 76, 80, 87, 96, 73, 104,
    68, 82, 88, 92, 85, 74, 97, 81, 89,
]
NUMBER_OF_CLASSES = 6
OUTPUT_DIR = Path(__file__).resolve().parent / "gen211_lab1_output"


def build_frequency_table(data: list[int], number_of_classes: int) -> list[dict[str, Any]]:
    """Create a frequency table with integer class limits and real boundaries."""
    if not data:
        raise ValueError("The data list cannot be empty.")
    if number_of_classes < 1:
        raise ValueError("The number of classes must be at least 1.")

    minimum = min(data)
    maximum = max(data)
    # Inclusive integer span; ceiling guarantees all observations fit.
    class_width = math.ceil((maximum - minimum + 1) / number_of_classes)

    rows: list[dict[str, Any]] = []
    cumulative_frequency = 0
    cumulative_relative_frequency = 0.0
    n = len(data)

    for class_index in range(number_of_classes):
        lower_limit = minimum + class_index * class_width
        upper_limit = lower_limit + class_width - 1

        frequency = sum(lower_limit <= value <= upper_limit for value in data)
        relative_frequency = frequency / n
        cumulative_frequency += frequency
        cumulative_relative_frequency += relative_frequency

        rows.append({
            "class_limits": f"{lower_limit}-{upper_limit}",
            "lower_limit": lower_limit,
            "upper_limit": upper_limit,
            "lower_boundary": lower_limit - 0.5,
            "upper_boundary": upper_limit + 0.5,
            "class_boundaries": f"{lower_limit - 0.5:.1f}-{upper_limit + 0.5:.1f}",
            "class_frequency": frequency,
            "class_relative_frequency": relative_frequency,
            "cumulative_frequency": cumulative_frequency,
            "cumulative_relative_frequency": cumulative_relative_frequency,
            "class_midpoint": (lower_limit + upper_limit) / 2,
        })

    if sum(row["class_frequency"] for row in rows) != n:
        raise RuntimeError("Frequency table does not account for every observation.")

    return rows


def calculate_statistics(data: list[int], rows: list[dict[str, Any]]) -> dict[str, float]:
    """Calculate raw and grouped means and population/sample variances."""
    values = np.asarray(data, dtype=float)
    n = len(values)

    raw_mean = float(np.mean(values))
    raw_population_variance = float(np.var(values, ddof=0))
    raw_sample_variance = float(np.var(values, ddof=1))

    midpoints = np.asarray([row["class_midpoint"] for row in rows], dtype=float)
    frequencies = np.asarray([row["class_frequency"] for row in rows], dtype=float)
    grouped_mean = float(np.sum(midpoints * frequencies) / n)
    grouped_ss = float(np.sum(frequencies * (midpoints - grouped_mean) ** 2))
    grouped_population_variance = grouped_ss / n
    grouped_sample_variance = grouped_ss / (n - 1)

    return {
        "raw_mean": raw_mean,
        "raw_population_variance": raw_population_variance,
        "raw_sample_variance": raw_sample_variance,
        "grouped_mean": grouped_mean,
        "grouped_population_variance": grouped_population_variance,
        "grouped_sample_variance": grouped_sample_variance,
    }


def export_frequency_table(rows: list[dict[str, Any]], output_path: Path) -> None:
    """Export the required frequency distribution table as a CSV file."""
    fieldnames = [
        "Class Limits",
        "Class Boundaries",
        "Class Frequency",
        "Class Relative Frequency",
        "Accumulated Frequency (Cumulative Frequency)",
        "Accumulated Relative Frequency (Cumulative Relative Frequency)",
    ]
    with output_path.open("w", newline="", encoding="utf-8-sig") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({
                fieldnames[0]: row["class_limits"],
                fieldnames[1]: row["class_boundaries"],
                fieldnames[2]: row["class_frequency"],
                fieldnames[3]: f'{row["class_relative_frequency"]:.6f}',
                fieldnames[4]: row["cumulative_frequency"],
                fieldnames[5]: f'{row["cumulative_relative_frequency"]:.6f}',
            })


def save_plots(rows: list[dict[str, Any]], output_dir: Path) -> None:
    """Save the three frequency plots and the three relative-frequency plots."""
    output_dir.mkdir(parents=True, exist_ok=True)

    lower_boundaries = [row["lower_boundary"] for row in rows]
    upper_boundaries = [row["upper_boundary"] for row in rows]
    midpoints = [row["class_midpoint"] for row in rows]
    frequencies = [row["class_frequency"] for row in rows]
    relative_frequencies = [row["class_relative_frequency"] for row in rows]
    cumulative_frequencies = [row["cumulative_frequency"] for row in rows]
    cumulative_relative_frequencies = [row["cumulative_relative_frequency"] for row in rows]
    class_labels = [row["class_limits"] for row in rows]
    class_width = upper_boundaries[0] - lower_boundaries[0]

    def finish_plot(filename: str) -> None:
        plt.tight_layout()
        plt.savefig(output_dir / filename, dpi=200, bbox_inches="tight")
        plt.close()

    # Question 1 - Class frequencies
    plt.figure(figsize=(9, 5.2))
    plt.bar(lower_boundaries, frequencies, width=class_width, align="edge",
            edgecolor="black", alpha=0.8)
    plt.xticks(midpoints, class_labels)
    plt.xlabel("Daily power consumption (kWh)")
    plt.ylabel("Class frequency")
    plt.title("Histogram of Class Frequencies")
    plt.grid(axis="y", alpha=0.25)
    finish_plot("01_histogram_frequency.png")

    plt.figure(figsize=(9, 5.2))
    polygon_x = [midpoints[0] - class_width] + midpoints + [midpoints[-1] + class_width]
    polygon_y = [0] + frequencies + [0]
    plt.plot(polygon_x, polygon_y, marker="o", linewidth=2)
    plt.xticks(midpoints, class_labels)
    plt.xlabel("Class midpoint (kWh)")
    plt.ylabel("Class frequency")
    plt.title("Frequency Polygon")
    plt.grid(alpha=0.25)
    finish_plot("02_frequency_polygon.png")

    plt.figure(figsize=(9, 5.2))
    ogive_x = [lower_boundaries[0]] + upper_boundaries
    ogive_y = [0] + cumulative_frequencies
    plt.plot(ogive_x, ogive_y, marker="o", linewidth=2)
    plt.xticks(ogive_x)
    plt.xlabel("Upper class boundary (kWh)")
    plt.ylabel("Cumulative frequency")
    plt.title("Less-than Ogive (Cumulative Frequencies)")
    plt.grid(alpha=0.25)
    finish_plot("03_ogive_frequency.png")

    # Assignment Question - Relative frequencies
    plt.figure(figsize=(9, 5.2))
    plt.bar(lower_boundaries, relative_frequencies, width=class_width, align="edge",
            edgecolor="black", alpha=0.8)
    plt.xticks(midpoints, class_labels)
    plt.xlabel("Daily power consumption (kWh)")
    plt.ylabel("Class relative frequency")
    plt.title("Histogram of Class Relative Frequencies")
    plt.grid(axis="y", alpha=0.25)
    finish_plot("04_histogram_relative_frequency.png")

    plt.figure(figsize=(9, 5.2))
    relative_polygon_x = [midpoints[0] - class_width] + midpoints + [midpoints[-1] + class_width]
    relative_polygon_y = [0.0] + relative_frequencies + [0.0]
    plt.plot(relative_polygon_x, relative_polygon_y, marker="o", linewidth=2)
    plt.xticks(midpoints, class_labels)
    plt.xlabel("Class midpoint (kWh)")
    plt.ylabel("Class relative frequency")
    plt.title("Frequency Polygon of Relative Frequencies")
    plt.grid(alpha=0.25)
    finish_plot("05_frequency_polygon_relative.png")

    plt.figure(figsize=(9, 5.2))
    relative_ogive_x = [lower_boundaries[0]] + upper_boundaries
    relative_ogive_y = [0.0] + cumulative_relative_frequencies
    plt.plot(relative_ogive_x, relative_ogive_y, marker="o", linewidth=2)
    plt.xticks(relative_ogive_x)
    plt.ylim(0, 1.05)
    plt.xlabel("Upper class boundary (kWh)")
    plt.ylabel("Cumulative relative frequency")
    plt.title("Less-than Ogive (Cumulative Relative Frequencies)")
    plt.grid(alpha=0.25)
    finish_plot("06_ogive_relative_frequency.png")


def print_results(rows: list[dict[str, Any]], stats: dict[str, float]) -> None:
    """Display the frequency table and statistical results in the terminal."""
    print("\nGEN211 - Probability & Statistics - Lab #1")
    print("Number of observations:", len(DATA))
    print("Number of classes:", NUMBER_OF_CLASSES)
    print("\nFREQUENCY DISTRIBUTION TABLE")
    headers = ["Class Limits", "Class Boundaries", "f", "rf", "CF", "CRF"]
    print(f"{headers[0]:<16}{headers[1]:<22}{headers[2]:>6}{headers[3]:>12}{headers[4]:>8}{headers[5]:>10}")
    for row in rows:
        print(
            f'{row["class_limits"]:<16}'
            f'{row["class_boundaries"]:<22}'
            f'{row["class_frequency"]:>6}'
            f'{row["class_relative_frequency"]:>12.4f}'
            f'{row["cumulative_frequency"]:>8}'
            f'{row["cumulative_relative_frequency"]:>10.4f}'
        )

    print("\nMEAN AND VARIANCE")
    print(f'Raw data mean:                    {stats["raw_mean"]:.6f}')
    print(f'Raw population variance:          {stats["raw_population_variance"]:.6f}')
    print(f'Raw sample variance:              {stats["raw_sample_variance"]:.6f}')
    print(f'Grouped data mean:                {stats["grouped_mean"]:.6f}')
    print(f'Grouped population variance:      {stats["grouped_population_variance"]:.6f}')
    print(f'Grouped sample variance:          {stats["grouped_sample_variance"]:.6f}')
    print(f"\nFiles saved in: {OUTPUT_DIR}")


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    rows = build_frequency_table(DATA, NUMBER_OF_CLASSES)
    stats = calculate_statistics(DATA, rows)
    export_frequency_table(rows, OUTPUT_DIR / "frequency_distribution_table.csv")
    save_plots(rows, OUTPUT_DIR)
    print_results(rows, stats)


if __name__ == "__main__":
    main()
