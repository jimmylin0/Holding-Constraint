import pandas as pd
import ast
import csv
import matplotlib.pyplot as plt
import numpy as np

# Read existing file
with open(r"C:\Users\linj37\OneDrive - Lancaster University\Documents\Shell_EPO\Holding-Constraint\results\results_nopresolve4.csv", "r") as f:
    reader = csv.reader(f)
    rows = list(reader)

results = [
    ast.literal_eval(cell)
    for row in rows[1:]
    for cell in row
    if cell.strip()
]

# Create a normal pandas DataFrame
df1 = pd.DataFrame(results)

with open(r"C:\Users\linj37\OneDrive - Lancaster University\Documents\Shell_EPO\Holding-Constraint\results\results_nopresolve5.csv", "r") as f:
    reader = csv.reader(f)
    rows = list(reader)

results = [
    ast.literal_eval(cell)
    for row in rows[1:]
    for cell in row
    if cell.strip()
]

df2 = pd.DataFrame(results)

df = pd.concat([df1, df2])

df_filtered = df[
    (df["spread"] == 0) &
    (df["num_assets"] == 20) &
    (df["time_horizon"] == 100) 
].copy()

#Plotting
# Columns defining each optimisation configuration
settings = ["bound_preprocess", "tighter_M", "variable_bound"]

# Calculate mean runtime for each holding time and configuration
plot_df = (
    df_filtered.groupby(["min_hold"] + settings, as_index=False)
      ["runtime"]
      .mean()
)

# Create plot
plt.figure(figsize=(11, 6))

# Plot each combination as a separate line
for config, group in plot_df.groupby(settings):

    label = (
        f"BP={config[0]}, "
        f"TM={config[1]}, "
        f"VB={config[2]}"
    )

    group = group.sort_values("min_hold")

    plt.plot(
        group["min_hold"],
        group["runtime"],
        label=label
    )

plt.xlabel("Minimum Holding Time")
plt.ylabel("Mean Runtime (seconds)")
plt.title("Runtime vs Minimum Holding Time")
plt.legend(title="Optimisation Settings", bbox_to_anchor=(1.05, 1),
           loc="upper left")
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()


######################
#relative plotting

import matplotlib.pyplot as plt

# --------------------------------------------------
# SETTINGS
# --------------------------------------------------

settings = ["bound_preprocess", "tighter_M", "variable_bound"]

# Select optimisation
selected_setting = "bound_preprocess"  # BP
# selected_setting = "tighter_M"        # TM
# selected_setting = "variable_bound"   # VB

# Select metric
selected_metric = "runtime"
# selected_metric = "lp_gap"

# --------------------------------------------------
# CALCULATE RELATIVE VALUES FOR EACH SEED
# --------------------------------------------------

# Extract baseline (all settings False) for each seed
baseline = df_filtered[
    (df_filtered["bound_preprocess"] == False) &
    (df_filtered["tighter_M"] == False) &
    (df_filtered["variable_bound"] == False)
][["min_hold", "seed", selected_metric]]

baseline = baseline.rename(
    columns={selected_metric: "baseline_value"}
)

# Match each configuration with its baseline
# for the same seed and minimum holding time
relative_df = df_filtered.merge(
    baseline,
    on=["min_hold", "seed"],
    how="left",
    validate="many_to_one"
)

# Calculate relative value for each seed (%)
relative_df["relative_value"] = (
    relative_df[selected_metric] / relative_df["baseline_value"]
) * 100

# Average relative values across the 5 seeds
plot_df = (
    relative_df.groupby(["min_hold"] + settings, as_index=False)
    ["relative_value"]
    .mean()
)

# --------------------------------------------------
# FILTER SELECTED OPTIMISATION
# --------------------------------------------------

mask = plot_df[selected_setting] == True

for setting in settings:
    if setting != selected_setting:
        mask &= plot_df[setting] == False

group = plot_df[mask].sort_values("min_hold")

# --------------------------------------------------
# PLOT
# --------------------------------------------------
import seaborn as sns
plt.figure(figsize=(11, 6))

plt.plot(
    group["min_hold"],
    group["relative_value"],
    marker="o",
    label=selected_setting
)

# Baseline reference line
plt.axhline(
    100,
    color="black",
    linestyle="--",
    alpha=0.6,
    label="Baseline"
)

plt.xlabel("Minimum Holding Time")

# Dynamic y-axis label
if selected_metric == "runtime":
    plt.ylabel("Relative Runtime (%)")
    metric_title = "Relative Runtime"
else:
    plt.ylabel("Relative LP Gap (%)")
    metric_title = "Relative LP Gap"

plt.title(
    f"{metric_title} vs Minimum Holding Time for Bound Preprocessing"
)

plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()

#
# --------------------------------------------------
# FILTER SELECTED OPTIMISATION
# --------------------------------------------------

mask = relative_df[selected_setting] == True

for setting in settings:
    if setting != selected_setting:
        mask &= relative_df[setting] == False

group = relative_df[mask].copy()
group = group.replace([np.inf, -np.inf], np.nan)
group = group.dropna(subset=["relative_value"])

# --------------------------------------------------
# VERTICAL BOX PLOT
# --------------------------------------------------

plt.figure(figsize=(11, 6))

sns.boxplot(
    data=group,
    x="min_hold",
    y="relative_value",
    whis=1.5,       # Whiskers = minimum and maximum
    color="skyblue",
    width=0.5
)

# Baseline reference
plt.axhline(
    100,
    color="black",
    linestyle="--",
    alpha=0.6,
    label="Baseline"
)

plt.xlabel("Minimum Holding Time")

plt.rcParams.update({
    "font.size": 14,
    "axes.titlesize": 16,
    "axes.labelsize": 15,
    "xtick.labelsize": 13,
    "ytick.labelsize": 13,
    "legend.fontsize": 13,
    "axes.linewidth": 1.5,
    "lines.linewidth": 2
})

if selected_metric == "runtime":
    plt.ylabel("Relative Runtime (%)")
    metric_title = "Relative Runtime"
else:
    plt.ylabel("Relative LP Gap (%)")
    metric_title = "Relative LP Gap"

plt.title(
    f"{metric_title} vs Minimum Holding Time for Bound Preprocessing"
)

plt.legend()
plt.grid(axis="y", alpha=0.3)
plt.tight_layout()
plt.show()

############################################################################

# --------------------------------------------------
# DEFINE CONFIGURATIONS
# --------------------------------------------------

conditions = [
    (relative_df["bound_preprocess"] == True) &
    (relative_df["tighter_M"] == False) &
    (relative_df["variable_bound"] == False),

    (relative_df["bound_preprocess"] == True) &
    (relative_df["tighter_M"] == True) &
    (relative_df["variable_bound"] == False),

    (relative_df["bound_preprocess"] == True) &
    (relative_df["tighter_M"] == True) &
    (relative_df["variable_bound"] == True)
]

labels = ["BP", "BP + TM", "BP + TM + VB"]

relative_df["configuration"] = np.select(
    conditions,
    labels,
    default="Other"
)

group = relative_df[
    relative_df["configuration"] != "Other"
].copy()

group = group.replace([np.inf, -np.inf], np.nan)
group = group.dropna(subset=["relative_value"])

group = group[group["min_hold"] % 10 == 5].copy()

# --------------------------------------------------
# SINGLE BOX PLOT
# --------------------------------------------------

plt.figure(figsize=(11, 6))

sns.boxplot(
    data=group,
    x="min_hold",
    y="relative_value",
    hue="configuration",
    hue_order=labels,
    palette={
        "BP": "skyblue",
        "BP + TM": "orange",
        "BP + TM + VB": "lightgreen"
    },
    whis=1.5,
    width=0.7,
    linewidth=1.0,
    fliersize=4
)

plt.axhline(
    100,
    color="black",
    linestyle="--",
    linewidth=1.5,
    label="Baseline"
)

plt.xlabel("Minimum Holding Time")

if selected_metric == "runtime":
    plt.ylabel("Relative Runtime (%)")
else:
    plt.ylabel("Relative LP Gap (%)")

plt.legend(title="Optimisation")
plt.grid(axis="y", alpha=0.3)
plt.tight_layout()
plt.show()

############################################################################
#This section checks for consistency in the objective values across different seeds and configurations.
allowed = [
    "num_assets",
    "time_horizon",
    "min_hold",
    "spread",
    "seed"
]

tolerance = 0.01  # 1% relative tolerance

# Group by parameters that are allowed to change the objective
check = (
    df.groupby(allowed, dropna=False)["objective"]
      .agg(["min", "max", "count"])
      .reset_index()
)

# Calculate relative difference
# Use an absolute scale for near-zero objective values
check["relative_diff"] = (
    (check["max"] - check["min"]) /
    np.maximum(
        np.maximum(check["max"].abs(), check["min"].abs()),
        1e-9
    )
)

# Find groups exceeding tolerance
problems = check[check["relative_diff"] > tolerance]

if problems.empty:
    print("PASS: All objective values are within tolerance.")
else:
    print(f"FAIL: {len(problems)} groups exceed {tolerance:.1%} tolerance.")
    print(problems.to_string(index=False))

    inconsistent_rows = df.merge(
        problems[allowed],
        on=allowed,
        how="inner"
    )

    print("\nRows with inconsistent objectives:")
    print(inconsistent_rows.sort_values(allowed).to_string(index=False))
######################################################################################

conditions = [
    # Baseline
    (~df_filtered["bound_preprocess"]) &
    (~df_filtered["tighter_M"]) &
    (~df_filtered["variable_bound"]),

    # BP
    (df_filtered["bound_preprocess"]) &
    (~df_filtered["tighter_M"]) &
    (~df_filtered["variable_bound"]),

    # BP + TM
    (df_filtered["bound_preprocess"]) &
    (df_filtered["tighter_M"]) &
    (~df_filtered["variable_bound"]),

    # BP + TM + VB
    (df_filtered["bound_preprocess"]) &
    (df_filtered["tighter_M"]) &
    (df_filtered["variable_bound"])
]

labels = ["Baseline", "BP", "BP + TM", "BP + TM + VB"]

df_table = df_filtered.copy()

df_table["configuration"] = np.select(
    conditions,
    labels,
    default="Other"
)

df_table = df_table[
    df_table["configuration"] != "Other"
].copy()

# --------------------------------------------------
# CALCULATE STATISTICS FROM ACTUAL VALUES
# --------------------------------------------------

summary_table = (
    df_table
    .groupby(["min_hold", "configuration"])
    .agg(
        runtime_median=("runtime", "median"),
        runtime_q1=("runtime", lambda x: x.quantile(0.25)),
        runtime_q3=("runtime", lambda x: x.quantile(0.75)),
        lp_gap_median=("lp_gap", "median"),
        lp_gap_q1=("lp_gap", lambda x: x.quantile(0.25)),
        lp_gap_q3=("lp_gap", lambda x: x.quantile(0.75))
    )
    .reset_index()
)

# Sort configurations
summary_table["configuration"] = pd.Categorical(
    summary_table["configuration"],
    categories=labels,
    ordered=True
)

summary_table = summary_table.sort_values(
    ["min_hold", "configuration"]
)

print(summary_table.round(3).to_string(index=False))