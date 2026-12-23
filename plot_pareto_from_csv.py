"""Plot the Pareto front of an optimization run from its merged summary csv
(see add_parameters_to_summary.py).

Objectives, as in run_simulation_for_optima.py:
    - interbat collision rate (collisions per second of the run), minimize
    - mean local polarization (range 1.0), maximize

Usage:
    python plot_pareto_from_csv.py [summary_all_jobs.csv] [config.yaml]
or, to see the interactive plot inside VS Code: right click in the editor >
"Run Current File in Interactive Window" (or "Run Cell" above the # %% line).

The optimized parameters are the ones swept in the run (hydra.sweeper.params),
read from config.yaml if given, else from the multirun.yaml Hydra saves next to
the summary csv, else from DEFAULT_CONFIG_FILE.
"""

# %%

import os
import sys

import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
import plotly.io as pio
import seaborn as sns
import yaml
from plotly.subplots import make_subplots

# inside a Jupyter kernel (VS Code Interactive Window) show plotly inline
if "ipykernel" in sys.modules:
    pio.renderers.default = "vscode"

# remote path cloud
DEFAULT_CLOUD = "smb://files.uni-konstanz.de/agbeleyur/Alberto/Simulations"
# DEFAULT_SUMMARY_FILE = "/media/alberto/T7 Shield/Alberto Doimo/optimization_results_2026_10_26/summary_all_jobs.csv"
# DEFAULT_SUMMARY_FILE = "/media/alberto/T7 Shield/Alberto Doimo/simulation/optimization_results_2026_10_28/summary_all_jobs.csv"
DEFAULT_SUMMARY_FILE = "/home/alberto/Documents/ActiveSensingCollectives_lab/Swarm_simulation/robot-swarm-model/optimization_results_2026_12_7/summary_all_jobs_local_pol_recovered.csv"
DEFAULT_CONFIG_FILE = "/home/alberto/Documents/ActiveSensingCollectives_lab/Swarm_simulation/robot-swarm-model/src/robot-swarm-model/core/config/optimization_config.yaml"
POLARIZATION_KEY = "mean local polarization, range 1.0"
GLOBAL_POLARIZATION_KEY = "mean polarization"
MILLING_KEY = "mean milling"
# scores (y) for the scores-vs-parameters plot: column name -> axis label
SCORES = {
    "collision rate": "Collision rate per second (collisions / s)",
    # local polarization left out: wrong in runs scored before the fix in
    # run_all_score_calculations.py (mean of score and local density)
    # POLARIZATION_KEY: "Local polarization (range 1.0)",
    GLOBAL_POLARIZATION_KEY: "mean polarization",
}
SCORE_COLORS = ["#d62728", "#2ca02c"]  # local polarization was "#1f77b4"
# marker shape per CALL_RATE value (in increasing order); 3d supports only these
CALL_RATE_SYMBOLS = [
    "circle",
    "diamond",
    "square",
    "cross",
    "x",
    "circle-open",
    "diamond-open",
    "square-open",
]
# colour per NUM_BATS value (in increasing order)
NUM_BATS_COLORS = ["#1f77b4", "#2ca02c", "#9467bd", "#ff7f0e", "#8c564b"]
# font size of all text in the per-group-size plot
TEXT_SIZE = 14
# axis label of every score; parameters are labelled with their own name
AXIS_LABELS = {
    "collision rate": "Interbat collision rate (collisions / s)",
    "normalized collision rate": "Collision rate (normalized 0-1)",
    "mean local polarization, range 0.5": "Mean local polarization (range 0.5)",
    POLARIZATION_KEY: "Mean local polarization (range 1.0)",
    "mean local polarization, range 1.5": "Mean local polarization (range 1.5)",
    GLOBAL_POLARIZATION_KEY: "Mean polarization",
    MILLING_KEY: "Mean milling",
}
# a colour column with at most this many values gets one colour per value,
# otherwise a continuous colour scale
MAX_COLOR_CATEGORIES = len(px.colors.qualitative.Plotly)
# custom-axes plot: any column of the summary csv, score or parameter.
# CUSTOM_Z = None for a 2d plot, CUSTOM_COLOR / CUSTOM_SYMBOL = None for a
# single colour / shape
CUSTOM_X = "mean polarization"
CUSTOM_Y = "mean milling"
CUSTOM_Z = "interbat collision total"
CUSTOM_COLOR = "NUM_BATS"
CUSTOM_SYMBOL = "CALL_RATE"
# score-heatmap plot: for every score (shown as colour) one subplot per value
# of HEATMAP_FACET (None for one subplot with all jobs), all in one figure;
# and the group size and force stiffness of the jobs to keep (None for all
# jobs)

HEATMAP_FACET = "SLOW_SPEED"
# how the jobs of a heatmap cell are combined: "max", "mean", "median", ...
HEATMAP_AGGREGATE = "max"
HEATMAP_NUM_BATS = 20
HEATMAP_FORCE_STIFFNESS = 1.0
# more filters for the heatmaps: column -> one value, a list of values, or
# None for all values
HEATMAP_FILTERS = {
    "SPL_THRESHOLD_FOR_ATTRACTION": 99,  # swept: 93, 96, 99, 102
    "SPL_THRESHOLD_FOR_REPULSION": 102,  # swept: 99, 102, 105, 108, 111
}
# cluster radius of the order-score heatmaps: "attraction range" (of each job), or
# "range 0.5", "range 1.0", "range 1.5" (m, the same for all jobs)
CLUSTER_RADIUS = "attraction range"
# order scores, averaged without the first 20 s of every run (see
# scores/order_scores.py): column name -> top of the heatmap colour scale
ORDER_SCORES = {
    f"mean percolation order, {CLUSTER_RADIUS}, after 20 s": 1,
    # in robots, up to the whole group
    f"mean weighted cluster size, {CLUSTER_RADIUS}, after 20 s": HEATMAP_NUM_BATS,
    f"mean group order, {CLUSTER_RADIUS}, after 20 s": 1,
    "mean polarization, after 20 s": 1,
    "mean milling, after 20 s": 1,
    "mean unsigned rotational order, after 20 s": 1,
}
# labelled on two lines, so the heatmap titles do not overlap
AXIS_LABELS |= {c: c.capitalize().replace(", after", "\nafter") for c in ORDER_SCORES}


def plot_interactive_pareto(summary_df, pareto_df, parameters, output_file):
    """Interactive 3d Pareto plot (collision rate, local polarization, global
    polarization): marker shape = CALL_RATE, colour = NUM_BATS, Pareto points
    large and opaque, all other jobs small and faded. Hovering a point shows
    its job id and the optimized parameters. Saved as a standalone html file."""
    hover_columns = ["job id"] + parameters + ["duration (min)", "distance travelled"]
    hovertemplate = (
        "collision rate: %{x:.3f}<br>"
        "local polarization: %{y:.3f}<br>"
        "polarization: %{z:.3f}<br>"
        + "<br>".join(
            f"{column}: %{{customdata[{i}]}}" for i, column in enumerate(hover_columns)
        )
        + "<extra></extra>"
    )

    num_bats_values = sorted(summary_df["NUM_BATS"].unique())
    call_rate_values = sorted(summary_df["CALL_RATE"].unique())
    num_bats_colors = dict(zip(num_bats_values, NUM_BATS_COLORS))

    fig = go.Figure()
    # one trace per call rate (shape); colour per point from NUM_BATS
    for symbol, call_rate in zip(CALL_RATE_SYMBOLS, call_rate_values):
        for is_pareto in (False, True):
            subset = summary_df[
                (summary_df["CALL_RATE"] == call_rate)
                & (summary_df["pareto"] == is_pareto)
            ]
            if subset.empty:
                continue
            fig.add_trace(
                go.Scatter3d(
                    x=subset["collision rate"],
                    y=subset[POLARIZATION_KEY],
                    z=subset[GLOBAL_POLARIZATION_KEY],
                    mode="markers",
                    marker=dict(
                        size=4 if is_pareto else 3,
                        symbol=symbol,
                        color=subset["NUM_BATS"].map(num_bats_colors),
                    ),
                    opacity=1.0 if is_pareto else 0.6,
                    name=f"call rate {call_rate}",
                    legendgroup=f"call rate {call_rate}",
                    legendgrouptitle_text=(
                        "CALL_RATE (shape)"
                        if call_rate == call_rate_values[0]
                        else None
                    ),
                    showlegend=not is_pareto,
                    customdata=subset[hover_columns],
                    hovertemplate=hovertemplate,
                )
            )

    # legend-only entries for the NUM_BATS colours
    for num_bats in num_bats_values:
        fig.add_trace(
            go.Scatter3d(
                x=[None],
                y=[None],
                z=[None],
                mode="markers",
                marker=dict(size=4, color=num_bats_colors[num_bats]),
                name=f"{num_bats} robots",
                legendgroup="num bats",
                legendgrouptitle_text="NUM_BATS (colour)",
            )
        )

    # Pareto frontier: surface triangulated through the Pareto points
    if len(pareto_df) >= 3:
        fig.add_trace(
            go.Mesh3d(
                x=pareto_df["collision rate"],
                y=pareto_df[POLARIZATION_KEY],
                z=pareto_df[GLOBAL_POLARIZATION_KEY],
                color="red",
                opacity=0.2,
                hoverinfo="skip",
                name="Pareto frontier",
                showlegend=True,
            )
        )
    fig.update_layout(
        title="Pareto Front",
        scene=dict(
            xaxis_title="Interbat collision rate (collisions / s)",
            yaxis_title="Mean local polarization (range 1.0)",
            zaxis_title="Mean polarization",
        ),
        legend_title_text="",
        font=dict(size=TEXT_SIZE),
    )
    fig.write_html(output_file)
    fig.show()


def plot_pareto_per_group_size(summary_df, parameters, output_file):
    """One 3d Pareto plot per NUM_BATS value, side by side in one html file.
    Each Pareto front is computed only among the jobs with that group size
    (minimize collision rate, maximize local and global polarization).
    Marker shape = CALL_RATE, Pareto points large and opaque, all other jobs
    small and faded, red surface through the Pareto points. All panels share
    the same axis ranges. Hovering a point shows its job id and the optimized
    parameters."""
    hover_columns = ["job id"] + parameters + ["duration (min)", "distance travelled"]
    hovertemplate = (
        "collision rate: %{x:.3f}<br>"
        "local polarization: %{y:.3f}<br>"
        "polarization: %{z:.3f}<br>"
        + "<br>".join(
            f"{column}: %{{customdata[{i}]}}" for i, column in enumerate(hover_columns)
        )
        + "<extra></extra>"
    )

    num_bats_values = sorted(summary_df["NUM_BATS"].unique())
    call_rate_values = sorted(summary_df["CALL_RATE"].unique())
    call_rate_symbols = dict(zip(call_rate_values, CALL_RATE_SYMBOLS))

    fig = make_subplots(
        rows=1,
        cols=len(num_bats_values),
        specs=[[{"type": "scene"}] * len(num_bats_values)],
        subplot_titles=[f"{num_bats} robots" for num_bats in num_bats_values],
        horizontal_spacing=0.01,
    )
    for col, (color, num_bats) in enumerate(
        zip(NUM_BATS_COLORS, num_bats_values), start=1
    ):
        group_df = summary_df[summary_df["NUM_BATS"] == num_bats].copy()
        group_df["pareto"] = pareto_mask(
            np.column_stack(
                [
                    group_df["collision rate"],
                    -group_df[POLARIZATION_KEY],
                    -group_df[GLOBAL_POLARIZATION_KEY],
                ]
            )
        )

        for call_rate in call_rate_values:
            for is_pareto in (False, True):
                subset = group_df[
                    (group_df["CALL_RATE"] == call_rate)
                    & (group_df["pareto"] == is_pareto)
                ]
                if subset.empty:
                    continue
                fig.add_trace(
                    go.Scatter3d(
                        x=subset["collision rate"],
                        y=subset[POLARIZATION_KEY],
                        z=subset[GLOBAL_POLARIZATION_KEY],
                        mode="markers",
                        marker=dict(
                            size=5 if is_pareto else 3,
                            symbol=call_rate_symbols[call_rate],
                            color=color,
                        ),
                        opacity=1.0 if is_pareto else 0.3,
                        name=f"call rate {call_rate}",
                        legendgroup=f"call rate {call_rate}",
                        showlegend=False,
                        customdata=subset[hover_columns],
                        hovertemplate=hovertemplate,
                    ),
                    row=1,
                    col=col,
                )

        # Pareto frontier of this group size
        pareto_df = group_df[group_df["pareto"]]
        if len(pareto_df) >= 3:
            fig.add_trace(
                go.Mesh3d(
                    x=pareto_df["collision rate"],
                    y=pareto_df[POLARIZATION_KEY],
                    z=pareto_df[GLOBAL_POLARIZATION_KEY],
                    color="red",
                    opacity=0.2,
                    hoverinfo="skip",
                    name="Pareto frontier",
                    legendgroup="pareto frontier",
                    showlegend=(col == 1),
                ),
                row=1,
                col=col,
            )
        print(f"{num_bats} robots: {len(pareto_df)} Pareto jobs of {len(group_df)}")

    # legend-only entries for the CALL_RATE shapes
    for call_rate in call_rate_values:
        fig.add_trace(
            go.Scatter3d(
                x=[None],
                y=[None],
                z=[None],
                mode="markers",
                marker=dict(size=5, symbol=call_rate_symbols[call_rate], color="gray"),
                name=f"call rate {call_rate}",
                legendgroup=f"call rate {call_rate}",
                legendgrouptitle_text=(
                    "CALL_RATE (shape)" if call_rate == call_rate_values[0] else None
                ),
            ),
            row=1,
            col=1,
        )

    # same axes in every panel, so the group sizes can be compared
    scene = dict(
        xaxis=dict(
            title="Collision rate (collisions / s)",
            range=[0, summary_df["collision rate"].max()],
        ),
        yaxis=dict(
            title="Local polarization (range 1.0)",
            range=[
                summary_df[POLARIZATION_KEY].min(),
                summary_df[POLARIZATION_KEY].max(),
            ],
        ),
        zaxis=dict(
            title="Polarization",
            range=[
                summary_df[GLOBAL_POLARIZATION_KEY].min(),
                summary_df[GLOBAL_POLARIZATION_KEY].max(),
            ],
        ),
    )
    fig.update_scenes(scene)
    # subplot titles are annotations with their own font size
    fig.update_annotations(font_size=TEXT_SIZE)
    fig.update_layout(
        title="Pareto front per group size",
        # height=700,
        # width=700 * len(num_bats_values),
        legend_title_text="",
        font=dict(size=TEXT_SIZE),
    )
    fig.write_html(output_file)
    fig.show()


def plot_custom_axes(
    summary_df, parameters, x, y, z=None, color=None, symbol=None, output_file=None
):
    """Scatter plot with any columns of the summary on the axes, scores or
    parameters: 2d if z is None, else 3d. color and symbol are two more
    columns for the marker colour and shape (None for a single one). Pareto
    jobs (summary_df["pareto"]) large and opaque, all other jobs small and
    faded. Hovering a point shows its job id and the optimized parameters.
    Saved as a standalone html file if output_file is given."""
    plot_df = summary_df.copy()
    category_orders = {}
    common = dict(
        x=x,
        y=y,
        color=color,
        symbol=symbol,
        labels=AXIS_LABELS,
        hover_data=["job id"] + parameters,
        category_orders=category_orders,
    )
    # few values: one colour per value, the same in the faded and Pareto
    # points; many values: continuous scale over the full range
    if color is not None:
        if plot_df[color].nunique() <= MAX_COLOR_CATEGORIES:
            values = [str(v) for v in sorted(plot_df[color].unique())]
            plot_df[color] = plot_df[color].astype(str)
            category_orders[color] = values
            common["color_discrete_map"] = dict(
                zip(values, px.colors.qualitative.Plotly)
            )
        else:
            common["range_color"] = [plot_df[color].min(), plot_df[color].max()]
    # one shape per value; 3d supports only the shapes in CALL_RATE_SYMBOLS
    if symbol is not None:
        values = [str(v) for v in sorted(plot_df[symbol].unique())]
        if z is not None and len(values) > len(CALL_RATE_SYMBOLS):
            raise ValueError(
                f"{symbol} has {len(values)} values, 3d plots have only "
                f"{len(CALL_RATE_SYMBOLS)} marker shapes"
            )
        plot_df[symbol] = plot_df[symbol].astype(str)
        category_orders[symbol] = values
        common["symbol_map"] = dict(zip(values, CALL_RATE_SYMBOLS))
    if z is None:
        scatter = px.scatter
        sizes = (5, 9)
    else:
        scatter = px.scatter_3d
        common["z"] = z
        sizes = (3, 5)

    fig = scatter(plot_df[~plot_df["pareto"]], opacity=0.3, **common)
    fig.update_traces(marker_size=sizes[0])
    pareto_fig = scatter(plot_df[plot_df["pareto"]], **common)
    pareto_fig.update_traces(marker_size=sizes[1], showlegend=False)
    fig.add_traces(pareto_fig.data)

    fig.update_layout(
        title="Pareto jobs opaque, all other jobs faded",
        font=dict(size=TEXT_SIZE),
    )
    if output_file is not None:
        fig.write_html(output_file)
    fig.show()


def plot_score_heatmap(
    summary_df,
    output_file,
    scores,
    num_bats=None,
    force_stiffness=None,
    facet=None,
    aggregate="mean",
    cmap="viridis",
    vmax=1,
    filters=None,
):
    """One figure of heatmaps over FORCE_TURNING_GAIN (x) and the ratio
    FORCE_ANG_TANG_RATIO (y, = FORCE_SPEED_GAIN / FORCE_TURNING_GAIN): for
    every score one subplot per value of the column facet (one subplot with
    all jobs if facet is None), up to 4 per row, every score starting a new
    row; one shared colour bar, scale 0 to vmax (None: the highest cell of the
    figure), colormap cmap. Each axis shows only its own values that were run. Every cell is the aggregate ("mean",
    "max", ...) of the score over all jobs with that pair of values (the other
    parameters vary within it), with alpha (= ratio * FORCE_TURNING_GAIN) and,
    if more than one, the number of jobs written below it;
    pairs that were not run are left blank. Only the jobs with num_bats robots
    and with FORCE_STIFFNESS == force_stiffness if given, and whose columns
    match filters ({column: value or list of values, None for all}). Saved as
    a pdf."""
    ratio = "FORCE_ANG_TANG_RATIO"
    plot_df = summary_df
    if num_bats is not None:
        plot_df = plot_df[plot_df["NUM_BATS"] == num_bats]
    if force_stiffness is not None:
        # isclose: float values saved in the csv may not match exactly
        plot_df = plot_df[np.isclose(plot_df["FORCE_STIFFNESS"], force_stiffness)]
    # only the filters that are set
    filters = {c: v for c, v in (filters or {}).items() if v is not None}
    for column, values in filters.items():
        plot_df = plot_df[plot_df[column].isin(np.atleast_1d(values))]
    # same values on the axes of every subplot; largest ratio on top
    ratios = sorted(plot_df[ratio].unique(), reverse=True)
    turning_gains = sorted(plot_df["FORCE_TURNING_GAIN"].unique())
    # alpha (FORCE_SPEED_GAIN) = ratio * beta, so it differs in every cell
    alphas = pd.DataFrame(
        np.outer(ratios, turning_gains), index=ratios, columns=turning_gains
    )
    alpha_text = "\nα=" + alphas.map("{:g}".format)
    if vmax is None:
        # highest cell over all subplots, so they share one colour scale
        cell_keys = [ratio, "FORCE_TURNING_GAIN"] + ([facet] if facet else [])
        vmax = plot_df.groupby(cell_keys)[scores].agg(aggregate).max().max()

    # one subplot per facet value, up to 4 per row; every score starts a row
    facet_values = sorted(plot_df[facet].unique()) if facet is not None else [None]
    n_cols = min(4, len(facet_values))
    rows_per_score = -(-len(facet_values) // n_cols)  # rounded up
    fig, axes = plt.subplots(
        len(scores) * rows_per_score,
        n_cols,
        figsize=(
            n_cols * (0.6 * len(turning_gains) + 1.5) + 1,
            len(scores) * rows_per_score * (0.6 * len(ratios) + 1) + 0.5,
        ),
        squeeze=False,
        layout="constrained",
    )
    used_axes = []
    for i, score in enumerate(scores):
        score_axes = axes[i * rows_per_score : (i + 1) * rows_per_score].flatten()
        for ax, value in zip(score_axes, facet_values):
            facet_df = plot_df if facet is None else plot_df[plot_df[facet] == value]
            pivot = dict(index=ratio, columns="FORCE_TURNING_GAIN", values=score)
            values = facet_df.pivot_table(**pivot, aggfunc=aggregate).reindex(
                index=ratios, columns=turning_gains
            )
            # number of jobs (with a value of the score) in each cell
            n_jobs = facet_df.pivot_table(**pivot, aggfunc="count").reindex(
                index=ratios, columns=turning_gains
            )
            # cell text: the value, below it alpha and the number of jobs if
            # more than one; pairs that were not run get no text
            n_text = ("\nn=" + n_jobs.map("{:.0f}".format)).where(n_jobs > 1, "")
            cell_text = np.where(
                values.notna(),
                values.map("{:.2f}".format) + alpha_text + n_text,
                "",
            )
            sns.heatmap(
                values,
                vmin=0,
                vmax=vmax,
                cmap=cmap,
                annot=cell_text,
                fmt="",
                annot_kws=dict(size=7),
                cbar=False,
                square=False,
                ax=ax,
            )
            title = AXIS_LABELS.get(score, score)
            if facet is not None:
                title += f", {facet} = {value}"
            ax.set_title(title)
            # axis names once for the whole figure (supxlabel / supylabel)
            ax.set_xlabel("")
            ax.set_ylabel("")
            used_axes.append(ax)
        # grid cells left over when the facet values do not fill the last row
        for ax in score_axes[len(facet_values) :]:
            ax.remove()
    # one colour bar for all subplots (same colour scale)
    fig.colorbar(used_axes[0].collections[0], ax=used_axes)
    fig.supxlabel("FORCE_TURNING_GAIN Beta")
    fig.supylabel("Alpha / Beta ratio (FORCE_ANG_TANG_RATIO)")
    title = []
    if num_bats is not None:
        title.append(f"{num_bats} robots")
    if force_stiffness is not None:
        title.append(f"stiffness {force_stiffness}")
    for column, values in filters.items():
        title.append(f"{column} {values}")
    title.append(f"{aggregate} of the n jobs in each cell")
    fig.suptitle(", ".join(title))
    fig.savefig(output_file, bbox_inches="tight")
    plt.show()


def plot_scores_vs_parameters(summary_df, pareto_df, parameters, output_file):
    """One subplot per optimized parameter, each a seaborn ridge plot with the
    scores on x and one ridge per parameter value on y: for every score its
    own ridge (violin cut to its upper half), every job as a jittered point
    below the ridge, and a line through the means. Saved as a pdf."""
    scores_long_df = summary_df.melt(
        id_vars=parameters,
        value_vars=list(SCORES),
        var_name="score",
        value_name="value",
    )
    scores_long_df["score"] = scores_long_df["score"].map(SCORES)
    palette = dict(zip(SCORES.values(), SCORE_COLORS))
    # height taken by the ridges of one parameter value and by one score's
    # ridge; peak height of each ridge and offset of its points below it
    group_width = 0.9
    slot_width = group_width / len(SCORES)
    ridge_height = 0.8 * slot_width
    rain_offset = 0.12 * slot_width

    # grid with about as many columns as rows
    n_cols = int(np.ceil(np.sqrt(len(parameters))))
    n_rows = int(np.ceil(len(parameters) / n_cols))
    fig, axes = plt.subplots(
        n_rows, n_cols, figsize=(6 * n_cols, 4 * n_rows), squeeze=False
    )
    axes = axes.flatten()
    for ax in axes[len(parameters) :]:
        ax.set_visible(False)
    for ax, parameter in zip(axes, parameters):
        # largest parameter value on top
        order = sorted(summary_df[parameter].unique(), reverse=True)
        common = dict(
            data=scores_long_df,
            x="value",
            y=parameter,
            order=order,
            hue="score",
            hue_order=list(SCORES.values()),
            palette=palette,
            orient="h",
            ax=ax,
            legend=False,
        )

        # ridges: one seaborn violin per score on its own baseline, cut to its
        # upper half and stretched to ridge_height (the categorical y axis
        # points down)
        n_collections = len(ax.collections)
        sns.violinplot(
            **common,
            width=group_width,
            cut=0,
            inner=None,
            density_norm="width",
            linewidth=0,
            alpha=0.3,
        )
        for body in ax.collections[n_collections:]:
            color = body.get_facecolor()[0][:3]
            for path in body.get_paths():
                y = path.vertices[:, 1]
                baseline = (y.min() + y.max()) / 2
                y = np.clip(y, -np.inf, baseline)
                path.vertices[:, 1] = baseline - (baseline - y) * ridge_height / (
                    baseline - y.min()
                )
                ax.hlines(baseline, 0, 1, color=color, linewidth=0.8)
            # outline in the ridge colour
            body.set_edgecolor(color)
            body.set_linewidth(1.2)

        # rain: every job, jittered just below its ridge
        n_collections = len(ax.collections)
        sns.stripplot(**common, dodge=True, jitter=0.02, size=2, alpha=0.4, linewidth=0)
        for points in ax.collections[n_collections:]:
            offsets = points.get_offsets()
            offsets[:, 1] += rain_offset
            points.set_offsets(offsets)

        # mean of each parameter value on its ridge's baseline, connected
        # across the parameter values
        sns.pointplot(
            **common,
            estimator="mean",
            errorbar=None,
            dodge=group_width - slot_width,
            markersize=3,
            linewidth=1.5,
        )

        # down to the last value's bottom slot, up to the first ridge's peak
        ax.set_ylim(len(order) - 0.5, -(group_width - slot_width) / 2 - ridge_height)
        ax.set_xlabel("score")
        ax.set_ylabel(parameter)
        # all scores range 0-1
        ax.set_xlim(0, 1)
        ax.tick_params(axis="y", length=0)
        sns.despine(ax=ax, left=True)

    # one legend for the whole figure
    handles = [Patch(color=color, alpha=0.6) for color in SCORE_COLORS]
    labels = list(SCORES.values())
    fig.legend(
        handles,
        labels,
        loc="upper center",
        ncol=len(SCORES),
        bbox_to_anchor=(0.5, 1.0),
        frameon=False,
    )

    fig.suptitle("Scores vs optimized parameters", y=1.03)
    fig.tight_layout()
    fig.savefig(output_file, bbox_inches="tight")
    plt.show()


def load_optimized_parameters(summary_file, summary_df, config_file=None):
    """Names of the parameters swept in the run (hydra.sweeper.params), without
    their config group prefix (agents.CALL_RATE -> CALL_RATE).

    Read from config_file if given, else from the multirun.yaml Hydra saves in
    the sweep folder (the config the run actually used) if it is next to the
    summary csv, else from DEFAULT_CONFIG_FILE. Parameters that are not
    columns of the summary are skipped."""
    if config_file is None:
        multirun_file = os.path.join(os.path.dirname(summary_file), "multirun.yaml")
        config_file = (
            multirun_file if os.path.exists(multirun_file) else DEFAULT_CONFIG_FILE
        )
    with open(config_file) as file:
        config = yaml.safe_load(file)
    swept = config["hydra"]["sweeper"]["params"] or {}
    parameters = [key.split(".")[-1] for key in swept]

    missing = [p for p in parameters if p not in summary_df.columns]
    if missing:
        print(f"not in the summary csv, skipped: {missing}")
    parameters = [p for p in parameters if p in summary_df.columns]
    print(f"optimized parameters (from {config_file}): {parameters}")
    return parameters


def pareto_mask(objectives):
    """True for every point not dominated by another one.

    Args:
        objectives (ndarray): (n_points, n_objectives), every objective to be
            minimized (negate the ones to maximize).
    """
    is_pareto = np.ones(len(objectives), dtype=bool)
    for i in range(len(objectives)):
        # j dominates i: no worse in every objective, better in at least one
        dominated_by = np.all(objectives <= objectives[i], axis=1) & np.any(
            objectives < objectives[i], axis=1
        )
        is_pareto[i] = not dominated_by.any()
    return is_pareto


if __name__ == "__main__":
    # in a Jupyter kernel sys.argv holds the kernel's own arguments, so only
    # take arguments that look like a csv / yaml file
    csv_args = [arg for arg in sys.argv[1:] if arg.endswith(".csv")]
    yaml_args = [arg for arg in sys.argv[1:] if arg.endswith((".yaml", ".yml"))]
    summary_file = csv_args[0] if csv_args else DEFAULT_SUMMARY_FILE
    config_file = yaml_args[0] if yaml_args else None
    summary_df = pd.read_csv(summary_file)
    summary_df = summary_df.dropna(
        subset=["interbat collision total", POLARIZATION_KEY]
    )
    optimized_parameters = load_optimized_parameters(
        summary_file, summary_df, config_file
    )

    # per second of the run: runs stop by distance (DISTANCE_CAP), so they
    # last different times and SIM_DURATION is not their length; duration is
    # saved in frames (one per TIME_STEP)
    summary_df["collision rate"] = summary_df["interbat collision total"] / (
        summary_df["duration"] * summary_df["TIME_STEP"]
    )
    # # scaled to 0-1 by the worst job, to compare with the polarization scores
    # summary_df["normalized collision rate"] = (
    #     summary_df["collision rate"] / summary_df["collision rate"].max()
    # )
    # duration is saved in frames (one per TIME_STEP)
    summary_df["duration (min)"] = (
        summary_df["duration"] * summary_df["TIME_STEP"] / 60
    ).round(2)
    collision = summary_df["collision rate"].to_numpy()
    polarization = summary_df[POLARIZATION_KEY].to_numpy()
    global_polarization = summary_df[GLOBAL_POLARIZATION_KEY].to_numpy()

    # 2d front (the two optimized objectives) for the static plot
    pareto_2d = pareto_mask(np.column_stack([collision, -polarization]))
    pareto_2d_df = summary_df[pareto_2d].sort_values("collision rate")

    # 3d front: minimize collision, maximize local and global polarization
    summary_df["pareto"] = pareto_mask(
        np.column_stack([collision, -polarization, -global_polarization])
    )
    pareto_df = summary_df[summary_df["pareto"]].sort_values("collision rate")

    print(
        pareto_df[
            ["job id", "collision rate", POLARIZATION_KEY, GLOBAL_POLARIZATION_KEY]
            + optimized_parameters
        ].to_string(index=False)
    )
    pareto_df.to_csv(summary_file.replace(".csv", "_pareto.csv"), index=False)

    # fig, ax = plt.subplots()
    # ax.scatter(collision, polarization, alpha=0.4, color="gray", label="All jobs")
    # ax.plot(
    #     pareto_2d_df["collision rate"],
    #     pareto_2d_df[POLARIZATION_KEY],
    #     "o-",
    #     color="red",
    #     label="Pareto front",
    # )
    # ax.set_xlabel("Interbat collision rate (collisions / s)")
    # ax.set_ylabel("Mean local polarization (range 1.0)")
    # ax.set_title("Pareto Front")
    # ax.legend()
    # ax.set_box_aspect(1)

    # plt.savefig(
    #     summary_file.replace(".csv", "_pareto.pdf"), dpi=150, bbox_inches="tight"
    # )
    # # plt.show()

    # plot_interactive_pareto(
    #     summary_df,
    #     pareto_df,
    #     optimized_parameters,
    #     summary_file.replace(".csv", "_pareto.html"),
    # )
    # plot_pareto_per_group_size(
    #     summary_df,
    #     optimized_parameters,
    #     summary_file.replace(".csv", "_pareto_per_group_size.html"),
    # )
    # plot_custom_axes(
    #     summary_df,
    #     optimized_parameters,
    #     CUSTOM_X,
    #     CUSTOM_Y,
    #     CUSTOM_Z,
    #     color=CUSTOM_COLOR,
    #     symbol=CUSTOM_SYMBOL,
    #     output_file=summary_file.replace(".csv", "_custom_axes.html"),
    # # )
    # plot_scores_vs_parameters(
    #     summary_df,
    #     pareto_df,
    #     optimized_parameters,
    #     summary_file.replace(".csv", "_scores_vs_parameters.pdf"),
    # )

    # file-name part for the heatmap filters that are set: their values only,
    # e.g. "_96_105-108" (attraction 96, repulsion 105 and 108)
    filter_name = "".join(
        "_" + "-".join(str(v) for v in np.atleast_1d(values))
        for values in HEATMAP_FILTERS.values()
        if values is not None
    )
    local_polarization_keys = [
        # "mean local polarization, range 0.5",
        # POLARIZATION_KEY,
        "mean local polarization, range 1.5",
    ]
    plot_score_heatmap(
        summary_df,
        summary_file.replace(
            ".csv",
            f"_local_pol_heatmap_{HEATMAP_AGGREGATE}_{local_polarization_keys[0]}{filter_name}.pdf",
        ),
        local_polarization_keys,
        HEATMAP_NUM_BATS,
        HEATMAP_FORCE_STIFFNESS,
        facet=HEATMAP_FACET,
        aggregate=HEATMAP_AGGREGATE,
        filters=HEATMAP_FILTERS,
    )
    # same heatmap for milling, in its own figure
    plot_score_heatmap(
        summary_df,
        summary_file.replace(
            ".csv", f"_milling_heatmap_{HEATMAP_AGGREGATE}{filter_name}.pdf"
        ),
        [MILLING_KEY],
        HEATMAP_NUM_BATS,
        HEATMAP_FORCE_STIFFNESS,
        facet=HEATMAP_FACET,
        aggregate=HEATMAP_AGGREGATE,
        filters=HEATMAP_FILTERS,
    )
    # inter-robot collisions (per s, scaled 0-1 by the worst job), own figure
    plot_score_heatmap(
        summary_df,
        summary_file.replace(
            ".csv", f"_collision_heatmap_{HEATMAP_AGGREGATE}{filter_name}.pdf"
        ),
        ["collision rate"],
        HEATMAP_NUM_BATS,
        HEATMAP_FORCE_STIFFNESS,
        facet=HEATMAP_FACET,
        aggregate=HEATMAP_AGGREGATE,
        filters=HEATMAP_FILTERS,
        # reversed: dark = many collisions (bad), as in the other figures
        cmap="viridis_r",
        vmax=None,
    )

    plot_score_heatmap(
        summary_df,
        summary_file.replace(
            ".csv", f"_global_pol_heatmap_{HEATMAP_AGGREGATE}{filter_name}.pdf"
        ),
        [GLOBAL_POLARIZATION_KEY],
        HEATMAP_NUM_BATS,
        HEATMAP_FORCE_STIFFNESS,
        facet=HEATMAP_FACET,
        aggregate=HEATMAP_AGGREGATE,
        filters=HEATMAP_FILTERS,
    )
    # order scores, one figure each
    for score, vmax in ORDER_SCORES.items():
        if score not in summary_df:
            print(f"not in the summary csv, skipped (see add_order_scores.py): {score}")
            continue
        plot_score_heatmap(
            summary_df,
            summary_file.replace(
                ".csv", f"_heatmap_{HEATMAP_AGGREGATE}_{score}{filter_name}.pdf"
            ),
            [score],
            HEATMAP_NUM_BATS,
            HEATMAP_FORCE_STIFFNESS,
            facet=HEATMAP_FACET,
            aggregate=HEATMAP_AGGREGATE,
            filters=HEATMAP_FILTERS,
            vmax=vmax,
        )

    # plot_score_heatmap(
    #     summary_df,
    #     summary_file.replace(".csv", "_score_heatmap_ratio.pdf"),
    #     HEATMAP_SCORE,
    #     HEATMAP_NUM_BATS,
    #     HEATMAP_FORCE_STIFFNESS,
    # )
