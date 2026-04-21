"""
Lab 8 - ACO TSP Streamlit App
Visualizes AS, Elitist AS, and Rank-Based AS comparison
"""

import streamlit as st
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import time

from aco_tsp import (
    run_comparison,
    DEFAULT_DISTANCE_MATRIX,
    INITIAL_PHEROMONE,
)

# ─── Page config ─────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Lab 8 | ACO TSP",
    page_icon="🐜",
    layout="wide",
)

st.title("🐜 Lab 8 — Ant Colony Optimization: TSP")
st.caption("Ant System (AS) · Elitist AS (EAS) · Rank-Based AS (ASrank)")

# ─── Sidebar: parameters ─────────────────────────────────────────────────────
with st.sidebar:
    st.header("⚙️ Parameters")

    n_ants       = st.slider("Number of Ants",       5, 30, 10)
    n_iterations = st.slider("Iterations",           20, 300, 100)
    alpha        = st.slider("α (pheromone weight)", 0.5, 3.0, 1.0, 0.1)
    beta         = st.slider("β (heuristic weight)", 1.0, 8.0, 5.0, 0.5)
    rho          = st.slider("ρ (evaporation rate)", 0.1, 0.9, 0.5, 0.05)
    elitist_w    = st.slider("Elitist weight (e)",   1, 10, 5)
    rank_w       = st.slider("Rank window (w)",      2, 10, 6)
    init_pher    = st.number_input("Initial pheromone", value=INITIAL_PHEROMONE,
                                   min_value=0.001, max_value=1.0, step=0.01,
                                   format="%.3f")
    seed         = st.number_input("Random seed", value=42, min_value=0)

    st.divider()
    st.subheader("📐 Distance Matrix")
    st.caption("Edit any cell (10×10). Diagonal must be 0.")

# ─── Distance matrix editor ──────────────────────────────────────────────────
n_cities = 10
default_df = pd.DataFrame(
    DEFAULT_DISTANCE_MATRIX,
    columns=[f"C{i+1}" for i in range(n_cities)],
    index=[f"C{i+1}" for i in range(n_cities)],
)

with st.expander("✏️ Edit Distance Matrix", expanded=False):
    edited_df = st.data_editor(default_df, use_container_width=True)

try:
    dist_matrix = edited_df.values.astype(float)
    # Symmetrise
    dist_matrix = (dist_matrix + dist_matrix.T) / 2
    np.fill_diagonal(dist_matrix, 0)
except Exception:
    st.error("Invalid matrix — using default.")
    dist_matrix = DEFAULT_DISTANCE_MATRIX.copy()

# ─── Run button ──────────────────────────────────────────────────────────────
if st.button("▶️ Run All Algorithms", type="primary", use_container_width=True):
    with st.spinner("Running AS, EAS, ASrank …"):
        results = run_comparison(
            dist_matrix=dist_matrix,
            n_ants=n_ants,
            n_iterations=n_iterations,
            alpha=alpha,
            beta=beta,
            rho=rho,
            elitist_weight=elitist_w,
            w=rank_w,
            init_pheromone=init_pher,
            seed=int(seed),
        )
    st.session_state["results"] = results
    st.session_state["dist_matrix"] = dist_matrix

# ─── Display results ─────────────────────────────────────────────────────────
if "results" in st.session_state:
    results     = st.session_state["results"]
    dist_matrix = st.session_state["dist_matrix"]

    algo_colors = {"AS": "#4C9BE8", "EAS": "#F4845F", "ASrank": "#57CC99"}

    # ── Metric cards ─────────────────────────────────────────────────────────
    st.subheader("📊 Summary")
    cols = st.columns(3)
    best_overall = min(r["best_length"] for r in results.values())

    for col, (algo, res) in zip(cols, results.items()):
        delta_str = ""
        if res["best_length"] == best_overall:
            delta_str = "🏆 Best"
        with col:
            st.markdown(
                f"<div style='border-left: 4px solid {algo_colors[algo]};"
                f"padding: 10px 14px; border-radius: 6px;'>"
                f"<b style='font-size:1.1rem'>{algo}</b><br>"
                f"<span style='font-size:1.6rem; font-weight:700'>"
                f"{res['best_length']}</span>"
                f"<span style='font-size:0.85rem; margin-left:6px; color:gray'>"
                f"{delta_str}</span><br>"
                f"<small>Tour: {' → '.join(map(str, res['best_tour']))} → "
                f"{res['best_tour'][0]}</small><br>"
                f"<small>⏱ {res['time_sec']} s</small>"
                f"</div>",
                unsafe_allow_html=True,
            )

    st.divider()

    # ── Convergence plot ─────────────────────────────────────────────────────
    st.subheader("📈 Convergence — Best Tour Length per Iteration")
    fig, ax = plt.subplots(figsize=(10, 4))
    fig.patch.set_facecolor("#0E1117")
    ax.set_facecolor("#0E1117")

    for algo, res in results.items():
        ax.plot(res["history"], label=algo, color=algo_colors[algo], linewidth=2)

    ax.set_xlabel("Iteration", color="white")
    ax.set_ylabel("Best Tour Length", color="white")
    ax.tick_params(colors="white")
    ax.spines["bottom"].set_color("#444")
    ax.spines["left"].set_color("#444")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(facecolor="#1c1c1e", labelcolor="white")
    st.pyplot(fig)
    plt.close(fig)

    st.divider()

    # ── Side-by-side tour path plots ─────────────────────────────────────────
    st.subheader("🗺️ Best Tour Path (each algorithm)")

    # Simple circular city layout for visual
    angles = np.linspace(0, 2 * np.pi, n_cities, endpoint=False)
    city_pos = np.column_stack([np.cos(angles), np.sin(angles)])

    fig2, axes = plt.subplots(1, 3, figsize=(14, 5))
    fig2.patch.set_facecolor("#0E1117")

    for ax, (algo, res) in zip(axes, results.items()):
        ax.set_facecolor("#0E1117")
        ax.set_title(algo, color=algo_colors[algo], fontsize=13, fontweight="bold")

        # Draw all edges faintly
        for i in range(n_cities):
            for j in range(i + 1, n_cities):
                ax.plot(
                    [city_pos[i, 0], city_pos[j, 0]],
                    [city_pos[i, 1], city_pos[j, 1]],
                    color="#2a2a2a", linewidth=0.5, zorder=1,
                )

        # Draw tour edges
        tour_0indexed = [c - 1 for c in res["best_tour"]]
        for step in range(n_cities):
            a = tour_0indexed[step]
            b = tour_0indexed[(step + 1) % n_cities]
            ax.annotate(
                "",
                xy=city_pos[b],
                xytext=city_pos[a],
                arrowprops=dict(
                    arrowstyle="-|>",
                    color=algo_colors[algo],
                    lw=1.8,
                ),
                zorder=3,
            )

        # Draw city nodes
        ax.scatter(city_pos[:, 0], city_pos[:, 1],
                   s=120, color="white", zorder=4, edgecolors="#555")
        for i, (x, y) in enumerate(city_pos):
            ax.text(x * 1.15, y * 1.15, f"C{i+1}",
                    color="white", ha="center", va="center", fontsize=8)

        ax.set_xlim(-1.4, 1.4)
        ax.set_ylim(-1.4, 1.4)
        ax.axis("off")
        ax.set_aspect("equal")
        ax.text(0, -1.35,
                f"Length: {res['best_length']}  |  Time: {res['time_sec']}s",
                color="gray", ha="center", fontsize=8)

    plt.tight_layout()
    st.pyplot(fig2)
    plt.close(fig2)

    st.divider()

    # ── Comparison table ─────────────────────────────────────────────────────
    st.subheader("🔍 Detailed Comparison Table")

    rows = []
    for algo, res in results.items():
        rows.append({
            "Algorithm":   algo,
            "Best Length": res["best_length"],
            "Time (s)":    res["time_sec"],
            "Best Tour":   " → ".join(map(str, res["best_tour"])),
            "Pheromone Deposit": {
                "AS":     "All ants equally",
                "EAS":    "All ants + extra for best-so-far",
                "ASrank": "Top (w−1) ants weighted by rank + best-so-far",
            }[algo],
            "Complexity": {
                "AS":     "O(m·n²) per iteration",
                "EAS":    "O(m·n² + n) per iteration",
                "ASrank": "O(m·n²·log m + n) per iteration",
            }[algo],
        })

    cmp_df = pd.DataFrame(rows).set_index("Algorithm")
    st.dataframe(cmp_df, use_container_width=True)

    # ── Time bar chart ────────────────────────────────────────────────────────
    st.subheader("⏱ Execution Time Comparison")
    fig3, ax3 = plt.subplots(figsize=(6, 3))
    fig3.patch.set_facecolor("#0E1117")
    ax3.set_facecolor("#0E1117")

    algos  = list(results.keys())
    times  = [results[a]["time_sec"] for a in algos]
    colors = [algo_colors[a] for a in algos]
    bars = ax3.bar(algos, times, color=colors, width=0.4)
    ax3.bar_label(bars, fmt="%.4f s", color="white", fontsize=9, padding=3)
    ax3.set_ylabel("Seconds", color="white")
    ax3.tick_params(colors="white")
    ax3.spines["top"].set_visible(False)
    ax3.spines["right"].set_visible(False)
    ax3.spines["bottom"].set_color("#444")
    ax3.spines["left"].set_color("#444")
    st.pyplot(fig3)
    plt.close(fig3)

else:
    st.info("👈 Set parameters in the sidebar, then click **Run All Algorithms**.")
    st.markdown("""
    ### What each algorithm does

    | Algorithm | Key Idea |
    |-----------|----------|
    | **AS** (Ant System) | All ants deposit pheromone proportional to tour quality |
    | **EAS** (Elitist AS) | Same as AS + extra reinforcement for best-so-far tour |
    | **ASrank** (Rank-Based AS) | Only top *w−1* ants + best-so-far deposit; weight decreases with rank |
    """)
