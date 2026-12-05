"""Visual summary of which column of Table 1 matches which column of Table 2.

Left panel : bipartite diagram (columns of Table 1 on the left, Table 2 on the right). Line width = combined score,
             solid green = joinable, dashed grey = candidate that failed the verdict.
Right panel: heatmap of the same scores, with a check mark on joinable cells.
"""
import json
import os

from src import config  # noqa: E402

GREEN, GREY = "#2e7d32", "#9e9e9e"


def _ok(m) -> bool:
    """Green in the plots = a confirmed join OR a name/dtype mapping whose data could not be compared."""
    return bool(m.get("is_mapping", m.get("is_joinable")))


def formatTable(matches: list, limit: int = None) -> str:
    if not matches:
        return "No candidate pairs."
    limit = config.CONSOLE_MAX_ROWS if limit is None else limit
    hidden = max(0, len(matches) - limit)
    matches = matches[:limit]
    rows = [("Table 1 column", "Table 2 column", "schema", "value", "final", "status", "reason")]
    for m in matches:
        rows.append((m["col_a"], m["col_b"], f"{m['schema_score']:.2f}",
                     f"{m['value_score']:.2f}" if m.get("value_evidence", "ok") == "ok" else "n/a",
                     f"{m['final_score']:.2f}", {"JOIN": "JOIN", "MAP_ONLY": "MAP_ONLY"}.get(m.get("status"), "no"), m["reason"]))
    widths = [max(len(str(r[i])) for r in rows) for i in range(6)]
    out = []
    for r in rows:
        out.append("  ".join(str(r[i]).ljust(widths[i]) for i in range(6)) + "  " + str(r[6]))
    if hidden:
        out.append(f"... {hidden} more pair(s) in join_result.json")
    return "\n".join(out)


def renderMatches(matches: list, profile1: dict, profile2: dict, outPath: str) -> str:
    import matplotlib

    matplotlib.use("Agg")  # headless; imported lazily so nothing from matplotlib loads unless the plot is enabled
    import matplotlib.pyplot as plt
    import numpy as np
    from matplotlib.lines import Line2D
    from matplotlib.patches import Rectangle

    total = len(matches)
    # Only the best pairs are drawn: the figure size grows with what is drawn, and hundreds of pairs need GBs of memory.
    matches = sorted(matches, key=lambda m: (not _ok(m), -m["final_score"], m["col_a"], m["col_b"]))[: config.PLOT_MAX_PAIRS]
    nA = len({m["col_a"] for m in matches})
    nB = len({m["col_b"] for m in matches})
    fig = plt.figure(figsize=(min(24, max(12, 4 + 0.5 * nB)), min(24, max(5, 0.4 * max(nA, nB) + 3))))
    if not matches:
        fig.text(0.5, 0.5, "No candidate column pairs were found", ha="center", va="center", fontsize=16)
        fig.savefig(outPath, dpi=config.PLOT_DPI, bbox_inches="tight")
        plt.close(fig)
        return outPath

    colsA = [c for c in profile1["columns"] if any(m["col_a"] == c for m in matches)]
    firstA = {c: i for i, c in enumerate(colsA)}
    colsB = sorted({m["col_b"] for m in matches}, key=lambda b: (min(firstA.get(m["col_a"], 999) for m in matches if m["col_b"] == b), b))
    yA = {c: len(colsA) - 1 - i for i, c in enumerate(colsA)}
    yB = {c: len(colsB) - 1 - i for i, c in enumerate(colsB)}
    top = max(len(colsA), len(colsB))

    gs = fig.add_gridspec(1, 2, width_ratios=[1.25, 1], wspace=0.25)

    # ---- bipartite panel
    ax = fig.add_subplot(gs[0])
    ax.set_xlim(0, 1)
    ax.set_ylim(-1, top)
    ax.axis("off")
    ax.set_title("Column matches", fontsize=13, weight="bold")
    for m in sorted(matches, key=lambda m: _ok(m)):  # draw joinable lines last (on top)
        x0, x1, y0, y1 = 0.32, 0.68, yA[m["col_a"]], yB[m["col_b"]]
        ax.plot([x0, x1], [y0, y1], color=GREEN if _ok(m) else GREY,
                lw=(1 + 5 * m["final_score"]) if _ok(m) else (0.8 + 1.5 * m["final_score"]), ls="-" if _ok(m) else (0, (4, 3)),
                alpha=0.9 if _ok(m) else 0.7, solid_capstyle="round", zorder=2)
        ax.text((x0 + x1) / 2, (y0 + y1) / 2, f"{m['final_score']:.2f}", ha="center", va="center", fontsize=8,
                bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.85), zorder=3)
    for c, y in yA.items():
        ax.text(0.30, y, f"{c}  ({profile1['columns'][c]['dtype']})", ha="right", va="center", fontsize=10)
        ax.plot([0.32], [y], "o", color="#37474f", zorder=4)
    for c, y in yB.items():
        ax.text(0.70, y, f"{c}  ({profile2['columns'][c]['dtype']})", ha="left", va="center", fontsize=10)
        ax.plot([0.68], [y], "o", color="#37474f", zorder=4)
    ax.text(0.30, top - 0.2, "Table 1", ha="right", weight="bold", fontsize=11)
    ax.text(0.70, top - 0.2, "Table 2", ha="left", weight="bold", fontsize=11)
    ax.legend(handles=[Line2D([0], [0], color=GREEN, lw=3, label="joinable / mapped"),
                       Line2D([0], [0], color=GREY, lw=2, ls="--", label="candidate, rejected")],
              loc="lower center", frameon=False, ncol=2, fontsize=9)

    # ---- heatmap panel
    ax2 = fig.add_subplot(gs[1])
    grid = np.full((len(colsA), len(colsB)), np.nan)
    for m in matches:
        grid[colsA.index(m["col_a"]), colsB.index(m["col_b"])] = m["final_score"]
    im = ax2.imshow(np.ma.masked_invalid(grid), cmap="YlGn", vmin=0, vmax=1, aspect="auto")
    ax2.set_xticks(range(len(colsB)))
    ax2.set_xticklabels(colsB, rotation=40, ha="right", fontsize=9)
    ax2.set_yticks(range(len(colsA)))
    ax2.set_yticklabels(colsA, fontsize=9)
    ax2.set_title(f"Combined score ({config.SCORE_WEIGHT_SCHEMA} schema + {config.SCORE_WEIGHT_VALUE} value)", fontsize=13, weight="bold")
    for m in matches:
        i, j = colsA.index(m["col_a"]), colsB.index(m["col_b"])
        ax2.text(j, i, f"{m['final_score']:.2f}" + ("\n✓" if _ok(m) else ""), ha="center", va="center",
                 fontsize=9, weight="bold" if _ok(m) else "normal")
        if _ok(m):
            ax2.add_patch(Rectangle((j - 0.5, i - 0.5), 1, 1, fill=False, ec=GREEN, lw=2.5))
    ax2.set_xticks(np.arange(-0.5, len(colsB), 1), minor=True)
    ax2.set_yticks(np.arange(-0.5, len(colsA), 1), minor=True)
    ax2.grid(which="minor", color="#e0e0e0", lw=0.8)
    ax2.tick_params(which="both", length=0)
    fig.colorbar(im, ax=ax2, fraction=0.04, pad=0.03)

    best = next((m for m in matches if _ok(m)), None)
    note = f"   (best {len(matches)} of {total} pairs)" if total > len(matches) else ""
    fig.suptitle("Join candidates: Table 1 ↔ Table 2" + (f"   |   best: {best['col_a']} ↔ {best['col_b']}" if best else "   |   no joinable pair") + note,
                 fontsize=15, weight="bold", y=1.0)
    fig.savefig(outPath, dpi=config.PLOT_DPI, bbox_inches="tight")
    plt.close(fig)
    return outPath


def renderReport(state: dict, outDir: str) -> dict:
    os.makedirs(outDir, exist_ok=True)
    matches = state.get("finalMatches", [])
    jsonPath = os.path.join(outDir, "join_result.json")
    with open(jsonPath, "w", encoding="utf-8") as fh:  # first: the results must survive even if the plot fails
        json.dump({
            "table1": state["table1Path"], "table2": state["table2Path"],
            "profile_from_cache": {"table1": state["profile1"].get("from_cache"), "table2": state["profile2"].get("from_cache")},
            "coverage": state.get("coverage"),
            "matches": matches,
            "warnings": state.get("warnings", []),
        }, fh, indent=2, ensure_ascii=False, default=str)
    if not config.PLOT_ENABLED:
        return {"image": None, "json": jsonPath}
    try:
        png = renderMatches(matches, state["profile1"], state["profile2"], os.path.join(outDir, "join_matches.png"))
        return {"image": png, "json": jsonPath}
    except Exception as e:  # MemoryError, bad glyph, ... a plotting problem must never lose or kill the run
        import matplotlib.pyplot as plt

        plt.close("all")
        print(f"[report] plot skipped ({type(e).__name__}: {e}); results are in {jsonPath}")
        return {"image": None, "json": jsonPath}
