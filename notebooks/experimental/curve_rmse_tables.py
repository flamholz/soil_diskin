"""Print original-data curve errors in bins of rescaled labeling time."""

import pandas as pd
from matplotlib.figure import Figure


def add_bin_tables(pdf, bins):
    """Append one landscape page for each binning method to an open PdfPages."""
    original = bins.loc[bins.panel.eq("Original data")]
    for method, heading in (("fixed_width", "Fixed-width bins"), ("equal_count", "Equal-count bins")):
        selected = original.loc[original.method.eq(method)]
        figure = Figure(figsize=(11.7, 6.7))
        figure.text(.06, .93, f"{heading}  |  RMSE by rescaled labeling time",
                    fontsize=20, weight="bold", va="center")
        figure.text(.06, .855, "Original data   ·   RMSE in units of new-carbon fraction",
                    fontsize=12, color="#394958")
        max_bins = selected.groupby("model")["bin"].nunique().max()
        for ax, model in zip(figure.subplots(1, 2), ("FL", "LN"), strict=True):
            rows = selected.loc[selected.model.eq(model)].set_index("bin", verify_integrity=True).sort_index()
            ax.set_axis_off()
            ax.set_title(model, fontsize=16, weight="bold", loc="left", pad=10, color="#253849")
            body = []
            for number, row in rows.iterrows():
                opening = "[" if method == "fixed_width" or number == rows.index[0] else "("
                closing = ")" if method == "fixed_width" else "]"
                digits = "g" if method == "fixed_width" else ".4f"
                interval = f"{opening}{row.left:{digits}}, {row.right:{digits}}{closing}".replace("-", "−")
                error = f"{row.rmse:.4f}" if row.n and pd.notna(row.rmse) else "—"
                body.append([str(number), interval, f"{int(row.n):,}", error])
            height = (len(rows) + 1) / (max_bins + 1)
            table = ax.table(cellText=body, colLabels=["Bin", "Interval", "n", "RMSE"],
                             colWidths=[.13, .48, .14, .25], cellLoc="center",
                             bbox=(0, 1 - height, 1, height))
            table.auto_set_font_size(False)
            table.set_fontsize(11)
            for (i, _), cell in table.get_celld().items():
                cell.set_linewidth(0)
                if i == 0:
                    cell.set_facecolor("#e0e7ec")
                    cell.set_text_props(weight="bold", color="#293c4c")
                elif i % 2 == 0:
                    cell.set_facecolor("#f0f3f5")
        figure.subplots_adjust(left=.06, right=.94, top=.737, bottom=.08, wspace=.12)
        pdf.savefig(figure)
