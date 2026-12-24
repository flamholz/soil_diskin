import matplotlib.pyplot as plt
import numpy as np
from mpl_toolkits.axes_grid1 import make_axes_locatable
from matplotlib.offsetbox import AnchoredText

AX_FACECOLOR = '#E3DCD0'

# Style and useful function definitions.
def titlebox(
    ax, text, color, bgcolor=None, size=8, boxsize=0.1, pad=0.05, loc=10, **kwargs
):
    """Sets a colored box about the title with the width of the plot"""
    boxsize=str(boxsize * 100)  + '%'
    divider = make_axes_locatable(ax)
    cax = divider.append_axes("top", size=boxsize, pad=pad)
    cax.get_xaxis().set_visible(False)
    cax.get_yaxis().set_visible(False)
    cax.spines["top"].set_visible(False)
    cax.spines["right"].set_visible(False)
    cax.spines["bottom"].set_visible(False)
    cax.spines["left"].set_visible(False)

    plt.setp(cax.spines.values(), color=color)
    if bgcolor != None:
        cax.set_facecolor(bgcolor)
    else:
        cax.set_facecolor("white")
    at = AnchoredText(text, loc=loc, frameon=False, prop=dict(size=size, color=color))
    cax.add_artist(at)


def ylabelbox(ax, text, color, bgcolor=None, size=6, boxsize=0.1, pad=0.05, **kwargs):
    """Sets a colored box about the title with the width of the plot"""
    boxsize=str(boxsize * 100)  + '%'
    divider = make_axes_locatable(ax)
    cax = divider.append_axes("left", size=boxsize, pad=pad)
    cax.get_xaxis().set_visible(False)
    cax.get_yaxis().set_visible(False)
    cax.spines["top"].set_visible(True)
    cax.spines["right"].set_visible(True)
    plt.setp(cax.spines.values(), color=color)
    if bgcolor != None:
        cax.set_facecolor(bgcolor)
    else:
        cax.set_facecolor("white")

    at = AnchoredText(
        text,
        loc=10,
        frameon=False,
        prop=dict(rotation="vertical", size=size, color=color),
    )
    cax.add_artist(at)

def scenario_yerr(central, scenarios):
    """Arms of the error bars that show each prediction's stock scenarios, for Axes.errorbar's yerr.

    A bar spans the lowest to the highest of the central prediction and its scenarios' predictions, so both of
    its ends are predictions a fit gave and the marker sits on it (decision note 0009). The scenarios may both
    lie on one side of the center, and the low-stock one may be the higher: never pass their distances from the
    center as the lower and the upper arm. A scenario that is missing (not finite) is left out; with none, both
    arms are zero.

    central: n values. scenarios: n rows, one column per scenario. Returns a (2, n) array: below, above.
    """
    central, scenarios = np.asarray(central, dtype=float), np.asarray(scenarios, dtype=float)
    values = np.column_stack([central, np.where(np.isfinite(scenarios), scenarios, central[:, None])])
    return np.vstack([central - values.min(axis=1), values.max(axis=1) - central])


def color_palette():
    """
    Returns a dictionary of the PBOC color palette
    """
    return {'green': '#7AA974', 'light_green': '#BFD598',
            'pale_green': '#DCECCB', 'yellow': '#EAC264',
            'light_yellow': '#F3DAA9', 'pale_yellow': '#FFEDCE',
            'blue': '#738FC1', 'light_blue': '#A9BFE3',
            'pale_blue': '#C9D7EE', 'red': '#D56C55', 'light_red': '#E8B19D',
            'pale_red': '#F1D4C9', 'purple': '#AB85AC',
            'orange': '#f97306', 'dark_orange': '#c65102',
            'light_purple': '#D4C2D9', 'dark_green':'#7E9D90', 'dark_brown':'#905426',
            'dark_blue': '#535D87', 'dark_grey': '#363737', 'light_grey': '#D3D3D3',
            'dark_purple': '#887191'}

