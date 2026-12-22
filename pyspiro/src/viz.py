"""
Visualization utilities for lung function reference equations.

Provides functions for generating centile (percentile) curves that illustrate
reference populations across age ranges.
"""

import re

import numpy as np
import pandas as pd

from .reference import _warn_caller


def _default_age_range(equation, sex, parameter):
    """The age range of the equation for this sex and parameter."""
    age_range = equation.age_range(sex, parameter)
    if age_range is None:
        raise ValueError(f"{type(equation).__name__} declares no age range; pass age_range=(min, max).")
    return age_range


def _centile_curve(equation, sex, height, parameter, ethnicity, weight, ages, z):
    """
    Return the centile at z-score ``z`` for each age, as a numpy array.

    Ages the equation cannot score come back as np.nan so the curve breaks
    rather than being drawn through a gap.
    """
    values = [equation._value_at_z(z, sex, age, height, ethnicity, weight, parameter) for age in ages]
    return np.asarray([np.nan if pd.isna(v) else v for v in values], dtype=float)


def _centile_curves(equation, sex, height, parameter, ethnicity, weight, ages, percentiles):
    """
    Return {percentile: values} for the percentiles the equation provides, and
    warn about the others: not every publication gives a distribution.
    """
    from scipy import stats

    if equation.Ethnicity is not None and ethnicity is None:
        raise TypeError(f"{type(equation).__name__} needs an ethnicity; pass ethnicity= (one of "
                        f"{', '.join(f'{e.value} = {e.name}' for e in equation.Ethnicity)}).")

    curves = {p: _centile_curve(equation, sex, height, parameter, ethnicity, weight, ages,
                                stats.norm.ppf(p / 100.0)) for p in percentiles}
    missing = [p for p, values in curves.items() if np.isnan(values).all()]
    if missing:
        hint = ""
        if weight is None and equation.Parameters(parameter).name in equation._WEIGHT_PARAMETERS:
            hint = "; this parameter may need weight="
        _warn_caller(f"{type(equation).__name__} provides no {', '.join(_ordinal(p) for p in missing)} percentile of "
                     f"{equation.Parameters(parameter).name} for sex={sex}, height={height}{hint}", UserWarning)
    return {p: values for p, values in curves.items() if p not in missing}


def _ordinal(number):
    """1 -> '1st', 2.5 -> '2.5th', 11 -> '11th'."""
    suffix = "th"
    if number == int(number) and int(number) % 100 not in (11, 12, 13):
        suffix = {1: "st", 2: "nd", 3: "rd"}.get(int(number) % 10, "th")
    return f"{number}{suffix}"


def _parameter_label(equation, parameter):
    """Readable name of a parameter, e.g. 'pre-BD FEV1/FVC', 'RV/TLC', 'FEF25-75', 'KCO'."""
    name = equation.Parameters(parameter).name
    prefix = ""
    for marker, text in (("pre_BD_", "pre-BD "), ("post_BD_", "post-BD ")):
        if name.startswith(marker):
            prefix, name = text, name[len(marker):]
    name = re.sub(r"_(PCT|SI|trad)$", "", name)
    suffix = ""
    if name.endswith("_LLN"):
        name, suffix = name[:-len("_LLN")], " LLN"
    elif name.endswith("_WT"):
        name, suffix = name[:-len("_WT")], " (weight model)"
    name = re.sub(r"(?<=\w)_?(FVC|FEV6|TLC)$", r"/\1", name)      # ratios
    name = re.sub(r"^FEF(25|75)_?(75|85)", r"FEF\1-\2", name)
    name = re.sub(r"^FEV0(5|75)", r"FEV0.\1", name)
    return prefix + name.replace("_", " ") + suffix


def _axis_label(equation, parameter):
    """Parameter name and unit for the y-axis, e.g. 'TLC (L)' or 'R10 (kPa·s/L)'."""
    unit = equation.unit(parameter).replace("*", "·")
    return f"{_parameter_label(equation, parameter)} ({unit})"


def _patient_label(equation, sex, height, parameter, weight):
    """'Male, 175 cm', with the weight if the parameter depends on it."""
    label = f"{'Male' if sex == 1 else 'Female'}, {height} cm"
    if weight is not None and equation.Parameters(parameter).name in equation._WEIGHT_PARAMETERS:
        label += f", {weight} kg"
    return label


def _styles(percentiles):
    """({percentile: color}, {percentile: linestyle}); fixed for the standard percentiles."""
    standard_colors = {5: "#d62728", 25: "#ff7f0e", 50: "#2ca02c", 75: "#1f77b4", 95: "#9467bd"}
    standard_linestyles = {5: "--", 25: "--", 50: "-", 75: "--", 95: "--"}
    try:
        import matplotlib
        cmap = matplotlib.colormaps['viridis']   # matplotlib >= 3.6
    except (AttributeError, KeyError):
        import matplotlib.cm as cm               # older matplotlib
        cmap = cm.get_cmap('viridis')
    low = min(percentiles, default=0)
    spread = max(percentiles, default=0) - low
    colors = {p: standard_colors.get(p) or cmap((p - low) / spread if spread else 0.5) for p in percentiles}
    return colors, {p: standard_linestyles.get(p, "-") for p in percentiles}


def plot_centile_curves(
    equation,
    sex,
    height,
    parameter,
    ethnicity=None,
    age_range=None,
    percentiles=None,
    title=None,
    figsize=(12, 7),
    ax=None,
    weight=None,
):
    """
    Plot predicted percentile curves for a lung function parameter.

    Generates a matplotlib figure showing the 5th, 25th, 50th, 75th, and 95th
    percentile curves across the age range supported by the equation. Useful for
    visualizing reference populations in clinical papers and presentations.

    Works for every equation class and parameter: spirometry, lung volumes,
    diffusion, oscillometry and multiple breath washout. Equations that publish
    no distribution have fewer curves -- SCHULZ_2013 the 5th, 50th and 95th
    percentile, others the predicted value (50th) and possibly the LLN (5th).
    Percentiles that are not available are left out with a UserWarning.

    Args:
        equation: A pyspiro equation instance (e.g., GLI_2012(), BOWERMAN_2022()).
        sex (int): Sex of reference individual (0=female, 1=male).
        height (float): Height in cm.
        parameter: Parameter enum or int (e.g., GLI_2012.Parameters.FEV1).
        ethnicity (int, optional): Ethnicity code (required for multi-ethnic equations).
                                   Not needed for race-neutral equations.
        age_range (tuple, optional): (min_age, max_age) to plot. Defaults to equation's range.
        percentiles (list, optional): Percentiles to plot. Default: [5, 25, 50, 75, 95].
        title (str, optional): Chart title. Auto-generated if None.
        figsize (tuple, optional): Figure size (width, height). Default: (12, 7).
        ax (matplotlib.axes.Axes, optional): Existing axes to plot on. If None, creates new figure.
        weight (float, optional): Body weight in kg, for the parameters that need it
                                  (see equation.info()['weight_parameters']).

    Returns:
        matplotlib.figure.Figure: The figure object. Use plt.show() or fig.savefig() to display/save.

    Raises:
        ImportError: If matplotlib is not installed.
        ValueError: If parameter is not supported by the equation.
        TypeError: If ethnicity is required but not provided.

    Example:
        >>> from pyspiro import GLI_2012
        >>> import matplotlib.pyplot as plt
        >>> gli = GLI_2012()
        >>> fig = plot_centile_curves(
        ...     gli,
        ...     sex=1,  # male
        ...     height=175,
        ...     ethnicity=1,  # Caucasian
        ...     parameter=gli.Parameters.FEV1,
        ...     title="FEV1 Percentiles (Male, 175 cm, Caucasian)"
        ... )
        >>> plt.show()
    """
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        raise ImportError(
            "matplotlib is required for visualization. Install with: pip install matplotlib"
        )

    if percentiles is None:
        percentiles = [5, 25, 50, 75, 95]

    if age_range is None:
        age_range = _default_age_range(equation, sex, parameter)

    ages = np.linspace(age_range[0], age_range[1], 100)

    curves = _centile_curves(equation, sex, height, parameter, ethnicity, weight, ages, percentiles)

    if ax is None:
        fig, ax = plt.subplots(figsize=figsize)
    else:
        fig = ax.figure

    colors, linestyles = _styles(percentiles)
    for percentile, values in curves.items():
        ax.plot(
            ages,
            values,
            label=f"{_ordinal(percentile)} percentile",
            linewidth=2,
            linestyle=linestyles[percentile],
            color=colors[percentile],
        )

    ax.set_xlabel("Age (years)", fontsize=12)
    ax.set_ylabel(_axis_label(equation, parameter), fontsize=12)
    if curves:
        ax.legend(loc="best", fontsize=10)
    ax.grid(True, alpha=0.3)

    if title is None:
        title = f"{type(equation).__name__} Percentiles ({_patient_label(equation, sex, height, parameter, weight)})"

    ax.set_title(title, fontsize=14, fontweight="bold")
    fig.tight_layout()

    return fig


def plot_quotient_centiles(
    equation,
    quotient,
    sex,
    height,
    parameter,
    quotient_parameter=None,
    ethnicity=None,
    age_range=None,
    percentiles=None,
    bands=None,
    title=None,
    figsize=(12, 7),
    ax=None,
    weight=None,
):
    """
    Plot a reference equation's centile curves on a physiological quotient axis.

    The centiles come from the equation; the quotient supplies only the constant
    denominator and the horizontal band grid. Reading the two together answers a
    question neither answers alone: what a given quotient is worth at each age.

    A quotient has no distribution of its own -- it is a measured value divided
    by a fixed 1st percentile -- so this is deliberately *not* a centile chart of
    the quotient. Rescaling the y-axis alone would be a relabelling of
    ``plot_centile_curves()`` and would show nothing new; the band grid is the
    point of the chart. Expect the curves to fall across age even though the
    denominator does not: an FEV1Q of 4 sits far below the lower limit of normal
    for a young adult and above it for an elderly one.

    Args:
        equation: A pyspiro equation instance supplying the centiles
                  (e.g. BOWERMAN_2022(), GLI_2017(), GLI_2021()).
        quotient: A Quotient instance supplying the denominator
                  (e.g. KNOX_BROWN_2026(), MILLER_2010()).
        sex (int): 0 = female, 1 = male.
        height (float): Height in cm.
        parameter: The equation's Parameters member (e.g. BOWERMAN_2022.Parameters.FEV1).
        quotient_parameter (optional): The quotient's Parameters member. If None,
                  it is resolved from ``parameter`` by name, with a 'Q' suffix
                  accepted (an equation's FEV1 finds MILLER_2010's FEV1Q). Pass it
                  explicitly where the names differ further -- GLI_2017 calls the
                  SI transfer factor TLCO, the quotient calls it DLCO_SI. The units
                  must agree; only FEV1/FVC in percent is converted to a fraction.
        ethnicity (int, optional): Ethnicity code, for equations that take one.
        age_range (tuple, optional): (min_age, max_age). Defaults to the
                  equation's own range.
        percentiles (list, optional): Centiles to draw. Default: [5, 25, 50, 75, 95].
        bands (iterable, optional): Quotient values to draw as horizontal
                  reference lines. Default: 1 to the quotient's MAX_BAND.
                  Pass an empty sequence to omit the grid.
        title (str, optional): Chart title. Auto-generated if None.
        figsize (tuple, optional): Figure size. Default: (12, 7).
        ax (matplotlib.axes.Axes, optional): Existing axes to plot on.
        weight (float, optional): Body weight in kg, for the parameters that need it.

    Returns:
        matplotlib.figure.Figure: The figure object.

    Raises:
        ImportError: If matplotlib is not installed.
        ValueError: If the quotient parameter cannot be resolved, or the
                    quotient's denominator is undefined for the given sex.

    Example:
        >>> from pyspiro import BOWERMAN_2022, KNOX_BROWN_2026
        >>> import matplotlib.pyplot as plt
        >>> fig = plot_quotient_centiles(
        ...     BOWERMAN_2022(),
        ...     KNOX_BROWN_2026(),
        ...     sex=1,
        ...     height=175,
        ...     parameter=BOWERMAN_2022.Parameters.FEV1,
        ... )
        >>> plt.show()
    """
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        raise ImportError(
            "matplotlib is required for visualization. Install with: pip install matplotlib"
        )

    # Resolve the quotient's own parameter member, by name unless given.
    if quotient_parameter is None:
        param_name = equation.Parameters(parameter).name
        quotient_parameter = quotient.parameter_for(param_name)
        if quotient_parameter is None:
            raise ValueError(
                f"cannot resolve a {type(quotient).__name__} parameter matching "
                f"{param_name!r}; pass quotient_parameter= explicitly."
            )

    denominator = quotient.percentile1(quotient_parameter, sex)
    if pd.isna(denominator):
        raise ValueError(
            f"{type(quotient).__name__} has no 1st percentile for "
            f"{getattr(quotient_parameter, 'name', quotient_parameter)} at sex={sex!r}."
        )

    # Some equations give FEV1/FVC in percent, the quotients take a fraction.
    takes_fraction = quotient._resolve_parameter(quotient_parameter) in quotient._FRACTION_PARAMETERS
    scale = 0.01 if takes_fraction and equation.unit(parameter) == "%" else 1.0

    if percentiles is None:
        percentiles = [5, 25, 50, 75, 95]
    if age_range is None:
        age_range = _default_age_range(equation, sex, parameter)
    if bands is None:
        bands = range(1, getattr(quotient, "MAX_BAND", 6) + 1)

    ages = np.linspace(age_range[0], age_range[1], 100)

    if ax is None:
        fig, ax = plt.subplots(figsize=figsize)
    else:
        fig = ax.figure

    colors, linestyles = _styles(percentiles)

    # The fixed quotient grid, drawn behind the curves.
    for band in bands:
        ax.axhline(band, color="0.6", linewidth=0.8, linestyle=":", zorder=1)
        ax.annotate(
            f"Q={band}", (age_range[1], band), xytext=(4, 0),
            textcoords="offset points", va="center", ha="left",
            fontsize=8, color="0.45", annotation_clip=False,
        )

    curves = _centile_curves(equation, sex, height, parameter, ethnicity, weight, ages, percentiles)
    for percentile, values in curves.items():
        ax.plot(
            ages,
            values * scale / denominator,
            label=f"{_ordinal(percentile)} percentile",
            linewidth=2,
            linestyle=linestyles[percentile],
            color=colors[percentile],
            zorder=2,
        )

    param_label = _parameter_label(equation, parameter)
    ax.set_xlabel("Age (years)", fontsize=12)
    ax.set_ylabel(f"{param_label} quotient (measured / {denominator:.2f})", fontsize=12)
    ax.set_ylim(bottom=0)
    if curves:
        ax.legend(loc="best", fontsize=10)
    ax.grid(True, alpha=0.3)

    if title is None:
        title = (f"{type(equation).__name__} centiles as {type(quotient).__name__} quotients "
                 f"({_patient_label(equation, sex, height, parameter, weight)})")

    ax.set_title(title, fontsize=14, fontweight="bold")
    fig.tight_layout()

    return fig
