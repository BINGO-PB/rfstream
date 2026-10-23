"""HoloViews adapters for rfstream datasets.

The rule is simple: HoloViews does not know about acquisition, and acquisition
does not know about HoloViews.  Everything crosses this boundary as xarray.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, Any, Final, Literal, TypeAlias, cast

import numpy as np

if TYPE_CHECKING:  # pragma: no cover - typing only
    import holoviews as hv
    import xarray as xr
    from numpy.typing import NDArray

DEFAULT_CMAP: Final[str] = "viridis"
"""Default colormap for waterfall plots."""

DEFAULT_SIZE: Final[tuple[int, int]] = (760, 420)
"""Default ``(width, height)`` of a figure in pixels."""

FREQUENCY_DIM: Final[str] = "frequency"
"""Name of the frequency dimension in the data model."""

FrequencyUnit: TypeAlias = Literal["Hz", "MHz"]
"""Unit a frequency axis can be expressed in."""

UNIT_DIVISOR: Final[dict[str, float]] = {"Hz": 1.0, "MHz": 1e6}
"""Divisor that turns hertz into each supported unit."""

HI_MARK_COLOR: Final[str] = "maroon"
"""Colour of the rest-frequency mark."""

HI_MARK_ALPHA: Final[float] = 0.5
"""Opacity of the rest-frequency mark: enough to point, not enough to hide the data."""

CONTAINER_ONLY_OPTS: Final[tuple[str, ...]] = ("legend_position",)
"""Plot options that exist on an overlay only and cannot be pushed down to elements."""


def _sized(hv: Any, layers: Sequence[Any], *, size: tuple[int, int], **opts: Any) -> hv.Overlay:
    """Overlay ``layers`` with the size and plot options carried by the elements.

    Plot options set on a *container* are dropped as soon as that container is
    nested into another one: ``hv_bandpass(...) * marks`` would fall back to the
    Bokeh default of 300x300, lose ``logy`` and label the axes with the dimension
    names instead of the requested ones.  Options set on the **elements** travel
    with them, so every layer gets the size and the rest of the options.

    The exception is :data:`CONTAINER_ONLY_OPTS`, which does not exist on a single
    element; those are set on the overlay, where they apply as long as the overlay
    is not nested (the default legend position then takes over).

    Args:
        hv: The HoloViews module, already imported by the caller.
        layers: Elements to overlay.
        size: ``(width, height)`` in pixels.
        **opts: Further plot options, such as ``logy`` or ``xlabel``.

    Returns:
        The overlay.
    """
    for_elements = {key: value for key, value in opts.items() if key not in CONTAINER_ONLY_OPTS}
    sized: list[Any] = []
    for layer in layers:
        if isinstance(layer, hv.Annotation):
            # An annotation has no renderer to hover over and no axes of its own:
            # it takes the size and nothing else.
            sized.append(layer.opts(width=size[0], height=size[1]))
        else:
            sized.append(layer.opts(width=size[0], height=size[1], **for_elements))
    return hv.Overlay(sized).opts(**opts)


def _in_unit(power: xr.DataArray, unit: FrequencyUnit) -> xr.DataArray:
    """Return ``power`` with its frequency coordinate expressed in ``unit``.

    Args:
        power: Data with a ``frequency`` coordinate in hertz.
        unit: Target unit, ``"Hz"`` or ``"MHz"``.

    Returns:
        The data unchanged for hertz, rescaled otherwise.  An array without a
        frequency coordinate is returned as it is: plotting it is the caller's
        problem, not this helper's.

    Raises:
        ValueError: If the unit is unknown.
    """
    divisor = _divisor(unit)
    if divisor == 1.0 or FREQUENCY_DIM not in power.coords:
        return power
    return power.assign_coords({FREQUENCY_DIM: power[FREQUENCY_DIM] / divisor})


def _divisor(unit: FrequencyUnit) -> float:
    """Return how many hertz make one ``unit``.

    Raises:
        ValueError: If the unit is unknown.
    """
    try:
        return UNIT_DIVISOR[unit]
    except KeyError as exc:
        raise ValueError(f"unknown frequency unit {unit!r}; use 'Hz' or 'MHz'") from exc


def _log10(power: xr.DataArray) -> xr.DataArray:
    """Return ``log10(power)`` keeping the xarray wrapper.

    ``np.log10`` goes through ``DataArray.__array_ufunc__`` and does return a
    ``DataArray``, but numpy's stubs describe the result as a bare ``ndarray``;
    the cast keeps the type checker honest without a runtime cost.
    """
    import xarray as xr

    return cast(xr.DataArray, np.log10(power))


def _require_holoviews() -> Any:
    """Import holoviews lazily with an actionable error message."""
    try:
        import holoviews as hv
    except ImportError as exc:  # pragma: no cover - exercised without extra
        raise ImportError("visualisation requires: pip install rfstream[viz]") from exc
    _ensure_backend(hv)
    return hv


def _ensure_backend(hv: Any) -> None:
    """Load the bokeh extension when no HoloViews backend is active yet.

    ``.opts()`` requires a loaded plotting extension.  Notebooks usually call
    ``hv.extension("bokeh")`` themselves; this keeps headless use working too
    without switching a backend the caller already selected.
    """
    if not hv.Store.renderers:
        hv.extension("bokeh")


def _power_variable(dataset: xr.Dataset | xr.DataArray) -> xr.DataArray:
    """Return the most useful power variable available in an object."""
    import xarray as xr

    if isinstance(dataset, xr.DataArray):
        return dataset
    for name in ("power_corrected", "power", "power_raw"):
        if name in dataset:
            return dataset[name]
    raise ValueError(
        f"no power variable found; expected one of power_corrected, power, power_raw, "
        f"got {sorted(map(str, dataset.data_vars))}"
    )


def _label(dataset: xr.Dataset | xr.DataArray, default: str) -> str:
    """Build a plot label from dataset attributes."""
    attrs = getattr(dataset, "attrs", {})
    identifier = attrs.get("observation_id")
    return f"{default} [{identifier}]" if identifier else default


def hv_waterfall(
    dataset: xr.Dataset | xr.DataArray,
    *,
    cmap: str = DEFAULT_CMAP,
    size: tuple[int, int] = DEFAULT_SIZE,
    colorbar: bool = True,
    log: bool = False,
    unit: FrequencyUnit = "Hz",
) -> hv.Image:
    """Plot a spectrogram as a HoloViews image.

    Args:
        dataset: Dataset with ``power(time, frequency)`` or that DataArray.
        cmap: Colormap name.
        size: ``(width, height)`` in pixels.
        colorbar: Whether to show a colour bar.
        log: Whether to plot ``log10(power)``.
        unit: Unit of the frequency axis, ``"Hz"`` or ``"MHz"``.

    Returns:
        A HoloViews ``Image`` with frequency on the x axis and time on the y
        axis.

    Raises:
        ValueError: If the input is not a two-dimensional spectrogram.
    """
    hv = _require_holoviews()
    import xarray as xr

    if isinstance(dataset, xr.Dataset):
        if "power" not in dataset:
            raise ValueError(f"hv_waterfall() needs a 'power' variable, found {dataset.data_vars}")
        power = dataset["power"]
    else:
        power = dataset
    if power.ndim != 2:
        raise ValueError(f"hv_waterfall() needs a 2D spectrogram, got dims {power.dims}")
    power = _in_unit(power, unit)
    if log:
        power = _log10(power.where(power > 0))
    image = hv.Image(power, kdims=[FREQUENCY_DIM, "time"], vdims=["power"])
    return image.opts(
        cmap=cmap,
        colorbar=colorbar,
        width=size[0],
        height=size[1],
        xlabel=f"sky frequency ({unit})",
        ylabel="time (s)",
        clabel="log10 power" if log else "power",
        title=_label(dataset, "waterfall"),
        tools=["hover"],
    )


def hv_spectrum(
    spectrum: xr.Dataset | xr.DataArray,
    *,
    size: tuple[int, int] = DEFAULT_SIZE,
    label: str | None = None,
    unit: FrequencyUnit = "Hz",
) -> hv.Curve | hv.Overlay:
    """Plot a one-dimensional spectrum.

    Args:
        spectrum: Dataset with ``power_corrected``, ``power`` or ``power_raw``,
            or the corresponding DataArray.
        size: ``(width, height)`` in pixels.
        label: Optional curve label; defaults to the observation identifier.
        unit: Unit of the frequency axis, ``"Hz"`` or ``"MHz"``.

    Returns:
        A HoloViews ``Curve`` (or ``Overlay`` when a masked channel set exists).

    Raises:
        ValueError: If the input is not one-dimensional.
    """
    hv = _require_holoviews()
    power = _power_variable(spectrum)
    if power.ndim != 1:
        raise ValueError(f"hv_spectrum() needs a 1D spectrum, got dims {power.dims}")
    power = _in_unit(power, unit)
    curve = hv.Curve(power, kdims=[FREQUENCY_DIM], vdims=["power"], label=label or "power")
    overlay = curve.opts(
        width=size[0],
        height=size[1],
        xlabel=f"sky frequency ({unit})",
        ylabel="power",
        tools=["hover"],
        title=_label(spectrum, "spectrum"),
    )
    return _overlay_masked_channels(overlay, spectrum, power)


def hv_baseline(
    result: xr.Dataset,
    *,
    size: tuple[int, int] = DEFAULT_SIZE,
    show_residual: bool = True,
    unit: FrequencyUnit = "Hz",
) -> hv.Overlay:
    """Plot data, fitted baseline, excluded channels and residual together.

    Args:
        result: Dataset produced by
            :func:`rfstream.analysis.baseline.remove_baseline`.
        size: ``(width, height)`` in pixels.
        show_residual: Whether to include the corrected spectrum.
        unit: Unit of the frequency axis, ``"Hz"`` or ``"MHz"``.

    Returns:
        Overlay with the raw spectrum, the baseline, the channels excluded from
        the fit and, optionally, the corrected spectrum.

    Raises:
        ValueError: If the dataset does not carry a baseline.
    """
    hv = _require_holoviews()
    if "baseline" not in result:
        raise ValueError("hv_baseline() needs a dataset produced by remove_baseline()")

    layers: list[Any] = [
        hv.Curve(
            _in_unit(result.power_raw, unit),
            kdims=[FREQUENCY_DIM],
            vdims=["power"],
            label="data",
        ).opts(color="black", line_width=1.5)
    ]
    layers.append(
        hv.Curve(
            _in_unit(result.baseline, unit),
            kdims=[FREQUENCY_DIM],
            vdims=["power"],
            label=f"baseline ({result.attrs.get('baseline_method', 'unknown')})",
        ).opts(color="#ff7f0e", line_width=2.0, line_dash="dashed")
    )
    if "masked" in result:
        masked = _in_unit(result.power_raw.where(result.masked, drop=True), unit)
        if masked.size:
            layers.append(
                hv.Scatter(masked, kdims=[FREQUENCY_DIM], vdims=["power"], label="excluded").opts(
                    color="#d62728", size=3, marker="x"
                )
            )
    if show_residual and "power_corrected" in result:
        layers.append(
            hv.Curve(
                _in_unit(result.power_corrected, unit),
                kdims=[FREQUENCY_DIM],
                vdims=["power"],
                label="corrected",
            ).opts(color="#1f77b4", line_width=1.0)
        )

    return _sized(
        hv,
        layers,
        size=size,
        xlabel=f"sky frequency ({unit})",
        ylabel="power",
        legend_position="right",
        tools=["hover"],
        title=_label(result, "baseline"),
    )


def hv_hi_spectrum(
    spectrum: xr.Dataset | xr.DataArray | Any,
    *,
    size: tuple[int, int] = DEFAULT_SIZE,
    label: str | None = None,
) -> hv.Curve | hv.Overlay:
    """Plot an HI spectrum in velocity when available.

    Args:
        spectrum: Dataset or DataArray carrying a ``velocity`` coordinate, or an
            object with a ``dataset`` attribute such as
            :class:`~rfstream.astronomy.hi.HISpectrum`.
        size: ``(width, height)`` in pixels.
        label: Optional curve label.

    Returns:
        Curve with velocity on the x axis, or frequency when no velocity
        coordinate is present.
    """
    hv = _require_holoviews()
    dataset = getattr(spectrum, "dataset", spectrum)
    power = _power_variable(dataset)
    if "velocity" in power.coords:
        plotted = power.assign_coords(velocity=power.velocity)
        plotted = plotted.swap_dims({plotted.dims[0]: "velocity"})
        curve = hv.Curve(plotted, kdims=["velocity"], vdims=["power"], label=label or "HI")
        xlabel = "radial velocity (km/s)"
    else:
        plotted = power
        curve = hv.Curve(plotted, kdims=["frequency"], vdims=["power"], label=label or "HI")
        xlabel = "sky frequency (Hz)"
    overlay = curve.opts(
        width=size[0],
        height=size[1],
        xlabel=xlabel,
        ylabel="power",
        tools=["hover"],
        title=_label(dataset, "HI spectrum"),
    )
    # The marked channels must share the x axis of the curve: passing the raw
    # power would overlay frequencies on a velocity plot and wreck the ranges.
    return _overlay_masked_channels(overlay, dataset, plotted)


def _overlay_masked_channels(
    overlay: hv.Curve | hv.Overlay,
    source: xr.Dataset | xr.DataArray,
    power: xr.DataArray,
) -> hv.Curve | hv.Overlay:
    """Mark channels excluded from a fit, when the information is available."""
    masked = getattr(source, "get", lambda *_: None)("masked")
    if masked is None or masked.ndim != 1:
        return overlay
    dimension = power.dims[0]
    if int(masked.size) != int(power.sizes[dimension]):
        return overlay
    hv = _require_holoviews()
    # Apply the mask positionally: ``power`` may already be swapped onto the
    # velocity axis, so aligning the original channel index would either fail
    # or silently reorder the marked points.
    selected = np.asarray(masked.values, dtype=bool)
    if not selected.any():
        return overlay
    points = hv.Scatter(
        (
            np.asarray(power[dimension].values, dtype=float)[selected],
            np.asarray(power.values, dtype=float)[selected],
        ),
        kdims=[dimension],
        vdims=["power"],
        label="excluded",
    ).opts(color="#d62728", size=3, marker="x")
    return hv.Overlay([overlay, points])


def hv_observation_channels(
    dataset: xr.Dataset | xr.DataArray,
    *,
    channels: Sequence[int] = (),
    size: tuple[int, int] = DEFAULT_SIZE,
) -> hv.Curve | hv.Overlay:
    """Plot the raw CU8 ``i``/``q`` time series of an acquisition dataset.

    Args:
        dataset: Dataset produced by
            :func:`rfstream.xarray.block_to_dataset`.
        channels: Unused placeholder kept for API symmetry.
        size: ``(width, height)`` in pixels.

    Returns:
        Overlay of the ``i`` and ``q`` series.
    """
    hv = _require_holoviews()
    del channels  # channel selection is not meaningful for raw complex samples
    layers = [
        hv.Curve(dataset[name], kdims=["time"], vdims=[name], label=name).opts(line_width=0.7)
        for name in ("i", "q")
        if name in dataset
    ]
    if not layers:
        raise ValueError("dataset has no 'i'/'q' variables")
    return _sized(
        hv,
        layers,
        size=size,
        xlabel="time (s)",
        ylabel="counts",
        legend_position="right",
        tools=["hover"],
    )


def hv_bandpass(
    spectrum: xr.DataArray,
    response: xr.DataArray | NDArray[np.floating],
    *,
    flagged: NDArray[np.bool_] | None = None,
    level: float | None = None,
    unit: FrequencyUnit = "Hz",
    size: tuple[int, int] = DEFAULT_SIZE,
    logy: bool = False,
    label: str = "spectrum",
) -> hv.Overlay:
    """Plot a spectrum together with the estimated instrumental response.

    Args:
        spectrum: One-dimensional spectrum with a frequency coordinate.
        response: The response to draw on top, either a ``DataArray`` sharing the
            frequency axis of ``spectrum`` or a plain array of the same length.
        flagged: Boolean mask of the channels flagged as peaks, marked with red
            crosses.  Typically the output of
            :func:`rfstream.analysis.rfi.remove_peaks`.
        level: Value at which to draw the horizontal dotted line marking the
            bound that was kept; omitted draws no line.
        unit: Unit of the frequency axis, ``"Hz"`` or ``"MHz"``.
        size: ``(width, height)`` in pixels.
        logy: Whether to use a logarithmic power axis, which is what makes an
            envelope that follows the data readable next to a loud peak.
        label: Label of the spectrum curve.

    Returns:
        An overlay with the spectrum, the response, the flagged channels and the
        optional level line.  Its size, axis labels and ``logy`` are carried by
        the elements, so they survive being composed with anything else.

    Raises:
        ValueError: If the spectrum or the response is not one-dimensional, or if
            their shapes differ.

    Example:
        >>> spectrum = xr.DataArray(np.arange(4.0) + 1e9, dims="frequency")
        >>> plot = hv_bandpass(spectrum, np.arange(4.0) + 1.0)
        >>> sorted(type(layer).__name__ for layer in plot)
        ['Curve', 'Curve']
    """
    hv = _require_holoviews()
    import xarray as xr

    data = spectrum
    if not isinstance(data, xr.DataArray) or data.ndim != 1:
        raise ValueError("hv_bandpass() needs a one-dimensional spectrum with a coordinate")
    data = _in_unit(data, unit)
    dimension = data.dims[0]

    if isinstance(response, xr.DataArray):
        curve = _in_unit(response, unit)
        if curve.shape != data.shape:
            raise ValueError(f"response shape {curve.shape} does not match spectrum {data.shape}")
    else:
        values = np.asarray(response, dtype=np.float64)
        if values.shape != data.shape:
            raise ValueError(f"response shape {values.shape} does not match spectrum {data.shape}")
        curve = data.copy(data=values)

    layers: list[Any] = [
        hv.Curve(data, kdims=[dimension], vdims=["power"], label=label).opts(
            color="black", line_width=1.0
        ),
        hv.Curve(curve, kdims=[dimension], vdims=["power"], label="response").opts(
            color="#ff7f0e", line_width=2.0
        ),
    ]
    if flagged is not None:
        mask = np.asarray(flagged, dtype=bool)
        if mask.shape != data.shape:
            raise ValueError(f"flagged shape {mask.shape} does not match spectrum {data.shape}")
        if mask.any():
            layers.append(
                hv.Scatter(data[mask], kdims=[dimension], vdims=["power"], label="peak").opts(
                    color="#d62728", size=3, marker="x"
                )
            )
    if level is not None:
        layers.append(
            hv.HLine(float(level)).opts(color="#ff7f0e", line_dash="dotted", line_width=1.0)
        )

    return _sized(
        hv,
        layers,
        size=size,
        xlabel=f"sky frequency ({unit})",
        ylabel="power",
        legend_position="right",
        tools=["hover"],
        logy=logy,
        title=_label(spectrum, "spectrum and response"),
    )


def hv_frequency_marks(
    *,
    hi: float | None = None,
    band: tuple[float, float] | None = None,
    unit: FrequencyUnit = "MHz",
    size: tuple[int, int] = DEFAULT_SIZE,
    label: str | None = None,
) -> hv.VLine | hv.VSpan | hv.Overlay:
    """Mark a rest frequency and a band on a frequency-axis figure.

    Both marks are vertical, because every figure in this module puts frequency on
    the x axis.  The marks are drawn in hertz and converted to ``unit``, so they
    line up with an axis converted by the same argument.

    Args:
        hi: Rest frequency of the line, in hertz; omitted draws no line.
        band: ``(low, high)`` interval in hertz to shade, typically the output of
            :func:`rfstream.analysis.bandpass.bandpass_range`.
        unit: Unit of the frequency axis the marks are added to.
        size: ``(width, height)`` in pixels, matching the figure they are added
            to.
        label: Label of the line; defaults to the frequency itself.

    Returns:
        An element to multiply into a spectrum or waterfall plot --
        ``figure * hv_frequency_marks(hi=...)``.

    Raises:
        ValueError: If neither mark is requested, if the band limits are
            inverted, or if the unit is unknown.

    Example:
        >>> marks = hv_frequency_marks(hi=1420.405751768e6, band=(-9.1e5, 1.0e6))
        >>> sorted(marks.keys())
        ['VLine', 'VSpan']
    """
    hv = _require_holoviews()
    divisor = _divisor(unit)
    layers: list[Any] = []
    if band is not None:
        low, high = float(band[0]) / divisor, float(band[1]) / divisor
        if not low < high:
            raise ValueError(f"band limits must be increasing, got {band}")
        # No border: on a waterfall the edge of the span looks exactly like a
        # spectral feature, and the shading alone says enough.
        layers.append(hv.VSpan(low, high).opts(color="#9e9e9e", alpha=0.25, line_width=0))
    if hi is not None:
        value = float(hi) / divisor
        layers.append(
            hv.VLine(value, label=label or f"HI {value:.6f} {unit}").opts(
                color=HI_MARK_COLOR,
                alpha=HI_MARK_ALPHA,
                line_width=2.0,
                line_dash="dashed",
            )
        )
    if not layers:
        raise ValueError("hv_frequency_marks() needs hi=, band=, or both")
    if len(layers) == 1:
        return layers[0].opts(width=size[0], height=size[1])
    return _sized(hv, layers, size=size)
