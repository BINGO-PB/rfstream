"""Tests for the HoloViews adapters (skipped when holoviews is absent)."""

from __future__ import annotations

import warnings

import numpy as np
import pytest

pytest.importorskip("xarray")
pytest.importorskip("holoviews")

import holoviews as hv
import xarray as xr

from rfstream.analysis.baseline import remove_baseline
from rfstream.analysis.schema import spectrogram_dataset
from rfstream.analysis.spectrometer import Spectrometer
from rfstream.astronomy.hi import HISpectrum
from rfstream.fake import FakeStream
from rfstream.visualization import (
    hv_bandpass,
    hv_baseline,
    hv_frequency_marks,
    hv_hi_spectrum,
    hv_observation_channels,
    hv_spectrum,
    hv_waterfall,
)
from rfstream.xarray import block_to_dataset

N_TIME = 8
N_CHANNELS = 64
FREQUENCY = np.linspace(1_420_000_000.0, 1_420_500_000.0, N_CHANNELS)


@pytest.fixture
def spectrogram() -> xr.Dataset:
    """A small deterministic spectrogram."""
    rng = np.random.default_rng(0)
    return spectrogram_dataset(
        rng.random((N_TIME, N_CHANNELS)) + 1.0,
        time=np.arange(N_TIME, dtype=float),
        frequency=FREQUENCY,
        attrs={"observation_id": "viz-test", "sample_rate": 2.4e6},
    )


def test_hv_waterfall_axes_and_values(spectrogram: xr.Dataset) -> None:
    image = hv_waterfall(spectrogram)
    assert isinstance(image, hv.Image)
    assert [dim.name for dim in image.kdims] == ["frequency", "time"]
    values = image.dimension_values("power", flat=False)
    assert values.shape == (N_TIME, N_CHANNELS)
    assert np.allclose(values, spectrogram.power.values)


def test_hv_waterfall_log_and_validation(spectrogram: xr.Dataset) -> None:
    logged = hv_waterfall(spectrogram, log=True, cmap="magma", colorbar=False)
    values = logged.dimension_values("power", flat=False)
    assert np.isfinite(values).all()
    assert values.max() <= np.log10(spectrogram.power.values.max()) + 1e-9
    with pytest.raises(ValueError, match="2D spectrogram"):
        hv_waterfall(spectrogram.power.mean("time"))


def test_hv_spectrum_selects_the_best_variable(spectrogram: xr.Dataset) -> None:
    spectrum = spectrogram.power.mean("time")
    curve = hv_spectrum(spectrum)
    assert isinstance(curve, hv.Curve)
    assert curve.kdims[0].name == "frequency"
    assert np.allclose(curve.data["power"].values, spectrum.values)

    result = remove_baseline(spectrum, degree=2)
    corrected = hv_spectrum(result)
    assert isinstance(corrected, (hv.Curve, hv.Overlay))
    plotted = corrected if isinstance(corrected, hv.Curve) else corrected[0]
    assert np.allclose(plotted.data["power"].values, result.power_corrected.values)


def test_hv_spectrum_rejects_two_dimensions(spectrogram: xr.Dataset) -> None:
    with pytest.raises(ValueError, match="1D spectrum"):
        hv_spectrum(spectrogram)


def test_hv_baseline_overlay_contains_fit_and_masked_channels(
    spectrogram: xr.Dataset,
) -> None:
    spectrum = spectrogram.power.mean("time")
    result = remove_baseline(spectrum, degree=2, mask=np.zeros(N_CHANNELS, dtype=bool))
    result.masked.values[3:6] = True

    overlay = hv_baseline(result)
    assert isinstance(overlay, hv.Overlay)
    labels = [element.label for element in overlay]
    assert "data" in labels
    assert "corrected" in labels
    assert "excluded" in labels
    assert any(label.startswith("baseline") for label in labels)


def test_hv_baseline_requires_a_fit(spectrogram: xr.Dataset) -> None:
    with pytest.raises(ValueError, match="remove_baseline"):
        hv_baseline(spectrogram)


def test_hv_hi_spectrum_uses_velocity_axis(spectrogram: xr.Dataset) -> None:
    spectrum = spectrogram.power.mean("time")
    hi = HISpectrum(spectrum).to_velocity()
    curve = hv_hi_spectrum(hi)
    assert isinstance(curve, (hv.Curve, hv.Overlay))
    plotted = curve if isinstance(curve, hv.Curve) else curve[0]
    assert plotted.kdims[0].name == "velocity"


def test_hv_hi_spectrum_marks_masked_channels_on_the_velocity_axis(
    spectrogram: xr.Dataset,
) -> None:
    spectrum = spectrogram.power.mean("time")
    result = remove_baseline(spectrum, degree=2, mask=np.zeros(N_CHANNELS, dtype=bool))
    result.masked.values[3:6] = True

    overlay = hv_hi_spectrum(HISpectrum(result).to_velocity())
    assert isinstance(overlay, hv.Overlay)
    marked = {element.kdims[0].name for element in overlay}
    # Every layer shares one dimension, otherwise the x range spans Hz and km/s.
    assert marked == {"velocity"}
    assert all(np.isfinite(element.dimension_values(0)).all() for element in overlay)


def test_hv_hi_spectrum_keeps_frequency_when_velocity_is_absent(
    spectrogram: xr.Dataset,
) -> None:
    curve = hv_hi_spectrum(spectrogram.power.mean("time"))
    assert curve.kdims[0].name == "frequency"


def test_hv_observation_channels_plot_iq() -> None:
    stream = FakeStream(seed=1)
    stream.start()
    dataset = block_to_dataset(stream.read(64))
    stream.stop()

    overlay = hv_observation_channels(dataset)
    assert isinstance(overlay, hv.Overlay)
    assert {element.label for element in overlay} == {"i", "q"}


def test_hv_observation_channels_requires_iq() -> None:
    with pytest.raises(ValueError, match="no 'i'/'q'"):
        hv_observation_channels(xr.Dataset({"other": ("time", np.zeros(4))}))


def test_spectrometer_output_plots_without_adapter_glue() -> None:
    stream = FakeStream(seed=3, signal_frequency=1_420_400_000.0)
    stream.start()
    blocks = [stream.read(4096) for _ in range(8)]
    stream.stop()

    dataset = Spectrometer(nfft=256, integration=None).process(blocks)
    image = hv_waterfall(dataset)
    values = image.dimension_values("power", flat=False)
    assert values.shape == (dataset.sizes["time"], 256)


def test_the_frequency_axis_can_be_megahertz(spectrogram: xr.Dataset) -> None:
    image = hv_waterfall(spectrogram, unit="MHz")
    assert np.allclose(np.unique(image.dimension_values("frequency")), FREQUENCY / 1e6)
    curve = hv_spectrum(spectrogram.power.mean("time"), unit="MHz")
    assert np.allclose(curve.dimension_values("frequency"), FREQUENCY / 1e6, rtol=1e-12)


def test_hertz_stays_the_default() -> None:
    spectrum = xr.DataArray(
        np.ones(4), dims="frequency", coords={"frequency": np.arange(4.0) + 1.42e9}
    )
    assert np.array_equal(hv_spectrum(spectrum).dimension_values("frequency"), spectrum.frequency)
    assert np.array_equal(
        hv_spectrum(spectrum, unit="Hz").dimension_values("frequency"), spectrum.frequency
    )


def test_an_unknown_unit_is_rejected(spectrogram: xr.Dataset) -> None:
    with pytest.raises(ValueError, match="unknown frequency unit"):
        hv_waterfall(spectrogram, unit="GHz")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="unknown frequency unit"):
        hv_frequency_marks(hi=1.42e9, unit="GHz")  # type: ignore[arg-type]


def test_frequency_marks_convert_the_line_and_the_band() -> None:
    marks = hv_frequency_marks(hi=1_420_405_751.768, band=(-910e3, 1_015e3))
    assert isinstance(marks, hv.Overlay)
    layers = list(marks)
    assert [type(layer) for layer in layers] == [hv.VSpan, hv.VLine]
    span, line = layers
    assert line.data == pytest.approx(1420.405751768)
    assert line.label == "HI 1420.405752 MHz"
    assert span.data[0] == pytest.approx(-0.91)
    assert span.data[1] == pytest.approx(1.015)


def test_frequency_marks_in_hertz_and_without_any_mark() -> None:
    line = hv_frequency_marks(hi=1.42e9, unit="Hz", label="HI")
    assert isinstance(line, hv.VLine)
    assert line.data == pytest.approx(1.42e9)
    assert line.label == "HI"
    with pytest.raises(ValueError, match="needs hi"):
        hv_frequency_marks()
    with pytest.raises(ValueError, match="increasing"):
        hv_frequency_marks(band=(2.0, 1.0))


def test_the_marks_and_the_megahertz_axis_render_together(spectrogram: xr.Dataset) -> None:
    # Rendering is the check that matters for the colour: HoloViews accepts an
    # unknown colour name here and only Bokeh rejects it.
    figure = hv_spectrum(spectrogram.power.mean("time"), unit="MHz") * hv_frequency_marks(
        hi=1_420_405_751.768, band=(-100e3, 200e3), size=(300, 200)
    )
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        plot = hv.render(figure)
    assert plot.xaxis[0].axis_label == "sky frequency (MHz)"
    rendered = hv.render(hv_frequency_marks(hi=1_420_405_751.768, size=(300, 200)))
    assert rendered is not None


def test_hv_bandpass_draws_the_response_the_flags_and_the_bound(
    spectrogram: xr.Dataset,
) -> None:
    spectrum = spectrogram.power.mean("time")
    response = np.linspace(1.0, 0.5, N_CHANNELS)
    flagged = np.zeros(N_CHANNELS, dtype=bool)
    flagged[10] = True
    plot = hv_bandpass(spectrum, response, flagged=flagged, level=0.8, unit="MHz")
    layers = {type(layer).__name__: layer for layer in plot}
    assert sorted(layers) == ["Curve", "HLine", "Scatter"]
    curves = [layer for layer in plot if isinstance(layer, hv.Curve)]
    assert np.allclose(curves[1].dimension_values("power"), response)
    assert np.allclose(curves[0].dimension_values("frequency"), FREQUENCY / 1e6)
    assert layers["HLine"].data == pytest.approx(0.8)
    assert len(layers["Scatter"].dimension_values("frequency")) == 1
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        hv.render(plot)


def test_hv_bandpass_validates_shapes(spectrogram: xr.Dataset) -> None:
    spectrum = spectrogram.power.mean("time")
    with pytest.raises(ValueError, match="does not match spectrum"):
        hv_bandpass(spectrum, np.ones(3))
    with pytest.raises(ValueError, match="does not match spectrum"):
        hv_bandpass(spectrum, np.ones(N_CHANNELS), flagged=np.ones(3, dtype=bool))
    with pytest.raises(ValueError, match="one-dimensional spectrum"):
        hv_bandpass(spectrogram.power, np.ones(N_CHANNELS))


def test_the_size_survives_composition_with_the_marks(spectrogram: xr.Dataset) -> None:
    # Plot options on a container are dropped when the container is nested into
    # another one, so the size has to travel with the elements: composing
    # hv_bandpass() with the marks must not fall back to the 300x300 default, nor
    # lose logy and the axis labels built from the data model.
    spectrum = spectrogram.power.mean("time")
    response = np.linspace(1.0, 0.6, N_CHANNELS)
    marks = hv_frequency_marks(hi=1_420_400_000.0, band=(-1e6, 1e6), size=(640, 360))
    for figure in (
        hv_bandpass(spectrum, response, size=(640, 360), unit="MHz", logy=True) * marks,
        hv_spectrum(spectrum, size=(640, 360), unit="MHz") * marks,
        hv_frequency_marks(hi=1_420_400_000.0, size=(640, 360)),
    ):
        plot = hv.render(figure)
        assert (plot.width, plot.height) == (640, 360), type(figure).__name__
    plot = hv.render(
        hv_bandpass(spectrum, response, size=(640, 360), unit="MHz", logy=True) * marks
    )
    assert type(plot.y_scale).__name__ == "LogScale"
    assert plot.xaxis[0].axis_label == "sky frequency (MHz)"
    assert plot.yaxis[0].axis_label == "power"
    span = next(layer for layer in marks if isinstance(layer, hv.VSpan))
    # No border: on a waterfall the edge of the band looks like a spectral feature.
    assert hv.Store.lookup_options("bokeh", span, "style").kwargs["line_width"] == 0
