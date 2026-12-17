"""USRP backend: the two Python bindings UHD ships.

UHD 3.x exposed a Boost.Python API (``uhd.tune_request``, ``uhd.stream_args``,
``uhd.rx_metadata_t``), while 4.x moved to pybind11 (``uhd.types.TuneRequest``,
``uhd.usrp.StreamArgs``, ``uhd.types.RXMetadata``).  The backend has to run
against either one, so the translation lives in small helpers — tested here with
stand-in modules, no radio attached.
"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from rfstream import StreamBlock
from rfstream.infrastructure.backends.uhd import (
    CI16_FULL_SCALE,
    MAX_DIGITAL_GAIN,
    UHDStream,
    complex_to_ci16,
    error_code_names,
    rx_metadata,
    stream_args,
    stream_cmd,
    tune_request,
)


def _modern_module() -> SimpleNamespace:
    """Stand-in for the pybind11 bindings (UHD 4.x)."""

    class TuneRequest:
        def __init__(self, frequency):
            self.frequency = frequency

    class StreamArgs:
        def __init__(self, cpu_format, otw_format):
            self.cpu_format = cpu_format
            self.otw_format = otw_format
            self.channels = []
            self.args = ""

    class RXMetadata:
        pass

    class StreamCMD:
        def __init__(self, mode):
            self.mode = mode

    class StreamMode:
        start_cont = "start"
        stop_cont = "stop"

    class RXMetadataErrorCode:
        overflow = "OVERFLOW"
        timeout = "TIMEOUT"

    return SimpleNamespace(
        types=SimpleNamespace(
            TuneRequest=TuneRequest,
            RXMetadata=RXMetadata,
            StreamCMD=StreamCMD,
            StreamMode=StreamMode,
            RXMetadataErrorCode=RXMetadataErrorCode,
        ),
        usrp=SimpleNamespace(StreamArgs=StreamArgs),
    )


def _legacy_module() -> SimpleNamespace:
    """Stand-in for the Boost.Python bindings (UHD 3.x)."""

    class StreamMode:
        STREAM_MODE_START_CONTINUOUS = "START"
        STREAM_MODE_STOP_CONTINUOUS = "STOP"

    class RxMetadata:
        ERROR_CODE_OVERFLOW = "OVERFLOW"
        ERROR_CODE_TIMEOUT = "TIMEOUT"

    return SimpleNamespace(
        tune_request=lambda frequency: ("tune", frequency),
        stream_args=lambda **kwargs: ("args", kwargs),
        stream_cmd_t=lambda mode: ("cmd", mode),
        stream_mode_t=StreamMode,
        rx_metadata_t=RxMetadata,
    )


# -- translation ------------------------------------------------------------


def test_tune_request_uses_the_pybind11_class():
    request = tune_request(_modern_module(), 1.4204e9)
    assert request.frequency == 1.4204e9


def test_tune_request_falls_back_to_the_legacy_factory():
    assert tune_request(_legacy_module(), 1.42e9) == ("tune", 1.42e9)


def test_stream_args_use_the_pybind11_class():
    args = stream_args(_modern_module(), cpu_format="fc32", otw_format="sc16", channels=[0])
    assert (args.cpu_format, args.otw_format, args.channels) == ("fc32", "sc16", [0])


def test_stream_args_fall_back_to_the_legacy_factory():
    args = stream_args(_legacy_module(), cpu_format="fc32", otw_format="sc16", channels=[0])
    assert args == (
        "args",
        {"cpu_format": "fc32", "otw_format": "sc16", "channels": [0]},
    )


def test_stream_cmd_maps_start_and_stop():
    module = _modern_module()
    assert stream_cmd(module, start=True).mode == "start"
    assert stream_cmd(module, start=False).mode == "stop"

    legacy = _legacy_module()
    assert stream_cmd(legacy, start=True) == ("cmd", "START")
    assert stream_cmd(legacy, start=False) == ("cmd", "STOP")


def test_rx_metadata_from_either_binding():
    assert isinstance(rx_metadata(_modern_module()), object)
    assert rx_metadata(_legacy_module()) is not None


def test_error_codes_from_either_binding():
    assert error_code_names(_modern_module()) == ("OVERFLOW", "TIMEOUT")
    assert error_code_names(_legacy_module()) == ("OVERFLOW", "TIMEOUT")


# -- receive ----------------------------------------------------------------


def test_receive_accepts_a_count_only_return():
    """pybind11 devolve só a contagem e preenche o metadata recebido."""
    stream = object.__new__(UHDStream)
    stream.timeout = 0.1
    stream._metadata = SimpleNamespace(error_code=None)
    stream._rx_stream = SimpleNamespace(recv=lambda buffer, md, timeout: 128)

    count, metadata = stream._receive(np.zeros(256, dtype=np.complex64))

    assert count == 128
    assert metadata is stream._metadata


def test_receive_accepts_a_tuple_return():
    """Boost.Python devolve ``(contagem, metadata)``."""
    stream = object.__new__(UHDStream)
    stream.timeout = 0.1
    stream._metadata = SimpleNamespace(error_code=None)
    stream._rx_stream = SimpleNamespace(recv=lambda buffer, md, timeout: (64, "METADATA"))

    count, metadata = stream._receive(np.zeros(256, dtype=np.complex64))

    assert (count, metadata) == (64, "METADATA")


def test_note_errors_counts_overflows_on_the_new_binding():
    stream = object.__new__(UHDStream)
    stream._uhd = _modern_module()
    stream.overflows = 0

    assert stream._note_errors(SimpleNamespace(error_code="OVERFLOW")) is True
    assert stream.overflows == 1
    assert stream._note_errors(SimpleNamespace(error_code="TIMEOUT")) is False


# -- digital gain -----------------------------------------------------------


def _fresh_stream():
    stream = object.__new__(UHDStream)
    stream._digital_gain = None
    return stream


def test_scaled_fills_the_cu8_range():
    """Sem ganho, um sinal fraco vira 1 LSB e o espectro integrado achata."""
    stream = _fresh_stream()
    fraco = np.full(1024, 0.001 + 0.0j, dtype=np.complex64)

    escalado = stream._scaled(fraco)

    assert np.abs(escalado).max() <= 1.0
    assert np.abs(escalado).max() > 0.8
    assert stream._digital_gain == pytest.approx(900.0)


def test_scaled_reduz_quando_o_sinal_chega_forte():
    stream = _fresh_stream()
    stream._scaled(np.full(64, 0.001 + 0.0j, dtype=np.complex64))  # ganho alto
    forte = np.full(64, 0.5 + 0.0j, dtype=np.complex64)

    escalado = stream._scaled(forte)

    assert np.abs(escalado).max() <= 1.0


def test_scaled_nao_congela_no_transiente_de_sintonia():
    """O primeiro bloco traz o transiente; o regime estacionário é muito menor."""
    stream = _fresh_stream()
    stream._scaled(np.full(64, 0.05 + 0.0j, dtype=np.complex64))  # transiente
    ganho_inicial = stream._digital_gain

    stream._scaled(np.full(64, 1e-4 + 0.0j, dtype=np.complex64))  # regime

    assert stream._digital_gain > ganho_inicial * 10


def test_scaled_respeita_o_teto_de_ganho():
    stream = _fresh_stream()
    stream._scaled(np.full(64, 1e-9 + 0.0j, dtype=np.complex64))

    assert stream._digital_gain <= MAX_DIGITAL_GAIN


# -- twelve bits ------------------------------------------------------------


def test_the_usrp_block_carries_sixteen_bit_samples():
    """CI16: uma amostra de 8 bits deixa um sinal fraco com um ou dois códigos."""
    stream = object.__new__(UHDStream)
    stream._digital_gain = None

    amostras = complex_to_ci16(np.array([0.5 + 0.5j, -0.5 - 0.5j]))

    assert amostras.dtype == np.int16
    assert amostras.tolist() == [[1024, 1024], [-1024, -1024]]


def test_ci16_conversion_respects_the_twelve_bit_full_scale():
    amostras = complex_to_ci16(np.array([2.0 + 0.0j]))  # acima da faixa
    assert amostras[0, 0] == int(CI16_FULL_SCALE)  # satura em vez de enrolar


def test_stream_block_accepts_ci16():
    block = StreamBlock(
        samples=np.zeros((4, 2), dtype=np.int16),
        sample_index=0,
        sample_rate=2.4e6,
        center_frequency=1.42e9,
    )
    assert block.format == "CI16"
    assert block.nbytes == 16


def test_stream_block_still_rejects_unknown_dtypes():
    with pytest.raises(ValueError, match="CU8"):
        StreamBlock(
            samples=np.zeros((4, 2), dtype=np.float32),
            sample_index=0,
            sample_rate=2.4e6,
            center_frequency=1.42e9,
        )
