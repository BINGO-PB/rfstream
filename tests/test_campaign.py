"""Tests for the calibration campaign, with a fake client and a stub flow.

The campaign is deliberately split from the hardware and from GNU Radio: it drives
an :class:`~rfstream.client.RFClient` and a flow module, so the whole sequence —
warm-up discarding, the three products, the manifest, resuming — is exercised here
against the in-process fake source and a stub flow.  Only the field campaign runs
the real ``python/gnuflow/minicorneta.py`` on a real RTL-SDR.
"""

from __future__ import annotations

import json
import textwrap
from datetime import datetime, timezone
from pathlib import Path

import pytest

pytest.importorskip("h5py")

from rfstream.campaign import (
    CAMPAIGN_SCHEMA,
    CalibrationCampaign,
    CampaignReport,
    CampaignStage,
    StageProgress,
    default_campaign_name,
    default_stages,
    inspect_product,
)
from rfstream.client import RFClient, RFClientStateError
from rfstream.hdf5 import FULLBAND_NAME
from rfstream.observation import DATA_SUFFIX

STUB_FLOW = '''
"""A stub flow: integrates CU8 into one full-band spectrum group."""

from __future__ import annotations

import numpy as np

from rfstream.analysis.cu8 import cu8_to_complex
from rfstream.hdf5 import FULLBAND_NAME, HDF5SpectrumWriter


class StubFlow:
    """Minimal flow object following the processor contract."""

    def __init__(
        self,
        output,
        *,
        fft_size=64,
        title=None,
        samp_rate=2.4e6,
        center_frequency=1.42e9,
        overwrite=True,
        **options,
    ):
        self.writer = HDF5SpectrumWriter(
            output,
            title=title or "stub",
            attrs={"sample_rate": samp_rate, "center_frequency": center_frequency},
            overwrite=overwrite,
        )
        self.channel = self.writer.add_channel(
            FULLBAND_NAME,
            frequency=np.linspace(
                center_frequency - samp_rate / 2, center_frequency + samp_rate / 2, fft_size
            ),
            fullband=True,
            sample_rate=samp_rate,
            center_frequency=center_frequency,
        )
        self.fft_size = fft_size
        self.pending = np.empty(0, dtype=np.complex64)
        self.seen = 0
        self.rows = 0
        self.options = options

    def start(self):
        return None

    def push(self, samples):
        data = cu8_to_complex(samples)
        block = np.concatenate((self.pending, data))
        frames = max(0, (block.size - self.fft_size) // self.fft_size)
        for index in range(frames):
            frame = block[index * self.fft_size : (index + 1) * self.fft_size]
            power = np.abs(np.fft.fftshift(np.fft.fft(frame))) ** 2 / self.fft_size ** 2
            self.channel.append(power, timestamp=1_800_000_000.0 + self.rows)
            self.rows += 1
        self.pending = block[frames * self.fft_size :].copy()
        self.seen += int(data.size)

    def close_input(self):
        return None

    def wait_processed(self, samples, *, timeout=10.0, poll_interval=0.01, slack=0):
        return self.seen >= samples

    def report(self):
        return {"rows": {FULLBAND_NAME: self.rows}}

    def close(self):
        self.writer.close()


def build_flow(output, **options):
    """Factory the processor looks for."""
    return StubFlow(output, **options)
'''


@pytest.fixture
def stub_flow(tmp_path: Path) -> Path:
    """Write the stub flow module and return its path."""
    path = tmp_path / "stub_flow.py"
    path.write_text(textwrap.dedent(STUB_FLOW), encoding="utf-8")
    return path


@pytest.fixture
def quick_stages() -> list[CampaignStage]:
    """The standard sequence with durations short enough for a test."""
    return [
        CampaignStage(
            name=stage.name,
            duration=0.05,
            instruction=stage.instruction,
            records=stage.records,
        )
        for stage in default_stages()
    ]


def campaign(
    client: RFClient | None,
    output_dir: Path,
    stages: list[CampaignStage],
    *,
    flow: Path | None = None,
    **kwargs: object,
) -> CalibrationCampaign:
    """Build a campaign with the test defaults."""
    return CalibrationCampaign(
        client=client,
        output_dir=output_dir,
        flow=flow,
        stages=stages,
        block_samples=4096,
        progress_seconds=0.0,
        **kwargs,
    )


def test_default_stages_are_the_agreed_timeline() -> None:
    """10 min of warm-up, 10 min hot, 10 min cold, 30 min of sky."""
    stages = default_stages()
    assert [stage.name for stage in stages] == ["warmup", "hot", "cold", "sky"]
    assert [stage.duration for stage in stages] == [600.0, 600.0, 600.0, 1800.0]
    assert [stage.records for stage in stages] == [False, True, True, True]
    assert "hot" in stages[1].instruction


def test_stage_rejects_bad_names_and_durations() -> None:
    with pytest.raises(ValueError, match="invalid observation name"):
        CampaignStage(name="hot/load", duration=1.0)
    with pytest.raises(ValueError, match="positive duration"):
        CampaignStage(name="hot", duration=0.0)
    with pytest.raises(ValueError, match="only the 'warmup' stage"):
        CampaignStage(name="hot", duration=1.0, records=False)


def test_campaign_validates_its_own_configuration() -> None:
    with pytest.raises(ValueError, match="mutually exclusive"):
        CalibrationCampaign(output_dir=".", overwrite=True, skip_existing=True)
    duplicate = [CampaignStage(name="hot", duration=1.0), CampaignStage(name="hot", duration=1.0)]
    with pytest.raises(ValueError, match="duplicate stage name"):
        CalibrationCampaign(output_dir=".", stages=duplicate)
    with pytest.raises(ValueError, match="invalid observation name"):
        CalibrationCampaign(output_dir=".", campaign="a/b")


def test_products_are_named_by_chain_and_stage(tmp_path: Path) -> None:
    stages = default_stages()
    raw = campaign(None, tmp_path, stages)
    spectra = campaign(None, tmp_path, stages, flow="flow.py")
    assert raw.product_path("v", stages[1]) == tmp_path / f"v_hot{DATA_SUFFIX}"
    assert spectra.product_path("v", stages[1]) == tmp_path / "v_hot.h5"
    assert raw.title_for("v", stages[1]) == "v-hot"
    titled = campaign(None, tmp_path, stages, flow="f.py", campaign="c1")
    assert titled.title_for("v", stages[1]) == "c1-v-hot"


def test_plan_needs_no_hardware(tmp_path: Path) -> None:
    stages = default_stages()
    plan = campaign(None, tmp_path, stages, flow="flow.py").plan(["v", "h"])
    assert [entry["stage"] for entry in plan] == ["warmup", "hot", "cold", "sky"] * 2
    assert plan[0]["records"] is False
    assert plan[1]["product"] == str(tmp_path / "v_hot.h5")
    assert plan[4]["chain"] == "h"


def test_campaign_refuses_an_automatic_gain(tmp_path: Path) -> None:
    """An AGC would follow the load change and destroy the Y-factor relation."""
    radio = RFClient.fake(seed=3)
    radio.configure(center_frequency=1.42e9, sample_rate=240_000.0, gain="auto")
    radio.start()
    try:
        with pytest.raises(ValueError, match="fixed gain"):
            campaign(radio, tmp_path, default_stages()).preflight(["v"])
    finally:
        radio.stop()
        radio.disconnect()


def test_campaign_needs_a_streaming_client(tmp_path: Path) -> None:
    radio = RFClient.fake(seed=3)
    radio.configure(center_frequency=1.42e9, sample_rate=240_000.0, gain=40)
    with pytest.raises(RFClientStateError, match="streaming"):
        campaign(radio, tmp_path, default_stages()).preflight(["v"])
    radio.disconnect()


def test_preflight_rejects_an_empty_chain_list(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="at least one chain"):
        campaign(None, tmp_path, default_stages()).preflight([])


def test_warm_up_discards_but_reads(radio_client: RFClient, tmp_path: Path) -> None:
    stages = default_stages(warmup=0.05, hot=0.05, cold=0.05, sky=0.05)
    result = campaign(radio_client, tmp_path, stages).execute("v", stages[0])
    assert result.path is None
    assert result.samples > 0
    assert result.rows == 0
    assert not list(tmp_path.glob("*"))


def test_sequence_writes_a_product_per_recording_stage(
    radio_client: RFClient, tmp_path: Path, stub_flow: Path
) -> None:
    stages = default_stages(warmup=0.05, hot=0.05, cold=0.05, sky=0.05)
    events: list[tuple[str, str, int]] = []
    report = campaign(radio_client, tmp_path, stages, flow=stub_flow).run(
        ["v"],
        before_stage=lambda chain, stage, index, total: events.append((chain, stage.name, index)),
        after_stage=lambda result: events.append((result.chain, result.stage, result.rows)),
    )

    assert len(report) == 4
    assert report.chains() == ["v"]
    assert not (tmp_path / "v_warmup.h5").exists()
    for stage in ("hot", "cold", "sky"):
        assert (tmp_path / f"v_{stage}.h5").exists()
    # The engine ran in order: announce, then acquire, for every stage.
    assert [event[1] for event in events[::2]] == ["warmup", "hot", "cold", "sky"]
    assert events[2][2] > 0  # the hot stage wrote rows

    hot = report.find("v", "hot")
    assert hot is not None
    assert hot.title == "v-hot"
    assert hot.rows > 0
    assert hot.samples > 0
    assert hot.gain == 40.0
    assert hot.sample_rate == pytest.approx(240_000.0)

    manifest = json.loads((tmp_path / "campaign.json").read_text(encoding="utf-8"))
    assert manifest["schema"] == CAMPAIGN_SCHEMA
    assert len(manifest["stages"]) == 4
    assert [entry["stage"] for entry in manifest["plan"]] == ["warmup", "hot", "cold", "sky"]


def test_manifest_merges_two_chains_from_two_invocations(
    radio_client: RFClient, tmp_path: Path, stub_flow: Path
) -> None:
    stages = default_stages(warmup=0.02, hot=0.02, cold=0.02, sky=0.02)
    campaign(radio_client, tmp_path, stages, flow=stub_flow).run(["v"])
    report = campaign(radio_client, tmp_path, stages, flow=stub_flow).run(["h"])

    assert report.chains() == ["v", "h"]
    assert len(report) == 8
    assert report.find("v", "sky") is not None
    assert report.find("h", "sky") is not None
    reloaded = CampaignReport.load(tmp_path)
    assert len(reloaded) == 8
    assert [entry["chain"] for entry in reloaded.plan] == ["v"] * 4 + ["h"] * 4


def test_existing_product_is_refused_unless_flagged(
    radio_client: RFClient, tmp_path: Path, stub_flow: Path
) -> None:
    stages = default_stages(warmup=0.02, hot=0.02, cold=0.02, sky=0.02)
    campaign(radio_client, tmp_path, stages, flow=stub_flow).run(["v"])
    fresh = campaign(radio_client, tmp_path, stages, flow=stub_flow)
    with pytest.raises(ValueError, match="already exists"):
        fresh.preflight(["v"])
    fresh.skip_existing = True
    assert len(fresh.preflight(["v"])) == 4  # the warm-up has no product to clash with


def test_skip_existing_reuses_the_manifest_record(
    radio_client: RFClient, tmp_path: Path, stub_flow: Path
) -> None:
    stages = default_stages(warmup=0.02, hot=0.02, cold=0.02, sky=0.02)
    first = campaign(radio_client, tmp_path, stages, flow=stub_flow).run(["v"])
    before = first.find("v", "hot")
    resumed = campaign(radio_client, tmp_path, stages, flow=stub_flow, skip_existing=True)
    report = resumed.run(["v"])

    hot = report.find("v", "hot")
    assert hot is not None
    assert before is not None
    assert hot.as_dict() == before.as_dict()  # the record already on disk is kept
    assert hot.samples > 0
    # ... and the warm-up is not repeated: the receiver is still at temperature.
    warmup = report.find("v", "warmup")
    assert warmup is not None
    assert warmup.as_dict() == first.find("v", "warmup").as_dict()


def test_skip_existing_describes_a_product_without_a_manifest(
    radio_client: RFClient, tmp_path: Path, stub_flow: Path
) -> None:
    stages = default_stages(warmup=0.02, hot=0.10, cold=0.02, sky=0.02)
    campaign(radio_client, tmp_path, stages, flow=stub_flow).run(["v"])
    (tmp_path / "campaign.json").unlink()

    resumed = campaign(radio_client, tmp_path, stages, flow=stub_flow, skip_existing=True)
    hot = resumed.run(["v"]).find("v", "hot")
    assert hot is not None
    assert hot.notes["resumed"] is True
    assert hot.samples == 0
    assert hot.rows > 0
    assert hot.path == tmp_path / "v_hot.h5"


def test_overwrite_replaces_a_product(
    radio_client: RFClient, tmp_path: Path, stub_flow: Path
) -> None:
    stages = default_stages(warmup=0.02, hot=0.02, cold=0.02, sky=0.02)
    campaign(radio_client, tmp_path, stages, flow=stub_flow).run(["v"])
    again = campaign(radio_client, tmp_path, stages, flow=stub_flow, overwrite=True)
    report = again.run(["v"])
    hot = report.find("v", "hot")
    assert hot is not None
    assert "resumed" not in hot.notes


def test_raw_recording_keeps_the_operator_annotations(
    radio_client: RFClient, tmp_path: Path
) -> None:
    stages = default_stages(warmup=0.02, hot=0.02, cold=0.02, sky=0.02)
    report = campaign(
        radio_client,
        tmp_path,
        stages,
        metadata={"t_hot": 300.0, "t_cold": 10.0},
    ).run(["v"])

    hot = report.find("v", "hot")
    assert hot is not None
    assert hot.path == tmp_path / f"v_hot{DATA_SUFFIX}"
    sidecar = json.loads((tmp_path / "v_hot.json").read_text(encoding="utf-8"))
    assert sidecar["extra"]["t_hot"] == 300.0
    assert sidecar["extra"]["chain"] == "v"
    assert sidecar["extra"]["campaign_stage"] == "hot"
    assert sidecar["extra"]["observation_id"] == "v-hot"
    assert report.find("v", "hot").samples == sidecar["sample_count"]


def test_inspect_product_describes_the_channels(
    radio_client: RFClient, tmp_path: Path, stub_flow: Path
) -> None:
    stages = default_stages(warmup=0.02, hot=0.10, cold=0.02, sky=0.02)
    campaign(radio_client, tmp_path, stages, flow=stub_flow).run(["v"])

    products = inspect_product(tmp_path / "v_hot.h5")
    assert list(products) == [FULLBAND_NAME]
    product = products[FULLBAND_NAME]
    assert product.rows > 0
    assert product.f0 == pytest.approx(1_420_405_751.0 - 120_000.0)
    assert product.f1 == pytest.approx(1_420_405_751.0 + 120_000.0)
    assert product.start is not None
    assert product.stop is not None
    assert product.stop >= product.start


def test_default_campaign_name_is_the_date_and_the_target() -> None:
    """The name identifies the campaign without opening the manifest."""
    moment = datetime(2026, 9, 29, 23, 30, tzinfo=timezone.utc)
    assert default_campaign_name("192.168.10.2", moment=moment) == "2026_09_29_192.168.10.2"
    assert default_campaign_name("uirapuru", fake=True, moment=moment) == "2026_09_29_fake"
    assert default_campaign_name("lab-01:50001", moment=moment) == "2026_09_29_lab-01-50001"
    assert default_campaign_name("", moment=moment) == "2026_09_29_local"


def test_manifest_records_the_campaign_name(
    radio_client: RFClient, tmp_path: Path, stub_flow: Path
) -> None:
    stages = default_stages(warmup=0.02, hot=0.02, cold=0.02, sky=0.02)
    named = campaign(radio_client, tmp_path, stages, flow=stub_flow, campaign="2026_09_29_uirapuru")
    report = named.run(["v"])

    assert report.campaign == "2026_09_29_uirapuru"
    hot = report.find("v", "hot")
    assert hot is not None
    assert hot.title == "2026_09_29_uirapuru-v-hot"
    assert report.plan[0]["title"] == "2026_09_29_uirapuru-v-warmup"
    assert CampaignReport.load(tmp_path).campaign == "2026_09_29_uirapuru"


def test_stage_progress_clamps_its_fraction() -> None:
    state = StageProgress(chain="v", stage="hot", elapsed=60.0, duration=600.0, samples=1)
    assert state.fraction == pytest.approx(0.1)
    late = StageProgress(chain="v", stage="hot", elapsed=900.0, duration=600.0, samples=1)
    assert late.fraction == 1.0
    assert StageProgress("v", "hot", 0.0, 0.0, 0).fraction == 1.0
