import json
from pathlib import Path

from rfstream import RFDevice

out = Path("capture.cu8")
dev = RFDevice("udp://0.0.0.0:50000")
s = dev.setup_stream("CU8")
s.start()

first = None
with out.open("wb") as f:
    try:
        for _ in range(100):
            b = s.read(65536)
            first = first or b
            f.write(b.samples.tobytes())
    finally:
        s.stop()

if first:
    out.with_suffix(".json").write_text(
        json.dumps(
            {
                "format": "CU8",
                "sample_rate": first.sample_rate,
                "center_frequency": first.center_frequency,
            },
            indent=2,
        )
    )
