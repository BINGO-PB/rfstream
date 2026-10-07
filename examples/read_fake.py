from rfstream import RFDevice

dev = RFDevice("fake://")
dev.set_sample_rate(2.4e6)
dev.set_center_freq(1420e6)

s = dev.setup_stream("CU8")
s.start()
try:
    for _ in range(5):
        b = s.read(65536)
        print(
            f"fake index={b.sample_index} n={b.nsamples} "
            f"fc={b.center_frequency / 1e6:.6f} MHz fs={b.sample_rate / 1e6:.3f} MS/s"
        )
finally:
    s.stop()
