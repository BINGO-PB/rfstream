from rfstream import RFDevice

dev = RFDevice("udp://0.0.0.0:50000")
s = dev.setup_stream("CU8")
s.start()
try:
    while True:
        b = s.read(65536)
        print(
            f"udp seq={b.sequence} index={b.sample_index} n={b.nsamples} "
            f"lost={b.lost_packets} peer={b.metadata['peer']}"
        )
finally:
    s.stop()
