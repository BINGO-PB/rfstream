from rfstream import RFControlClient, RFDevice, XArrayReader

ctl = RFControlClient("127.0.0.1", 50001)
ctl.set_center_freq(1420e6)
ctl.set_sample_rate(2.4e6)
ctl.start()

stream = RFDevice("udp://0.0.0.0:50000").setup_stream("CU8")
stream.start()
try:
    ds = XArrayReader(stream).read(65536)
    print(ds)
finally:
    stream.stop()
    ctl.stop()
