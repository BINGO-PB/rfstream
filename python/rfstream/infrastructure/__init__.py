"""Infrastructure: everything that talks to the outside world.

Adapters for the devices (fake, file, UDP daemon, USRP), for storage (HDF5
spectra, the session journal, the raw recorder) and for the host (USB reset).
They implement the contracts in :mod:`rfstream.domain` and may import it; the
reverse is forbidden and checked by ``tests/test_architecture.py``.
"""
