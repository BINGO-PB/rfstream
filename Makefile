PY ?= .venv/bin/python
RUFF ?= $(PY) -m ruff
PYTEST ?= $(PY) -m pytest
MYPY ?= $(PY) -m mypy
MYST ?= npx -y mystmd@1.3.0
# Interpreter that can import GNU Radio.  It cannot be the project venv: GNU Radio
# here is the Python 3.10 conda env /opt/miniforge3/envs/gnuradio310, while the
# venv is Python 3.12 (compiled extensions are ABI-specific).  Override with
# GR_PY=/path/to/python.  See `make gr-info` and docs/DESIGN.md.
GR_PY ?= $(shell [ -x /opt/miniforge3/envs/gnuradio310/bin/python ] \
	&& echo /opt/miniforge3/envs/gnuradio310/bin/python || echo python3)

.PHONY: help install test test-fast lint format typecheck coverage check gr-info flow-check flow-live flow-channel-map campaign usb-reset docs docs-serve daemon daemon-install clean

help:
	@echo "rfstream development targets"
	@echo "  install    install the package with the dev extras"
	@echo "  test       run the full test suite"
	@echo "  test-fast  run the test suite, stopping at the first failure"
	@echo "  lint       run ruff check"
	@echo "  format     run ruff format and ruff check --fix"
	@echo "  typecheck  run mypy over the package"
	@echo "  coverage   run the tests with a coverage report"
	@echo "  check      lint + typecheck + test"
	@echo "  gr-info           show which interpreter/GNU Radio the flow uses"
	@echo "  flow-check        run the headless MiniCorneta flow smoke test"
	@echo "  flow-live         acquire from the appliance and run the flow on it"
	@echo "  flow-channel-map  verify the channelizer output ordering"
	@echo "  campaign          warm-up, hot/cold loads and sky, chain by chain"
	@echo "  usb-reset         list the RTL-SDRs, or reset the port (ARGS=--reset)"
	@echo "  docs       build the MyST site into _build/site"
	@echo "  docs-serve serve the MyST docs locally"
	@echo "  daemon     build the RTL-SDR daemon on the acquisition host"
	@echo "  daemon-install  install it there as a systemd service"
	@echo "  clean      remove caches and build artefacts"

install:
	$(PY) -m pip install -e '.[dev]'

test:
	$(PYTEST) -q

test-fast:
	$(PYTEST) -q -x

lint:
	$(RUFF) check .

format:
	$(RUFF) check --fix .
	$(RUFF) format .

typecheck:
	$(MYPY)

coverage:
	$(PYTEST) -q --cov=rfstream --cov-report=term-missing

check: lint typecheck test

# Shows and verifies the interpreter used for the GNU Radio flow, so a missing
# or mismatched environment is caught here instead of inside a flow run.
gr-info:
	@$(GR_PY) -c "import sys; from gnuradio import gr; print('GR_PY   ', sys.executable); print('python  ', sys.version.split()[0]); print('gnuradio', gr.version())" \
		|| { echo 'GR_PY has no usable GNU Radio: set GR_PY=/path/to/python'; exit 1; }
	@$(GR_PY) -c "import numpy; print('numpy   ', numpy.__version__)"

# Needs gnuradio + h5py on $(GR_PY).  No hardware: sources are synthetic.
flow-check:
	PYTHONPATH=python $(GR_PY) examples/gnuflow_smoke.py

# Real mode: acquire from the appliance and push it through the flow into HDF5.
flow-live:
	PYTHONPATH=python $(GR_PY) examples/gnuflow_live.py $(FLOW_LIVE_ARGS)

flow-channel-map:
	PYTHONPATH=python $(GR_PY) examples/gnuflow_channel_map.py

# Calibration campaign: warm-up, hot load, cold load and sky, one chain at a time.
# Needs rfstreamd running and a streaming client; add --dry-run to see the plan.
campaign:
	PYTHONPATH=python $(GR_PY) examples/calibration_campaign.py $(CAMPAIGN_ARGS)

# Reset the RTL-SDR port when the dongle falls off the bus (see docs/HARDWARE.md).
# `make usb-reset` only lists the devices; `make usb-reset ARGS="--reset --escalate"`
# applies the unbind/bind cycle.
usb-reset:
	PYTHONPATH=python $(PY) -m rfstream.usb $(ARGS)

docs:
	$(MYST) build --site

docs-serve:
	$(MYST) start

# The daemon links against the acquisition host's librtlsdr, so it is built
# there; `make -C daemon` builds a local copy for development on that host.
daemon:
	$(MAKE) -C daemon deploy

daemon-install:
	$(MAKE) -C daemon install-remote

clean:
	rm -rf _build .pytest_cache
	find . -name __pycache__ -prune -exec rm -rf {} +
