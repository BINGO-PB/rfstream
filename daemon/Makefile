# rfstreamd - RTL-SDR to UDP CU8 acquisition daemon.
#
# Build on the acquisition host, not on the workstation: the binary links against
# that machine's librtlsdr (the Raspberry Pi is armv7l, the workstation x86-64).
# `make deploy` does exactly that over ssh.  See docs/HARDWARE.md.

CC      ?= cc
CFLAGS  ?= -O2 -Wall -Wextra -std=c11
CFLAGS  += -pthread
LDLIBS  += -lrtlsdr -pthread

PREFIX  ?= /usr/local
BINDIR  ?= $(PREFIX)/bin
DESTDIR ?=

REMOTE     ?= uirapuru@192.168.10.2
REMOTE_DIR ?= rfstreamd

TARGET := rfstreamd
SOURCE := src/rfstreamd.c

.PHONY: all clean install uninstall deploy install-remote help

all: $(TARGET)

$(TARGET): $(SOURCE)
	$(CC) $(CFLAGS) -o $@ $< $(LDLIBS)

install: $(TARGET)
	install -D -m 0755 $(TARGET) $(DESTDIR)$(BINDIR)/$(TARGET)

uninstall:
	rm -f $(DESTDIR)$(BINDIR)/$(TARGET)

deploy:
	ssh $(REMOTE) 'mkdir -p $(REMOTE_DIR)/src'
	rsync -a --delete src/ $(REMOTE):$(REMOTE_DIR)/src/
	rsync -a Makefile $(REMOTE):$(REMOTE_DIR)/Makefile
	ssh $(REMOTE) 'cd $(REMOTE_DIR) && make'

# Install on the acquisition host: binary, systemd unit and the arguments file.
# Edits to /etc/default/rfstreamd are preserved; this only rewrites the unit.
install-remote:
	ssh $(REMOTE) 'cd $(REMOTE_DIR) && sudo install -m 0755 rfstreamd /usr/local/bin/rfstreamd'
	rsync -a systemd/ $(REMOTE):/tmp/rfstreamd-systemd/
	ssh $(REMOTE) 'sudo install -m 0644 /tmp/rfstreamd-systemd/rfstreamd.service /etc/systemd/system/rfstreamd.service && \
		sudo install -m 0644 --backup=numbered /tmp/rfstreamd-systemd/rfstreamd.default /etc/default/rfstreamd && \
		sudo systemctl daemon-reload && sudo systemctl enable --now rfstreamd && \
		systemctl --no-pager --lines=5 status rfstreamd'

clean:
	rm -f $(TARGET)

help:
	@echo "rfstreamd build targets"
	@echo "  all             build ./$(TARGET) (needs librtlsdr-dev)"
	@echo "  install         install into $(DESTDIR)$(BINDIR)"
	@echo "  uninstall       remove the installed binary"
	@echo "  deploy          rsync the source to $(REMOTE) and build there"
	@echo "  install-remote  install binary + systemd unit on $(REMOTE) (needs sudo)"
	@echo "  clean           remove the binary"
