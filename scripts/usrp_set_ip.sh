#!/usr/bin/env bash
# Fix the IP address of a USRP2 / N-Series device (USRP2, N200, N210).
#
# These radios keep their address in the motherboard EEPROM, so UHD cannot find
# them anywhere else. Two things trip the procedure up in practice, and both are
# handled here:
#
#   * the device only answers once the host has a matching FPGA image, which
#     UHD keeps in its own prefix — a source build in /usr/local without
#     ``uhd_images_downloader`` run leaves the radio invisible;
#   * the new FPGA image only starts after a power cycle, and until then every
#     UHD tool reports "Expected FPGA compatibility number ..., but got ...".
#
# Usage:
#   scripts/usrp_set_ip.sh 192.168.10.2 192.168.10.13
#   IMAGES=/srv/uhd-images scripts/usrp_set_ip.sh 192.168.10.2 192.168.10.13
#
# The address must not collide with another machine: an appliance on the same
# IP makes the radio answer ARP only half of the time, which looks like
# "sometimes the USRP is not detected".

set -euo pipefail

IP_OLD="${1:?uso: $0 <ip-atual> <ip-novo> [dir-de-imagens]}"
IP_NEW="${2:?uso: $0 <ip-atual> <ip-novo> [dir-de-imagens]}"
IMAGES="${3:-${IMAGES:-$HOME/uhd-images}}"

find_tool() {
    local name="$1"
    command -v "$name" 2>/dev/null || {
        for prefix in /usr/local/bin /usr/bin /opt/uhd/bin; do
            [[ -x "$prefix/$name" ]] && { echo "$prefix/$name"; return 0; }
        done
        return 1
    }
}

say() { printf '\n== %s ==\n' "$*"; }

UHD_FIND="$(find_tool uhd_find_devices)" || { echo "uhd_find_devices não encontrado"; exit 1; }
UHD_LOADER="$(find_tool uhd_image_loader)" || { echo "uhd_image_loader não encontrado"; exit 1; }
UHD_PROBE="$(find_tool uhd_usrp_probe)" || { echo "uhd_usrp_probe não encontrado"; exit 1; }

say "imagens em $IMAGES"
mkdir -p "$IMAGES"
if ! compgen -G "$IMAGES/usrp_n2*_fpga.bin" >/dev/null; then
    DOWNLOADER="$(find_tool uhd_images_downloader)" || {
        echo "sem imagens e sem uhd_images_downloader; instale o pacote de imagens"; exit 1
    }
    "$DOWNLOADER" -i "$IMAGES" -t 'usrp2_n.*' -y
fi
export UHD_IMAGES_DIR="$IMAGES"

say "rádio em $IP_OLD"
"$UHD_FIND" --args "addr=$IP_OLD" | grep -E 'serial|addr|product|type' || {
    echo "nada respondeu em $IP_OLD — confira cabo, energia e se o IP não está em conflito"
    exit 1
}

say "compatibilidade do FPGA"
if ! "$UHD_PROBE" --args "addr=$IP_OLD" >/dev/null 2>&1; then
    echo "gravando firmware/FPGA compatíveis com este UHD..."
    "$UHD_LOADER" --args "type=usrp2,addr=$IP_OLD"
    cat <<'EOF'

O rádio agora precisa de um ciclo de energia: ele carrega o FPGA do cartão SD
no boot, e até reiniciar todos os utilitários reclamam de compatibilidade.
Desligue e ligue o USRP (ou o PDU/switch que o alimenta) e rode este script
de novo — ele retoma daqui.
EOF
    exit 2
fi

say "gravando ip-addr=$IP_NEW"
BURN="$(find_tool usrp_burn_mb_eeprom)" || BURN="$IMAGES/usrp_burn_mb_eeprom"
if [[ ! -x "$BURN" ]]; then
    SOURCE="${UHD_SOURCE:-/opt/uhd}"
    if [[ ! -f "$SOURCE/host/utils/usrp_burn_mb_eeprom.cpp" ]]; then
        echo "usrp_burn_mb_eeprom ausente e fonte não encontrado em $SOURCE"
        echo "defina UHD_SOURCE com o diretório do código do UHD"; exit 1
    fi
    echo "compilando usrp_burn_mb_eeprom..."
    g++ -O2 -std=c++17 -o "$BURN" "$SOURCE/host/utils/usrp_burn_mb_eeprom.cpp" \
        -I/usr/local/include -L/usr/local/lib \
        -luhd -lboost_program_options -lboost_system -lboost_filesystem -lpthread
fi

# As chaves dependem do modelo (N200 tem ``subnet``/``gateway``, não
# ``ip-subnet``/``ip-gateway``): só escreve o que a EEPROM realmente tem.
KEYS="$("$BURN" --args "addr=$IP_OLD" --read-all 2>/dev/null \
    | sed -n 's/.*EEPROM \["\([a-z0-9-]*\)"\].*/\1/p')"
VALUES="ip-addr=$IP_NEW"
if grep -qx subnet <<<"$KEYS"; then
    VALUES="$VALUES,subnet=${SUBNET:-255.255.255.0}"
fi
"$BURN" --args "addr=$IP_OLD" --values "$VALUES"

say "verificando $IP_NEW"
sleep 3
if "$UHD_FIND" --args "addr=$IP_NEW" | grep -qE 'serial'; then
    echo
    echo "IP fixado em $IP_NEW. Use:"
    echo "  uhd_find_devices --args=\"addr=$IP_NEW\""
    echo "e no console: [discovery] uhd_addrs = [\"$IP_NEW\"]"
    exit 0
fi

cat <<EOF
O novo endereço está gravado, mas o rádio ainda responde em $IP_OLD: as
configurações de rede são lidas no boot. Desligue e ligue o USRP e ele subirá
em $IP_NEW.
EOF
exit 3
