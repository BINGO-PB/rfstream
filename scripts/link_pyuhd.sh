#!/usr/bin/env bash
# Make pyuhd importable inside a virtualenv.
#
# The ``uhd`` package on PyPI only ships Windows wheels, so on Linux the Python
# bindings have to come from the UHD build itself. A source install puts them in
# ``<prefix>/lib/python*/site-packages`` (``/usr/local`` for a build from source,
# ``/usr/lib/python3/dist-packages`` for the distribution package) — outside the
# virtualenv, where plain ``pip install`` cannot reach them.
#
# This script links just the binding (``uhd/`` plus ``libpyuhd*.so``) into the
# active environment, so nothing else from the system site-packages leaks in and
# the virtualenv keeps its own numpy et al.
#
# Usage:
#   scripts/link_pyuhd.sh                 # usa o venv ativo (ou .venv do repo)
#   scripts/link_pyuhd.sh /caminho/venv   # escolhe o ambiente
#   UHD_PYTHON_SITE=/opt/uhd/lib/python3.12/site-packages scripts/link_pyuhd.sh

set -euo pipefail

VENV="${1:-${VIRTUAL_ENV:-$(cd "$(dirname "$0")/.." && pwd)/.venv}}"
TARGET="$VENV/lib/python3.*/site-packages"

shopt -s nullglob
DESTINATIONS=($TARGET)
shopt -u nullglob
if [[ ${#DESTINATIONS[@]} -eq 0 ]]; then
    echo "não encontrei site-packages em $VENV (o venv existe?)" >&2
    exit 1
fi
DEST="${DESTINATIONS[0]}"

if [[ -n "${UHD_PYTHON_SITE:-}" ]]; then
    SOURCES=("$UHD_PYTHON_SITE")
else
    shopt -s nullglob
    SOURCES=(
        /usr/local/lib/python3.*/site-packages
        /usr/local/lib/python3/dist-packages
        /usr/lib/python3/dist-packages
    )
    shopt -u nullglob
fi

found=""
for candidate in "${SOURCES[@]}"; do
    if compgen -G "$candidate/libpyuhd*.so" >/dev/null || [[ -d "$candidate/uhd" ]]; then
        found="$candidate"
        break
    fi
done

if [[ -z "$found" ]]; then
    cat >&2 <<'EOF'
Nenhum binding do pyuhd encontrado.

No Linux eles vêm do build do UHD, não do PyPI:
    sudo apt install libuhd-dev python3-uhd      # pacote da distribuição, ou
    cmake -DENABLE_PYTHON_API=ON .. && make -j   # a partir do código do UHD
Depois aponte o caminho: UHD_PYTHON_SITE=... scripts/link_pyuhd.sh
EOF
    exit 1
fi

echo "bindings em: $found"
echo "ambiente:    $DEST"

linked=0
for path in "$found"/uhd "$found"/libpyuhd*.so; do
    [[ -e "$path" ]] || continue
    name="$(basename "$path")"
    if [[ -e "$DEST/$name" && ! -L "$DEST/$name" ]]; then
        echo "  $name já existe e não é link — deixando como está"
        continue
    fi
    ln -sfn "$path" "$DEST/$name"
    echo "  ligado: $name"
    linked=$((linked + 1))
done

if [[ $linked -eq 0 ]]; then
    echo "nada a fazer" >&2
    exit 1
fi

"$VENV/bin/python" - <<'EOF'
import uhd

print("import uhd OK:", uhd.__file__)
EOF
