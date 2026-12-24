#!/usr/bin/env bash
# Sync with the GPU server (D-020). Run on the laptop, from anywhere in the repo.
#   scripts/sync_server.sh push   code, configs and docs: laptop -> server
#   scripts/sync_server.sh pull   outputs/ and results/:  server -> laptop
# Nothing is ever deleted on either side. Files are compared by checksum.
set -euo pipefail

SERVER="${FORCERES_SERVER:-adserver}"
REMOTE="${FORCERES_REMOTE:-forceres-vla/repo}"
cd "$(git rev-parse --show-toplevel)"

case "${1:-}" in
push)
    # Tracked files plus new files that are not ignored; results/ only ever flows back.
    list="$(mktemp)"
    trap 'rm -f "$list"' EXIT
    git ls-files --cached --others --exclude-standard | grep -v '^results/' |
        while IFS= read -r f; do if [ -e "$f" ]; then printf '%s\n' "$f"; fi; done >"$list"
    rsync -rlptci --files-from="$list" ./ "$SERVER:$REMOTE/"

    # Record which code version the server now holds; "-dirty" means uncommitted changes.
    # results/ is output, not code, so it does not count.
    version="$(git rev-parse --short=12 HEAD)"
    if [ -n "$(git status --porcelain -- . ':!results')" ]; then version="$version-dirty"; fi
    ssh "$SERVER" "printf '%s\n' '$version' > '$REMOTE/CODE_VERSION'"
    echo "pushed code version $version"
    ;;
pull)
    # Resume checkpoints and replay buffers stay on the server: too large for the laptop.
    # gpu_hours.csv is edited on the laptop, so the server's old copy must not replace it.
    for d in outputs results; do
        if ssh "$SERVER" "test -d '$REMOTE/$d'"; then
            mkdir -p "$d"
            # --backup keeps the laptop's copy as <file>.bak if the server's version differs.
            rsync -rltci --backup --suffix=.bak --exclude='checkpoints/' --exclude='replay_buffer*' --exclude='gpu_hours.csv' \
                "$SERVER:$REMOTE/$d/" "$d/"
        fi
    done
    echo "pulled outputs/ and results/"
    ;;
*)
    sed -n '2,5p' "$0"
    exit 2
    ;;
esac
