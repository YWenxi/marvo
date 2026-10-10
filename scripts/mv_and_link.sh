#!/usr/bin/env bash
# mv_and_link.sh SRC_DIR DST_DIR
#
# Moves SRC_DIR to DST_DIR, then creates a symlink at SRC_DIR pointing to DST_DIR.
#
# Examples:
#   mv_and_link.sh /data/ckpts /mnt/bigdisk/ckpts
#     -> moves /data/ckpts to /mnt/bigdisk/ckpts, then
#        /data/ckpts -> /mnt/bigdisk/ckpts
#
#   mv_and_link.sh /data/ckpts /mnt/bigdisk
#     -> if /mnt/bigdisk is an existing directory, SRC lands INSIDE it:
#        /mnt/bigdisk/ckpts, and /data/ckpts -> /mnt/bigdisk/ckpts

set -euo pipefail

if [[ $# -ne 2 ]]; then
    echo "usage: $0 SRC_DIR DST_DIR" >&2
    exit 2
fi

src="$(realpath -m "$1")"
dst_arg="$2"

[[ -d "$src" ]] || { echo "error: source '$src' is not an existing directory" >&2; exit 1; }
[[ -L "$src" ]] && { echo "error: source '$src' is already a symlink" >&2; exit 1; }

# If dst is an existing directory, mv would place src inside it; resolve the
# final target path accordingly.
if [[ -d "$dst_arg" ]]; then
    dst="$(realpath -m "$dst_arg")/$(basename "$src")"
else
    dst="$(realpath -m "$dst_arg")"
fi

[[ "$src" != "$dst" ]] || { echo "error: source and destination are the same ($src)" >&2; exit 1; }
[[ ! -e "$dst" ]] || { echo "error: destination '$dst' already exists" >&2; exit 1; }

mkdir -p "$(dirname "$dst")"

# Same filesystem: mv is just a rename (instant, no data copy) — do it directly.
# Cross-filesystem: mv silently copies byte-by-byte, so route the copy through
# pv to show a live progress bar / rate / ETA against the total size.
src_dev="$(stat -c %d "$src")"
dst_dev="$(stat -c %d "$(dirname "$dst")")"

if [[ "$src_dev" == "$dst_dev" ]]; then
    echo "moving $src -> $dst (same filesystem, rename only)"
    mv -- "$src" "$dst"
else
    size="$(du -sb "$src" | cut -f1)"
    echo "moving $src -> $dst (cross-filesystem copy, $(numfmt --to=iec "$size" 2>/dev/null || echo "$size bytes"))"
    if command -v pv >/dev/null 2>&1; then
        tar -C "$src" -cpf - . | pv -s "$size" -N mv | tar -C "$(dirname "$dst")" -xpf - --one-top-level="$(basename "$dst")"
    elif command -v rsync >/dev/null 2>&1; then
        rsync -a --info=progress2 --no-inc-recursive "$src/" "$dst/"
    else
        echo "hint: install 'pv' or 'rsync' for a live progress bar; copying silently..." >&2
        cp -a "$src" "$dst"
    fi
    rm -rf -- "$src"
fi

ln -s -- "$dst" "$src"
echo "linked  $src -> $dst"
