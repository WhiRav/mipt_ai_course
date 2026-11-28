#!/bin/sh
# Build the pinned simulator without changing the project's Git state or PATH.
set -eu
root=$(CDPATH='' cd -- "$(dirname -- "$0")/.." && pwd)
source_dir="$root/.local/src/rules"
bin_dir="$root/.local/bin"
url=https://github.com/BattlesnakeOfficial/rules.git
tag=v1.2.3
revision=1940f03d40a2bf17fdd2643030e8518023c7471d

mkdir -p "$root/.local/src" "$bin_dir"
if [ ! -e "$source_dir" ]; then
    git clone --depth 1 --branch "$tag" "$url" "$source_dir"
fi
if [ ! -d "$source_dir/.git" ] ||
   [ "$(git -C "$source_dir" rev-parse HEAD)" != "$revision" ] ||
   [ -n "$(git -C "$source_dir" status --porcelain --untracked-files=all)" ]; then
    echo "Expected a clean Rules checkout at $revision in $source_dir" >&2
    exit 1
fi

tmp=$(mktemp -d "$bin_dir/.battlesnake.XXXXXX")
trap 'rm -r -- "$tmp"' EXIT
(cd "$source_dir" && GOWORK=off go build -mod=readonly -trimpath -o "$tmp/battlesnake" ./cli/battlesnake/main.go)
mv -- "$tmp/battlesnake" "$bin_dir/battlesnake"
printf 'Battlesnake Rules %s (%s): %s/battlesnake\n' "$tag" "$revision" "$bin_dir"
