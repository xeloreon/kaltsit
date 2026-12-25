#!/usr/bin/env bash
# Wrap dist/kaltsit (from `make build`) into dist/kaltsit_<version>_amd64.deb.
set -euo pipefail

cd "$(dirname "$0")/../.."
binary=dist/kaltsit
[ -x "$binary" ] || { echo "no $binary; run make build first" >&2; exit 1; }

python=$( [ -x .venv/bin/python ] && echo .venv/bin/python || echo python3 )
version=$("$python" -c "import tomllib; print(tomllib.load(open('pyproject.toml', 'rb'))['project']['version'])")
# The binary needs at least the glibc it was built against.
glibc=$(ldd --version | head -1 | awk '{print $NF}')
deb="dist/kaltsit_${version}_amd64.deb"

root=$(mktemp -d)
trap 'rm -rf "$root"' EXIT

install -Dm755 "$binary" "$root/usr/bin/kaltsit"

mkdir -p "$root/DEBIAN"
cat > "$root/DEBIAN/control" <<EOF
Package: kaltsit
Version: ${version}
Architecture: amd64
Maintainer: xeloreon <iqrobanyuanto12345@gmail.com>
Installed-Size: $(du -sk --exclude=DEBIAN "$root" | cut -f1)
Depends: libc6 (>= ${glibc}), libportaudio2, libopus0
Section: utils
Priority: optional
Homepage: https://github.com/xeloreon/kaltsit
Description: Kal'tsit, a voice and text AI companion
 One persistent assistant with memory, web search, read-only file access and
 approved shell commands, reachable from a terminal console, a local voice
 call and Discord text and voice.
EOF

dpkg-deb --root-owner-group --build "$root" "$deb" >/dev/null
echo "$deb"
