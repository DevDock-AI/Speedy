#!/bin/sh
# Speedy fast-mac test, for a Mac that already runs Qwen4 with Speedy:  ./fast-mac-test.sh [your Speedy folder]
# Compares the new Mac switches off and on.  Sends nothing anywhere.
cd "$(dirname "$0")" || exit 1
[ "$(uname -s)" = Darwin ] || { echo "This test runs on a Mac only."; exit 1; }
for d in "$1" ../speedy ../Speedy "$HOME/speedy" "$HOME/Speedy" "$HOME/Speedy-main"; do
  if [ -n "$d" ] && [ -x "$d/.venv/bin/python" ] && ls "$d"/strata-qwen4-q*_k_xl.json >/dev/null 2>&1; then
    D="$(cd "$d" && pwd)"
    echo "Speedy folder: $D"
    exec "$D/.venv/bin/python" -u metal/tools/fast_mac_test.py "$D"
  fi
done
echo "No Speedy folder with Qwen4 set up was found. Run it again with the folder, for example:"
echo "  ./fast-mac-test.sh ~/projects/speedy"
exit 1
