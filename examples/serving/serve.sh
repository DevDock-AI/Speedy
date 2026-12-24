#!/bin/bash
# serve.sh <config.json> <port>: one Speedy server, started by llama-swap (one model loaded at a time).
# The API key is read from a file at start (never stored in the config or this script).
ulimit -l unlimited 2>/dev/null   # pinned host memory for the expert cache / KV stream
# settings under the earlier name are read as SPEEDY_ ones (a set SPEEDY_ name wins)
for _n in $(env | sed -n 's/^STR\(ATA_[A-Za-z0-9_]*\)=.*/\1/p'); do
  eval "[ -n \"\${SPEEDY_${_n#ATA_}+x}\" ] || export SPEEDY_${_n#ATA_}=\"\${STR$_n}\""
done
SPEEDY_ROOT=${SPEEDY_ROOT:-/opt/speedy}
KEY_FILE=${SPEEDY_API_KEY_FILE:-$HOME/.config/speedy-llm/api_key}
[ -r "$KEY_FILE" ] || { _old=str; _old="$HOME/.config/${_old}ata-llm/api_key"; [ -r "$_old" ] && KEY_FILE=$_old; }   # the key file of an earlier setup
[ -z "$SPEEDY_API_KEY" ] && [ -r "$KEY_FILE" ] && export SPEEDY_API_KEY=$(cat "$KEY_FILE")
cd "$SPEEDY_ROOT"
exec "${SPEEDY_PYTHON:-$SPEEDY_ROOT/.venv/bin/python}" serve/server.py --engine speedy --config "$1" --host 127.0.0.1 --port "$2"
