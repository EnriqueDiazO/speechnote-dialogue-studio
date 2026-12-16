#!/usr/bin/env bash
set -euo pipefail

project_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
kitten_runtime_dir="${KITTEN_TTS_RUNTIME_DIR:-$HOME/.local/share/speechnote-dialogue-studio/kitten-runtime}"

if [[ -e "$kitten_runtime_dir" ]]; then
  printf 'Ya existe el runtime: %s\nNo se sobrescribió.\n' "$kitten_runtime_dir" >&2
  exit 1
fi

python3.10 -m venv "$kitten_runtime_dir"
"$kitten_runtime_dir/bin/python" -m pip install -r "$project_root/requirements-kitten-onnx.txt"
"$kitten_runtime_dir/bin/python" -m pip install --no-deps kittenml==0.9.8
"$kitten_runtime_dir/bin/python" -c 'import kittenml, onnxruntime, soundfile; print("Runtime KittenTTS ONNX listo")'

printf 'Se instaló el runtime. Los pesos del modelo NO se descargaron.\n'
