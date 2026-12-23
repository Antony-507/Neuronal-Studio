# Vídeo completo con voz de ElevenLabs:  sh hacer.sh [voice_id] [modelo]   (por defecto, David Martin)
# Requisitos: ELEVENLABS_API_KEY en el entorno (solo para generar la voz), ffmpeg, Python (numpy, soundfile), Node, playwright-core (npm i --no-save playwright-core, o NODE_PATH) y Microsoft Edge
set -e; cd "$(dirname "$0")"; mkdir -p out; export PYTHONIOENCODING=utf-8
# sin argumentos reutiliza voz-eleven/ (David Martin, eleven_v4, generada por MCP); con voice_id la genera de nuevo por API
if [ -z "$1" ] && [ -d voz-eleven ]; then python -c "import voz; voz.durs('voz-eleven')"
else python voz.py eleven "${1:-y6WtESLj18d0diFRruBs}" "${2:-eleven_multilingual_v2}"; fi
python tl.py; python mix.py
for k in 0 1 2; do node render.js $k 3 & done; wait
sh montar.sh
