# Neuronal Studio 0.1.0 (beta)

Primera versión pública. Inspecciona, edita, fusiona, entrena, cuantiza y prueba modelos de IA en tu equipo, sin modificar los archivos originales.

## Descarga

- **Windows 10/11 (x64):** el archivo `.exe`.
- **macOS 13 o posterior:** el `.dmg` con `arm64` para Apple Silicon; el otro, para Intel.

`SHA256SUMS.txt` contiene las huellas para comprobar que la descarga está completa.

## Al abrirla por primera vez

La app no lleva un certificado comercial, así que el sistema avisará:

- **Windows:** **Más información → Ejecutar de todas formas**.
- **macOS:** intenta abrirla una vez y luego ve a **Ajustes del Sistema → Privacidad y seguridad → Abrir igualmente**.

## Qué necesita cada función

- **Inspeccionar, editar la pila y exportar:** nada más.
- **Chat y comparación:** [Ollama](https://ollama.com).
- **Fusionar, entrenar, hornear y olvidar:** Python con los paquetes que indica la app. QLoRA necesita además una GPU compatible con bitsandbytes para ir a una velocidad razonable.
- **Cuantizar:** [llama.cpp](https://github.com/ggml-org/llama.cpp/releases).

## Limitaciones conocidas

- La versión de macOS se genera automáticamente y no se ha probado en un Mac real.
- Fusión, entrenamiento y cuantización se han probado en Windows con un modelo pequeño (SmolLM2-135M) y sin GPU.
