# Neuronal Studio 0.1.0 (beta)

Primera versión pública. Inspecciona, edita, fusiona, entrena, cuantiza y prueba modelos de IA en tu equipo, sin modificar los archivos originales.

## Descarga

- **Windows 10/11 (x64):** el archivo `.exe`.
- **macOS 13 o posterior (sin probar):** `arm64.dmg` para Mac con chip de Apple (M1 o posterior) y `x64.dmg` para Mac con Intel. Si el `.dmg` no se abre, usa el `.zip` del mismo tipo.

> **Aviso sobre macOS:** esta versión se montó desde Windows y todavía nadie la ha abierto en un Mac. Puede no arrancar. Si la pruebas, cuéntalo en [Issues](https://github.com/Antony-507/Neuronal-Studio/issues).

`SHA256SUMS.txt` contiene las huellas para comprobar que la descarga está completa.

## Al abrirla por primera vez

La app no lleva un certificado comercial, así que Windows avisará. Pulsa **Más información → Ejecutar de todas formas**.

En macOS, intenta abrirla una vez y luego ve a **Ajustes del Sistema → Privacidad y seguridad → Abrir igualmente**.

## Qué necesita cada función

- **Inspeccionar, editar la pila y exportar:** nada más.
- **Chat y comparación:** [Ollama](https://ollama.com).
- **Fusionar, entrenar, hornear y olvidar:** Python con los paquetes que indica la app. QLoRA necesita además una GPU compatible con bitsandbytes para ir a una velocidad razonable.
- **Cuantizar:** [llama.cpp](https://github.com/ggml-org/llama.cpp/releases).

## Limitaciones conocidas

- Fusión, entrenamiento y cuantización se han probado en Windows con un modelo pequeño (SmolLM2-135M) y sin GPU.

## Firma y privacidad

Esta versión no está firmada. Se está preparando la solicitud a SignPath Foundation: [Code signing policy y privacidad](https://github.com/Antony-507/Neuronal-Studio#política-de-firma-de-código-code-signing-policy).
