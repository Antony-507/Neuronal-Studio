# Guía de uso — NeuralForge Studio

Guía práctica para instalar, configurar y utilizar **NeuralForge Studio**, aplicación de escritorio local-first para inspeccionar, intervenir, evaluar y exportar modelos de IA sin modificar jamás los pesos originales.

---

## 1. Instalación

### Windows (`.exe`)
1. Ejecuta `release/NeuralForge Studio Setup 0.1.0.exe`.
2. Si aparece **Windows SmartScreen** (instalador sin certificado comercial), haz clic en **Más información → Ejecutar de todas formas**.
3. Elige la carpeta de instalación y finaliza el asistente. Se creará un acceso directo en el Escritorio y en el Menú Inicio.

### macOS (`.dmg`)
El instalador `.dmg` (Intel + Apple Silicon) se genera con GitHub Actions:
1. Sube esta carpeta a un repositorio en GitHub.
2. Ve a **Actions → Build Desktop Installers → Run workflow** (o publica un tag `v0.1.0`).
3. Descarga el artefacto `neuralforge-studio-macos-latest` y abre el `.dmg`.
4. La primera vez, haz **clic derecho → Abrir** sobre la app para autorizarla en Gatekeeper.

---

## 2. Interfaz y atajos de teclado

La interfaz está diseñada para mantener baja carga visual:

- **Barra superior:** selector de proyecto `.nforge`, selector rápido de modelo activo, paleta de comandos, botón **API Local**, cambio de tema claro/oscuro e **Inspector derecho**.
- **Barra lateral izquierda:** 4 grupos plegables (*Inspeccionar*, *Intervenir*, *Evaluar y Entregar*, *Sistema*).
- **Inspector derecho:** oculto por defecto; se abre al pulsar su icono superior o al seleccionar un modelo, capa o tensor.
- **Barra inferior (29 px):** muestra trabajos activos, logs y auditoría; haz clic en cualquier pestaña para desplegarla.

### Atajos útiles
| Atajo | Acción |
|---|---|
| `Ctrl + K` | Abrir paleta rápida para saltar a cualquier espacio |
| `Ctrl + B` | Plegar o expandir la barra lateral |
| `Ctrl + 1` … `Ctrl + 9` | Cambiar rápidamente entre los primeros 9 espacios |
| `Ctrl + Rueda` | Aumentar o reducir el zoom de la interfaz |
| `Esc` | Cerrar paletas y menús desplegables |

---

## 3. Primeros pasos

Puedes usar la app de dos maneras:

1. **Modo Biblioteca local (sin proyecto):** ideal para inspeccionar archivos `.gguf`, `.safetensors` o modelos locales de Ollama de forma rápida.
2. **Modo Proyecto `.nforge` (recomendado):** pulsa **Proyecto → Nuevo proyecto .nforge...** en la barra superior. Crea una carpeta estructurada con historial DAG de revisiones, pila de cambios `edits.json`, `NeuralIR`, datasets, bóveda Markdown para Obsidian y registro de auditoría `logs/audit.jsonl`.

---

## 4. Flujo de trabajo por espacio

### A. Inspeccionar

1. **Model Hub**
   - Pulsa **Importar GGUF / SafeTensors**, **Carpeta HF** o **Escanear Ollama**.
   - Todos los archivos se leen por *magic bytes* en modo **solo lectura** (nunca se sobrescriben ni renombran).
   - Consulta el veredicto de ajuste en tu hardware (*Cabe 100% en VRAM*, *Offload híbrido*, *Solo CPU* o *Excede memoria*) y ajusta el simulador de contexto (`num_ctx`).
   - Usa **Verificar hash** para calcular SHA-256 en streaming y **Vincular** para registrar el modelo en tu proyecto `.nforge`.

2. **Architecture**
   - Explora el grafo 2D reconstruido desde los tensores del modelo.
   - Haz clic en una capa para desplegar sus sub-bloques (*Atención*, *FFN*, *MoE*, *Normas*).
   - Usa el selector de **Diff** para comparar visualmente dos modelos, o ejecuta el **simulador estático de ablación** para ver el impacto antes de encolar cambios en `edits.json`.

3. **Neural Explorer**
   - Navega la tabla virtualizada de tensores, filtra por nombre u ordena por tamaño.
   - Pulsa **Estadísticas** en cualquier tensor soportado (`F32`, `F16`, `BF16`, `F64`, `I8`, `I16`, `I32`, `Q8_0`, `Q4_0`) para ver min/max/media/std/L2/sparsity, valores no finitos e histograma de 64 bins.

4. **Defragment**
   - Revisa la descomposición por subsistema y las incidencias estructurales del archivo.
   - Exporta inventarios en **MD / JSON / CSV** o realiza una **Copia Round-trip SHA-256** verificada.
   - En **Hooks & Activaciones**, genera scripts Python con `register_forward_hook` (Logit Lens y delta de activaciones).

---

### B. Intervenir

5. **Circuit & Brain (Knowledge Map)** *(requiere proyecto `.nforge`)*
   - Registra nodos de hipótesis/observables y aristas ponderadas (`-1` a `+1`).
   - Usa **Pin → Steer** para enviar un concepto directamente al *Steering* en vivo o a `edits.json`.
   - Pulsa **Generar Brain/** para crear notas Markdown compatibles con Obsidian y **Sincronizar bóveda** para sincronizar sin sobrescribir conflictos en silencio.

6. **Neural Editor**
   - **1. Steering Efímero:** inyecta directrices en tiempo de inferencia en *Test Arena* y en la *API Local* sin tocar pesos. Opcionalmente crea un modelo derivado en Ollama (`/api/create`).
   - **2. Pila `edits.json`:** acumula operaciones reversibles (`scale_tensor`, `ablate_component`) con **Undo / Redo**, **Snapshots** y generador de script no destructivo para hornear un nuevo archivo `.safetensors`.
   - **3. Hechos & LoRA:** define hechos objetivo, paráfrasis y controles de localidad.

7. **Fusion Lab**
   - Selecciona 2 o más modelos compatibles. La app bloquea automáticamente mezclas con arquitecturas o formas incompatibles.
   - Configura métodos (`SLERP`, `Linear`, `TIES`, `DARE-TIES`, `Model Stock` o `passthrough` Frankenmerge por *slices*), genera el YAML de `mergekit` y ejecútalo si tienes `mergekit-yaml` instalado.

8. **Training Lab**
   - Importa datasets (`.jsonl`, `.csv`, `.md`) con detección automática de datos sensibles y división determinista por `seed`.
   - Elige un preset (*QLoRA 4-bit*, *CPU-Staged FSDP*, *LoRA 16-bit*, *SFT*) y genera scripts **TRL (Python)** o **Axolotl (YAML)**.

9. **Unlearning**
   - **Tradeoff Pareto:** mide puntos reales de olvido vs. retención contra Ollama y genera scripts experimentales (`SimNPO`, `NPO`, `GradDiff`, `RMU`).
   - **Borrado Local:** elimina de forma segura y confirmada archivos generados dentro de tu proyecto `.nforge` sin tocar pesos originales externos.

10. **Optimization** y **Model Builder**
    - **Optimization:** compara tamaños teóricos por cuantización (`Q4_K_M`…`F16`) y ejecuta `llama-quantize` si está instalado.
    - **Model Builder:** diseña arquitecturas *Decoder-Only* con validación GQA y exporta `config.json` (funciona con o sin proyecto abierto).

---

### C. Evaluar y Entregar

11. **Test Arena** *(requiere Ollama activo)*
    - **Chat:** conversación en streaming con métricas reales (TTFT, `tok/s`, duración) y captura opcional de `logprobs`.
    - **Comparación A/B:** contrasta el modelo base limpio frente a un segundo modelo o frente al mismo modelo con *Steering* activo.
    - **Batch y Gates:** ejecuta listas de prompts con umbrales mínimos de rendimiento y guarda resultados en `evaluations/`.

12. **Export Center** y **Publish Center**
    - Genera `Modelfile`, `NeuralIR`, copias verificadas SHA-256 y `Model Card`.
    - Publica en **Ollama local** o realiza **Push al registro Ollama** (requiere activar permiso de publicación y doble confirmación).

---

### D. Sistema

13. **Revisions DAG (`Version Control`)**
    - Visualiza el historial de revisiones del proyecto `.nforge`, compara diferencias de metadatos, consulta la auditoría y restaura el puntero de revisión activa cuando lo necesites.

14. **Settings & API**
    - Configura rutas locales (Ollama, `llama.cpp`, Python, bóveda externa de Obsidian).
    - **Permisos de seguridad:** por defecto vienen **desactivados** (descargas de red, ejecución de procesos externos y publicación remota). Activa solo los que necesites.
    - **API Local OpenAI:** activa el servidor loopback en `http://127.0.0.1:1337` (endpoints `/health`, `/v1/models`, `/v1/chat/completions`) para conectar clientes externos locales respetando tu *Steering* activo.

---

## 5. Requisitos opcionales

La inspección de modelos, desfragmentación estructural, estimación de hardware, diseño de arquitecturas y gestión de proyectos `.nforge` funcionan **sin instalar nada adicional**. Para ejecutar backends externos:

| Función | Herramienta opcional |
|---|---|
| Chat, A/B, Pareto, crear/publicar en Ollama | [Ollama](https://ollama.com) corriendo en `http://127.0.0.1:11434` |
| Cuantización GGUF real | `llama-quantize` (`llama.cpp`) |
| Entrenamiento, sondas y horneado SafeTensors | Python 3 + `torch`, `transformers`, `safetensors`, `peft`, `trl`, `datasets` |
| Fusión de modelos | `mergekit` (`mergekit-yaml`) |

---

## 6. Trabajo conjunto con múltiples agentes (`co-agent-sync`)

Este workspace está configurado para colaborar entre agentes (por ejemplo, Neon y Carbon) mediante la skill global `co-agent-sync`:

- El estado compartido se guarda en `.coagent/COAGENT.md` y `.coagent/state.json` (ignorado por Git).
- Cuando pidas cambios a un agente mientras otro trabaja en el proyecto, indícale: *«usa `co-agent-sync`»* para que reserve archivos antes de editar, respete las restricciones activas (como cero emojis y diseño minimalista), valide contratos (`CSS`, `IPC`, instalador actualizado) y publique su relevo (`handoff`).
