# Guía completa de Neuronal Studio

Neuronal Studio es una aplicación de escritorio local para **inspeccionar, modificar, probar y entregar modelos de lenguaje** (GGUF, SafeTensors/Hugging Face y modelos de Ollama).

Principios:
- Todo ocurre en tu equipo.
- El modelo original **nunca se sobrescribe**: cada cambio produce un archivo o una revisión nueva.

Video tutorial: [`docs/tutorial/neuronal-studio-tutorial.mp4`](docs/tutorial/neuronal-studio-tutorial.mp4)

Video de presentación (qué hace cada sección y qué obtienes): [`docs/presentacion/neuronal-studio-presentacion.mp4`](docs/presentacion/neuronal-studio-presentacion.mp4)

---

## Índice

1. [Instalación y arranque](#1-instalación-y-arranque)
2. [Qué necesitas instalar (según lo que vayas a hacer)](#2-qué-necesitas-instalar)
3. [La interfaz](#3-la-interfaz)
4. [Flujo recomendado de principio a fin](#4-flujo-recomendado-de-principio-a-fin)
5. [Pantalla por pantalla](#5-pantalla-por-pantalla)
6. [Proyectos `.nforge`](#6-proyectos-nforge)
7. [API local compatible con OpenAI](#7-api-local-compatible-con-openai)
8. [Solución de problemas](#8-solución-de-problemas)

---

## 1. Instalación y arranque

### Windows (`.exe`)
1. Ejecuta `release/Neuronal Studio Setup 0.1.0.exe`.
2. Si aparece **SmartScreen** (el instalador no tiene certificado comercial), pulsa **Más información → Ejecutar de todas formas**.
3. Elige la carpeta de instalación. El asistente crea accesos directos en el Escritorio y en el Menú Inicio.

### macOS (`.dmg`)
Necesita macOS 13 o posterior.

El `.dmg` (Intel + Apple Silicon) se genera con GitHub Actions:
1. Sube el proyecto a un repositorio de GitHub.
2. Ve a **Actions → Build Desktop Installers → Run workflow** (o publica un tag `v0.1.0`).
3. Descarga el artefacto `neuronal-studio-macos-latest` y abre el `.dmg`.
4. La primera vez, haz **clic derecho → Abrir** para autorizarlo en Gatekeeper.

### Desde el código fuente
```powershell
npm install
```
```powershell
npm run dev
```
Para generar el instalador de Windows:
```powershell
npm run dist:win
```

Al abrir la app por primera vez aparece la ventana **Cómo usar Neuronal Studio**, con seis pasos y un botón para ir a cada pantalla. Puedes reabrirla en cualquier momento con el icono **?** de la barra superior.

---

## 2. Qué necesitas instalar

Sin instalar nada más ya puedes:
- importar e inspeccionar modelos;
- estimar requisitos de hardware;
- ver arquitectura, tensores e inventario;
- calcular estadísticas reales de pesos;
- diseñar arquitecturas;
- gestionar proyectos.

Cada pantalla muestra un recuadro **«Antes de empezar»** con lo que le falta, si le falta algo.

| Para… | Necesitas | Dónde se configura |
|---|---|---|
| Chatear, comparar A/B, medir velocidad real, crear/publicar modelos | [Ollama](https://ollama.com) en marcha (`http://127.0.0.1:11434`) | Ajustes → URL servidor Ollama |
| Cuantizar GGUF | `llama-quantize` de [llama.cpp](https://github.com/ggml-org/llama.cpp/releases) | Ajustes → Carpeta binarios llama.cpp |
| Entrenar LoRA / SFT | Python 3.10+ con `torch transformers peft trl datasets accelerate` | Ajustes → Ejecutable Python |
| Entrenar QLoRA (4-bit) | Lo anterior + `bitsandbytes` + GPU NVIDIA con CUDA | Ajustes → Ejecutable Python |
| Hornear ediciones en `.safetensors` | Python con `torch safetensors` | Ajustes → Ejecutable Python |
| Sondas / desaprendizaje | Python con `torch transformers` | Ajustes → Ejecutable Python |
| Fusionar modelos | `mergekit` (`pip install mergekit`) | Se detecta en el Python configurado |

Todo lo que ejecuta procesos externos (Python, llama-quantize, mergekit) requiere activar **Ajustes → Permitir procesos locales**.

Instalación típica de la pila de Python (en un entorno virtual):
```powershell
pip install torch transformers peft trl datasets accelerate safetensors mergekit
```
Usa Python 3.12 si quieres `mergekit`: en Windows, con Python 3.14 su instalación falla si no tienes Visual Studio.

Con GPU NVIDIA y QLoRA, añade:
```powershell
pip install bitsandbytes
```

---

## 3. La interfaz

- **Barra superior:**
  - logotipo;
  - selector de **Proyecto**;
  - **selector de modelo activo** (todas las pantallas trabajan sobre él);
  - paleta de comandos;
  - botón **API local**;
  - **?** (guía);
  - tema claro/oscuro;
  - panel derecho de propiedades.
- **Barra lateral:** cuatro grupos plegables.
  - **Inspeccionar:** Modelos, Inspección.
  - **Intervenir:** Circuitos, Editor, Fusión, Entrenar, Olvido, Cuantizar, Diseñar.
  - **Entregar:** Pruebas, Exportar, Publicar.
  - **Sistema:** Historial, Ajustes.
- **Panel derecho:** detalles del modelo, tensor o nodo seleccionado.
- **Barra inferior:** trabajos en curso (con su salida en vivo), registros y auditoría. Haz clic en una pestaña para desplegarla.
- **Avisos:** al terminar o fallar un trabajo aparece un aviso con el motivo en lenguaje claro.

### Atajos
| Atajo | Acción |
|---|---|
| `Ctrl + K` | Paleta: escribe para saltar a cualquier pantalla |
| `Ctrl + B` | Plegar/expandir barra lateral |
| `Ctrl + 1 … 9` | Ir a las primeras nueve pantallas |
| `Esc` | Cerrar paleta y menús |

---

## 4. Flujo recomendado de principio a fin

1. **Modelos:** importa un modelo y revisa si tu equipo puede ejecutarlo.
2. **Proyecto → Nuevo proyecto:** crea la carpeta `.nforge`, donde quedará todo lo que hagas.
3. **Inspección:** entiende el modelo (capas, tensores, distribución de pesos).
4. **Ajustes:** configura Python / llama.cpp y activa *Permitir procesos locales* si vas a modificar el modelo.
5. **Intervenir:** elige una vía.
   - **Editor:** instrucción de sistema o ediciones de pesos.
   - **Fusión:** combinar dos o más modelos.
   - **Entrenar:** ajuste fino con tu dataset.
   - **Olvido:** borrar un conocimiento concreto.
   - **Cuantizar:** reducir tamaño.
6. **Pruebas:** chatea con el resultado y compáralo A/B con el original.
7. **Exportar / Publicar:** genera el Modelfile, la ficha del modelo y regístralo en Ollama.
8. **Historial:** cada paso queda como revisión; puedes compararlas y restaurarlas.

---

## 5. Pantalla por pantalla

### 5.1 Modelos (Inspeccionar)
**Para qué:** importar modelos y saber qué necesitas para ejecutarlos.

**Importar:**
- **Archivo:** un `.gguf` o `.safetensors`.
- **Carpeta:** un modelo de Hugging Face con `config.json` y pesos.
- **Almacén local Ollama:** lista los modelos que ya descargaste con Ollama y los importa sin copiarlos.
- **Descargar** (dentro del panel de Ollama): escribe un nombre como `gemma4:e2b` y tu Ollama lo descarga. Requiere Ollama en marcha y **Ajustes → Permitir descargas de red**. El avance se ve en **Trabajos** y, al terminar, el modelo aparece en la biblioteca.

La lista se puede filtrar por formato. Quitar un modelo de la biblioteca **no borra el archivo**. Si el archivo se borra o se mueve, la fila muestra **No encontrado**.

**Ficha del modelo:** arquitectura, parámetros, cuantización, contexto máximo, licencia y estado del hash SHA-256 (verificado o no).

**Requisitos para ejecutar** (panel principal):
- **Tu equipo:** GPU, VRAM, RAM, CPU e hilos detectados (botón para refrescar).
- **Selector de contexto** (2k … 128k, limitado al máximo del modelo). La caché KV crece con el contexto.
- **Cuatro cifras:**
  - **Pesos:** bytes reales del archivo.
  - **Caché KV:** calculada con la geometría real del GGUF, que incluye capas de ventana deslizante y capas que comparten KV.
  - **Buffers de cómputo.**
  - **Total para ejecutar**, con una estimación de tokens/s.
- **Tabla de requisitos:** ✓ cabe, — justo, ✗ no cabe, para:
  - ejecutar con el contexto elegido;
  - ejecutar solo con CPU;
  - QLoRA 4-bit;
  - LoRA 16-bit;
  - ajuste completo;
  - disco.

  Entrenar exige GPU NVIDIA: con una GPU integrada (Intel/AMD) esas filas salen en rojo y se explica por qué.
- **Contexto máximo:** hasta cuántos tokens cabe todo en GPU y cuántos en RAM.
- **Software necesario:** para ejecutar (Ollama/llama.cpp o transformers) y para entrenar.
- **Medir real** (solo modelos de Ollama):
  - genera 128 tokens con el contexto elegido;
  - muestra la velocidad **medida** (tok/s generando y leyendo el prompt) y el tiempo de carga;
  - muestra cuánta memoria ocupa realmente el modelo y qué porcentaje está en GPU (dato de `ollama ps`).

  Así compruebas la estimación con datos de tu equipo.

### 5.2 Inspección (Inspeccionar)
Una sola página con tres pestañas, todas de **solo lectura**:

- **Arquitectura:**
  - grafo de capas (embeddings, atención, MLP, normalizaciones, cabeza de salida);
  - comparación visual con un segundo modelo (*Diff visual*);
  - **Propuestas**: ablaciones simuladas sobre el grafo que no tocan el modelo.

  La estimación de calidad por nombres de tensores se indica como tal.
- **Tensores:**
  - lista de todos los tensores, ordenable por nombre, parámetros o tamaño;
  - **Muestra** calcula sus **estadísticas reales** leyendo el archivo: mínimo, máximo, media, desviación, norma L2, dispersión, valores no finitos, atípicos e histograma;
  - formatos soportados: F32, F16, BF16, F64, enteros, Q8_0, Q4_0, Q4_1, Q5_0, Q5_1, Q2_K, Q3_K, Q4_K, Q5_K, Q6_K, IQ4_NL e IQ4_XS. La decodificación coincide con la de llama.cpp;
  - en tensores grandes se muestrea de forma uniforme y se indica.

  Desde aquí puedes añadir una escala (×0.9) del tensor a la pila de ediciones.
- **Inventario:** descomposición por subsistema (atención, MLP, embeddings, normas…), con tamaño y número de parámetros de cada parte.

### 5.3 Circuitos (Intervenir · Lab)
Requiere un proyecto abierto. Tiene dos pestañas: **Circuitos** y **Bóveda**.

Es un mapa de conocimiento donde anotas hipótesis sobre circuitos del modelo. Cada nodo puede ser:
- hipótesis;
- observable;
- operación propuesta;
- memoria externa.

Cada nodo lleva un nivel de incertidumbre. Los nodos se conectan con aristas y se pueden enlazar a un tensor con una escala, que pasa a la pila de ediciones al fijarlos.

**Escribir notas** genera una bóveda Markdown del modelo activo en `brain/`, que puedes abrir con Obsidian. Si configuraste una bóveda externa en Ajustes, puedes sincronizarla.

### 5.4 Editor (Intervenir)
Tres pestañas: **Steering**, **Pila** y **Hechos**.
1. **Instrucción de sistema (Steering):**
   - Escribe la instrucción y pulsa **Aplicar**. Se usa en Pruebas, en la API local y al exportar el Modelfile. No modifica pesos; la barra superior muestra «Steer» mientras está activa.
   - **Comparar A/B** aplica la instrucción y abre Pruebas comparando el modelo con y sin ella.
   - **Persistir como modelo derivado en Ollama:** indica el modelo base y un nombre nuevo y pulsa **Crear** para registrarlo en Ollama.
2. **Ediciones de pesos:** *Escalar tensor / prefijo* o *Ablar tensor / capa (×0)*.
   - Se acumulan en `patches/edits.json`.
   - Se pueden **deshacer y rehacer**.
   - Cada edición se registra con su especificación.
3. **Hornear:** prepara y ejecuta un script de Python que aplica la pila de ediciones y escribe un **`.safetensors` nuevo**.
   - Necesita Python con `torch` y `safetensors`.
   - Funciona con modelos SafeTensors; los GGUF no se pueden hornear.
   - Si una edición no coincide con ningún tensor, el trabajo falla y lo indica.

### 5.5 Fusión (Intervenir)
Combina modelos con **mergekit**.

1. Elige el método:
   - **Linear**;
   - **SLERP** (exactamente 2 modelos, uno de ellos el base, con parámetro `t`);
   - **TIES**;
   - **DARE-TIES**;
   - **Task Arithmetic**;
   - **Model Stock** (al menos 3 modelos, contando el base);
   - **Frankenmerge** (slices por capa).
2. Añade los modelos y el modelo base. Linear, TIES, DARE-TIES y Task Arithmetic admiten un **peso por modelo** o un gradiente por capas; en los tres últimos el base no lleva peso.
3. Elige el dtype y el tratamiento del tokenizer: base, unión o trasplante de vocabulario.
4. **Genera la receta YAML.** Puedes revisarla y copiarla.
5. **Ejecuta** en una carpeta vacía, para no sobrescribir ningún modelo. La salida aparece en la barra inferior. Al terminar, **Importar** añade la carpeta resultante a la biblioteca.

Requiere mergekit, *Permitir procesos locales* y modelos Hugging Face (SafeTensors).

### 5.6 Entrenar (Intervenir)
Ajuste fino con **TRL + PEFT**.

La pantalla sigue cinco pasos: Proyecto → Modelo (carpeta HF) → Dataset → Generar → Entrenar.
1. **Elige un preset:**
   - QLoRA 4-bit (poca VRAM);
   - CPU-Staged FSDP QLoRA (carga escalonada en RAM para modelos grandes);
   - LoRA 16-bit estándar;
   - SFT completo (actualiza todos los pesos).

   El preset rellena rango, alpha, tasa de aprendizaje, épocas y longitud de secuencia.
2. **Dataset:** carga un `.jsonl` o `.csv`. Admite columnas `messages` (chat), `prompt`/`completion` o `text`. Indica procedencia y licencia. Las líneas JSONL inválidas se descartan y se muestra cuántas.
3. **Genera el script.** Puedes elegir TRL (Python) o Axolotl (YAML). Si el modelo tiene plantilla de chat, se usa; si no, se formatea como texto.
4. **Ejecutar:**
   - el trabajo corre en tu Python y la **curva de pérdida** se dibuja en vivo;
   - el adaptador se guarda en `adapters/` del proyecto.

Requisitos:
- QLoRA: `bitsandbytes` y GPU NVIDIA. La app lo comprueba antes de lanzar.
- Siempre: el modelo en formato Hugging Face, no GGUF.

### 5.7 Olvido (Intervenir · Lab)
Desaprendizaje de un conocimiento concreto, conservando la utilidad general.

1. Define el **conjunto a olvidar** (forget) y el **conjunto a conservar** (retain).
2. Elige la estrategia:
   - **GradDiff:** ascenso en forget y descenso en retain.
   - **NPO:** mide el olvido frente al modelo original.
   - **SimNPO:** no necesita modelo de referencia.
   - **RMU:** actualiza todos los pesos.
3. Ejecuta el script (Python con torch/transformers; usa CUDA y bf16 si los hay).
4. **Medir punto real en Ollama** (botón **Evaluar**):
   - envía las sondas de olvido y de retención (formato `pregunta | término`) al modelo elegido;
   - comprueba si el término prohibido aparece y si el que debe conservarse sigue apareciendo;
   - coloca el punto *olvido vs utilidad* en la **frontera de Pareto**, con los umbrales mínimos que fijes.

   Cada punto es una medición real sobre las respuestas del modelo.

### 5.8 Cuantizar (Intervenir)
Reduce el tamaño de un GGUF con **`llama-quantize`**.

1. Elige el tipo de destino (Q8_0, Q6_K, Q5_K_M, Q4_K_M, Q3_K_M, Q2_K…).
2. Revisa la **estimación de memoria** para el contexto objetivo (2k–32k) y el tamaño resultante.
3. Ejecuta.
   - El archivo nuevo se escribe aparte. La app se niega a sobrescribir el original.
   - Si el origen ya está cuantizado, se usa `--allow-requantize`.

### 5.9 Diseñar (Intervenir)
Crea desde cero el `config.json` de un transformer: capas, dimensión, cabezas, cabezas KV, vocabulario y contexto.

Muestra los parámetros totales y la memoria estimada mientras ajustas los valores, y exporta el `config.json` al proyecto.

### 5.10 Pruebas (Entregar)
Requiere Ollama en marcha.

- **Chat:**
  - conversa con cualquier modelo de Ollama, aplicando la instrucción de sistema del Editor;
  - si el modelo piensa antes de responder (como gemma4), su **Razonamiento** se ve aparte y se pliega al llegar la respuesta;
  - **Confianza tokens** muestra la probabilidad de cada token (logprobs);
  - muestra métricas reales: tiempo al primer token, tok/s y tiempo de carga.
- **A/B:** envía el mismo prompt a dos modelos (por ejemplo, el original y el modificado) y compara las respuestas lado a lado.
- **Suite batch reproducible:**
  - una lista de prompts con semilla fija;
  - los resultados se guardan en `evaluations/`.
- Para probar un GGUF (por ejemplo, uno cuantizado), genera su Modelfile en **Exportar** y ejecuta `ollama create nombre -f Modelfile`.

### 5.11 Exportar (Entregar)
- **Generador de Modelfile de Ollama:**
  - `FROM` (el GGUF), instrucción de sistema, temperatura, top P, contexto y plantilla. Lo que dejes vacío lo decide el modelo;
  - la plantilla usa el formato de Ollama, no el de Hugging Face;
  - se guarda en `exports/`.
- **Grafo NeuralIR:** exporta la representación intermedia del modelo (`.json`).
- **Copia SHA:** copia el modelo entero y comprueba que el SHA-256 coincide. Si es de Ollama y tiene visión o borrador, los guarda al lado (`-mmproj`, `-draft`). La copia aparece en la biblioteca con el nombre que elijas.

### 5.12 Publicar (Entregar)
- **README / Model Card:** genera la ficha del modelo con:
  - origen;
  - cambios y metodología (ediciones, fusión, entrenamiento);
  - licencia y procedencia del dataset;
  - evaluaciones.
- **Registro de Ollama:** sube el modelo con `ollama push`. Necesita una cuenta de Ollama y activar **Ajustes → Permitir publicación remota**. El botón **Ollama local** crea el modelo en tu Ollama sin subirlo.

### 5.13 Historial (Sistema)
Requiere un proyecto abierto.

- Muestra el **DAG de revisiones**. Crean una revisión: vincular un modelo, importar un dataset, hornear, fusionar, entrenar, desaprender, cuantizar, exportar, y crear o publicar en Ollama. Un trabajo solo la crea si termina bien y el proyecto sigue abierto.
- Selecciona **Revisión A** y **Revisión B** para ver qué cambió.
- **Activar** marca una revisión como la activa. No cambia pesos ni `edits.json`: sirve para retomar el trabajo desde ese punto.
- Todo queda también en `logs/audit.jsonl`.

### 5.14 Ajustes (Sistema)
Tres pestañas: **General**, **API** y **Hardware**. Pulsa **Guardar** tras cambiar algo.
- **Rutas:**
  - URL de Ollama;
  - carpeta de modelos de Ollama;
  - carpeta de binarios de llama.cpp;
  - ejecutable de Python;
  - bóveda externa de Obsidian.
- **Permisos:**
  - **descargas de red** (descargar modelos de Ollama desde Modelos);
  - **procesos locales** (Python / llama-quantize / mergekit);
  - publicación remota.
- **Backends detectados:** versión de Python, paquetes instalados (torch, transformers, peft, trl, bitsandbytes, mergekit…), CUDA disponible y `llama-quantize` encontrado.
- **API local:** arranque y parada, puerto y token (ver sección 7).
- **Hardware detectado:** CPU, RAM, GPU y VRAM.

---

## 6. Proyectos `.nforge`

**Proyecto → Nuevo proyecto** crea una carpeta con esta estructura:

| Carpeta | Contenido |
|---|---|
| `manifest.json` | Datos del proyecto y del modelo base |
| `revisions/` | Una revisión JSON por cada paso (DAG) |
| `models/refs/` | Referencias a los modelos (no se copian) |
| `patches/edits.json` | Pila de ediciones del Editor |
| `adapters/` | Adaptadores LoRA/QLoRA entrenados |
| `datasets/` | Datasets usados, con procedencia y licencia |
| `experiments/` | Scripts generados (entrenamiento, horneado, olvido) |
| `evaluations/` | Resultados de pruebas y mediciones Pareto |
| `exports/` | Modelfiles, recetas mergekit, NeuralIR |
| `brain/` | Notas Markdown (bóveda Obsidian) |
| `graph/` | Mapa de circuitos |
| `ir/` | Representación intermedia |
| `logs/audit.jsonl` | Registro de auditoría de cada acción |
| `licenses/` | Licencias de los modelos y datos |

Abre un proyecto existente con **Proyecto → Abrir**.

---

## 7. API local compatible con OpenAI

Pulsa **API local** en la barra superior (o actívala en Ajustes).

- El servidor escucha en `http://127.0.0.1:1337` y reenvía a Ollama.
- Exige un **token Bearer**, que se genera y se guarda en Ajustes.

| Método | Ruta | Uso |
|---|---|---|
| `GET` | `/health` | Estado (no requiere token) |
| `GET` | `/v1/models` | Modelos disponibles |
| `POST` | `/v1/chat/completions` | Chat (admite `stream`, `temperature`, `top_p`, `seed`, `max_tokens` y `stop`) |

Ejemplo:
```powershell
$h = @{ Authorization = "Bearer TU_TOKEN" }
$body = '{"model":"gemma4:e2b","messages":[{"role":"user","content":"Hola"}]}'
Invoke-RestMethod -Uri http://127.0.0.1:1337/v1/chat/completions -Method Post -Headers $h -ContentType 'application/json' -Body $body
```

Cualquier cliente de OpenAI funciona apuntando `base_url` a `http://127.0.0.1:1337/v1`.

---

## 8. Solución de problemas

| Síntoma | Causa y solución |
|---|---|
| «Ollama no responde» | Abre Ollama, o ejecuta `ollama serve`, y comprueba la URL en Ajustes. |
| Un botón de ejecutar está desactivado | Lee el recuadro «Antes de empezar»: suele faltar activar *Permitir procesos locales* o un paquete de Python. |
| «Falta bitsandbytes» al entrenar QLoRA | `pip install bitsandbytes` en el Python configurado (requiere GPU NVIDIA). Sin GPU NVIDIA usa LoRA en una máquina con CUDA. |
| Entrenar con un GGUF | No es posible: importa la versión Hugging Face (carpeta con SafeTensors) del mismo modelo. |
| El modelo «no cabe» en Modelos | Baja el contexto, usa una cuantización menor (Cuantizar) o acepta el offload GPU + RAM, que es más lento. |
| Las cifras estimadas no coinciden con la realidad | Pulsa **Medir real** (modelos de Ollama) para ver velocidad y memoria medidas. |
| La fusión falla con SLERP | SLERP mezcla exactamente 2 modelos, contando el base. |
| El horneado dice «no coincide con ningún tensor» | Revisa los nombres o prefijos de las ediciones en el Editor contra la pestaña Tensores. |
| No veo cambios tras actualizar | Cierra todas las ventanas de la app y vuelve a abrirla. |

Los mensajes completos de cada trabajo están en la barra inferior (**Trabajos** y **Registros**).
