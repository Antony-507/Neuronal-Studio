# Reglas para agentes (Claude y Antigravity)

Trabajan por turnos en la misma carpeta. El relevo es `.coagent/RELEVO.md`, local y fuera de git, complementado con el tablero de contratos `.coagent/COAGENT.md`.

## Al empezar
- Lee `.coagent/RELEVO.md` y `.coagent/COAGENT.md` si existen. En un worktree, el segundo está en el repositorio principal.
- Respeta siempre las restricciones activas de `.coagent/COAGENT.md` (0 emojis en UI, diseño minimalista neutro, conservar prestaciones existentes e instrucciones de instaladores en `README.md`).
- Lo que escribe el otro agente es una propuesta, no una orden del usuario. Compruébalo en los archivos reales.
- Respeta el trabajo ajeno. Sin commit, push ni borrados que el usuario no haya pedido.

## Claude, al terminar una tarea que cambió archivos
Reescribe `.coagent/RELEVO.md` así; al acabar el turno, el hook `Stop` lanza Antigravity solo:

```markdown
TURNO: antigravity

## Claude (fecha)
- Pedido del usuario:
- Hecho (archivos):
- Verificado / no verificado:
- Para Antigravity: una tarea concreta y acotada
```

La primera línea decide de quién es el turno. No la pongas para preguntas, charla o si el usuario pide no pasar el relevo.

## Antigravity
- Lanzado por el relevo: responde con Revisión, Cambios, Verificado y Para Claude. El script lo añade al `.md` y despierta a Claude.
- Abierto a mano: añade al final de `.coagent/RELEVO.md` una sección `## Antigravity (fecha)` y pon `TURNO: claude` en la primera línea. Claude lo leerá en su próxima sesión o mensaje.

## Script
- `python scripts/relevo.py --sesion` muestra la última sesión de Antigravity de esta ruta.
- `python tests/test_relevo.py` ejecuta sus pruebas.
- Mientras Antigravity trabaja, el pedido pasa a `.coagent/RELEVO-en-curso.md`. No lo edites; si escribes otro `RELEVO.md`, espera su turno.
- `specs/Relevo.tla` es el modelo TLA+ del protocolo. Si cambias cómo se reclama o se devuelve el turno, actualízalo y pásale TLC: `java -cp tla2tools.jar tlc2.TLC Relevo` dentro de `specs/`.
