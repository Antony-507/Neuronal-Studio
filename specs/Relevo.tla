------------------------------- MODULE Relevo -------------------------------
(* Protocolo de scripts/relevo.py con varias sesiones de Claude en la misma  *)
(* carpeta. Corregido = FALSE es la primera versión (marcaba "en-curso"      *)
(* reescribiendo RELEVO.md); TRUE es la actual (reclama el pedido creando    *)
(* RELEVO-en-curso.md en exclusiva). Leer es atómico en el modelo; que lo    *)
(* sea en el disco lo comprueba tests/test_relevo.py con procesos reales.    *)
EXTENDS Naturals, FiniteSets

CONSTANTS Sesiones, MaxRondas, MaxPedidos, Corregido

VARIABLES
  md,       \* RELEVO.md: [turno, ped]; "nada" si no existe
  curso,    \* RELEVO-en-curso.md: [ped, duenyo]; ped = 0 si no existe
  pc,       \* sesión: "claude" trabajando, "leido" hook con el pedido, "corre" agy
  visto,    \* pedido que leyó el hook de cada sesión
  seguido,  \* stop_hook_active
  contador, \* relevo.json
  ronda,    \* ronda leída por el hook
  idas,     \* fantasma: lanzamientos reales desde el último mensaje del usuario
  sig,      \* siguiente pedido
  caidas,   \* cortes del hook ya ocurridos
  perdido   \* fantasma: el script borró un pedido que no había leído

vars == <<md, curso, pc, visto, seguido, contador, ronda, idas, sig, caidas, perdido>>

NadaMd == [turno |-> "nada", ped |-> 0]
Libre  == [ped |-> 0, duenyo |-> CHOOSE s \in Sesiones : TRUE]
Clave(s) == IF Corregido THEN s ELSE CHOOSE x \in Sesiones : TRUE

Init ==
  /\ md = NadaMd /\ curso = Libre
  /\ pc = [s \in Sesiones |-> "claude"]
  /\ visto = [s \in Sesiones |-> 0]
  /\ seguido = [s \in Sesiones |-> FALSE]
  /\ contador = [s \in Sesiones |-> 0]
  /\ ronda = [s \in Sesiones |-> 0]
  /\ idas = [s \in Sesiones |-> 0]
  /\ sig = 1 /\ caidas = 0 /\ perdido = FALSE

FinTurno(s) ==  \* Claude queda libre; lo siguiente es un mensaje del usuario
  /\ pc' = [pc EXCEPT ![s] = "claude"]
  /\ seguido' = [seguido EXCEPT ![s] = FALSE]
  /\ idas' = [idas EXCEPT ![s] = 0]

\* Claude escribe un pedido nuevo (no pisa uno que aún no se ha lanzado).
Escribir(s) ==
  /\ pc[s] = "claude" /\ sig <= MaxPedidos /\ md.turno # "antigravity"
  /\ md' = [turno |-> "antigravity", ped |-> sig]
  /\ sig' = sig + 1
  /\ UNCHANGED <<curso, pc, visto, seguido, contador, ronda, idas, caidas, perdido>>

\* Hook Stop: hay pedido y le toca lanzarlo.
Leer(s) ==
  /\ pc[s] = "claude" /\ md.turno = "antigravity"
  /\ Corregido => curso.ped = 0
  /\ visto' = [visto EXCEPT ![s] = md.ped]
  /\ ronda' = [ronda EXCEPT ![s] = IF seguido[s] THEN contador[Clave(s)] ELSE 0]
  /\ pc' = [pc EXCEPT ![s] = "leido"]
  /\ IF Corregido
       THEN curso' = [ped |-> md.ped, duenyo |-> s] /\ md' = NadaMd
       ELSE UNCHANGED <<curso, md>>
  /\ UNCHANGED <<seguido, contador, idas, sig, caidas, perdido>>

\* Hook Stop sin nada que lanzar: termina el turno.
Parar(s) ==
  /\ pc[s] = "claude" /\ seguido[s]
  /\ md.turno # "antigravity" \/ (Corregido /\ curso.ped # 0)
  /\ FinTurno(s)
  /\ UNCHANGED <<md, curso, visto, contador, ronda, sig, caidas, perdido>>

\* Dejar un resultado en RELEVO.md. La versión actual nunca pisa uno existente.
Dejar(s, turno) ==
  IF Corregido
    THEN /\ md' = IF md.turno = "nada" THEN [turno |-> turno, ped |-> visto[s]] ELSE md
         /\ UNCHANGED perdido
    ELSE /\ md' = [turno |-> turno, ped |-> visto[s]]
         /\ perdido' = (perdido \/ (md.turno = "antigravity" /\ md.ped # visto[s]))

Pausar(s) ==
  /\ pc[s] = "leido" /\ ronda[s] >= MaxRondas
  /\ Dejar(s, "pausa") /\ curso' = Libre /\ FinTurno(s)
  /\ UNCHANGED <<visto, contador, ronda, sig, caidas>>

Lanzar(s) ==
  /\ pc[s] = "leido" /\ ronda[s] < MaxRondas
  /\ pc' = [pc EXCEPT ![s] = "corre"]
  /\ idas' = [idas EXCEPT ![s] = @ + 1]
  /\ IF Corregido THEN UNCHANGED <<md, perdido>> ELSE Dejar(s, "en-curso")
  /\ UNCHANGED <<curso, visto, seguido, contador, ronda, sig, caidas>>

Responder(s) ==
  /\ pc[s] = "corre"
  /\ contador' = [contador EXCEPT ![Clave(s)] = ronda[s] + 1]
  /\ Dejar(s, "claude") /\ curso' = Libre
  /\ pc' = [pc EXCEPT ![s] = "claude"]
  /\ seguido' = [seguido EXCEPT ![s] = TRUE]
  /\ UNCHANGED <<visto, ronda, idas, sig, caidas>>

Fallar(s) ==
  /\ pc[s] = "corre"
  /\ Dejar(s, "error") /\ curso' = Libre /\ FinTurno(s)
  /\ UNCHANGED <<visto, contador, ronda, sig, caidas>>

\* El hook muere sin limpiar (se cierra la app, se apaga el equipo).
Caer(s) ==
  /\ pc[s] \in {"leido", "corre"} /\ caidas < 1
  /\ caidas' = caidas + 1 /\ FinTurno(s)
  /\ UNCHANGED <<md, curso, visto, contador, ronda, sig, perdido>>

\* Un hook posterior ve un RELEVO-en-curso.md caducado y lo archiva.
\* Supuesto: el límite de tiempo supera lo que puede durar un hook vivo.
Recuperar ==
  /\ Corregido /\ curso.ped # 0 /\ pc[curso.duenyo] = "claude"
  /\ curso' = Libre
  /\ UNCHANGED <<md, pc, visto, seguido, contador, ronda, idas, sig, caidas, perdido>>

Paso(s) == Pausar(s) \/ Lanzar(s) \/ Responder(s) \/ Fallar(s)
Next == Recuperar \/ \E s \in Sesiones :
          Escribir(s) \/ Leer(s) \/ Parar(s) \/ Paso(s) \/ Caer(s)

\* SF(Leer) supone que alguna sesión seguirá terminando turnos: el hook solo se
\* ejecuta entonces. Un pedido en cola no despierta por sí solo a nadie; por eso
\* relevo.py avisa al usuario de que está en cola.
Spec == Init /\ [][Next]_vars /\ WF_vars(Recuperar)
             /\ \A s \in Sesiones : WF_vars(Paso(s)) /\ SF_vars(Leer(s))

-----------------------------------------------------------------------------
UnSoloAntigravity == Cardinality({s \in Sesiones : pc[s] = "corre"}) <= 1
TopeDeRondas      == \A s \in Sesiones : idas[s] <= MaxRondas
SinPedidosPisados == ~perdido
NoSeAtasca        == (md.turno = "en-curso" \/ curso.ped # 0)
                       ~> (md.turno # "en-curso" /\ curso.ped = 0)
PedidoSeAtiende   == (md.turno = "antigravity") ~> (md.turno # "antigravity")
=============================================================================
