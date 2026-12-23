# (texto hablado, opción en pantalla, para qué sirve, captura, rects separados por +)
L=lambda say,opt=None,desc=None,shot=None,key=None:dict(say=say,opt=opt,desc=desc,shot=shot,key=key)
INTRO=[L('Un modelo de inteligencia artificial es, en el fondo, un archivo.'),L('Neuronal Studio te deja abrirlo, entenderlo y cambiarlo, en tu propio equipo.'),L('Son catorce secciones, en cuatro pasos.')]
CH={'Inspeccionar':'Primero, inspeccionar.','Intervenir':'Segundo, intervenir.','Entregar':'Tercero, entregar.','Sistema':'Y por último, el sistema.'}
S=[]
def sec(id,ch,title,icon,purpose,open_,lines,result,rtext): S.append(dict(id=id,ch=ch,title=title,icon=icon,purpose=purpose,open=open_,lines=lines,result=result,rtext=rtext))
sec('modelos','Inspeccionar','Modelos','package','Reúne tus modelos y te dice si tu equipo puede con ellos','Modelos es tu biblioteca. Aquí empieza todo.',[
 L('Importar abre un archivo suelto. Carpeta HF, un modelo completo de Hugging Face.','Importar · Carpeta HF','Trae un GGUF, un SafeTensors o una carpeta de Hugging Face','modelos','importar+carpeta'),
 L('Con Ollama vinculas los modelos que ya tienes, sin copiarlos, o descargas uno por su nombre.','Ollama','Vincula lo que ya tienes sin duplicarlo, o descarga por nombre','ollama','panel'),
 L('En cada fila: Grafo abre su estructura, el escudo calcula su huella, y Añadir lo lleva a tu proyecto.','Grafo · SHA-256 · Añadir','Ver por dentro, comprobar que está intacto, usarlo en el proyecto','modelos','grafo+hash+anadir'),
 L('Elige cuánto texto debe recordar, y la memoria se recalcula al instante.','Contexto','Cuánto texto recuerda el modelo, y cuánta memoria cuesta','requisitos','contexto'),
 L('Medir real lo pone a trabajar y cronometra la velocidad en tu equipo.','Medir real','Genera 128 tokens y mide la velocidad de verdad','requisitos','medir')],
 'Resultado: sabes cuánta memoria pide el modelo antes de usarlo, y a qué velocidad responde.','Sabes si cabe y a qué velocidad va')
sec('inspeccion','Inspeccionar','Inspección','network','Abre el modelo por dentro, en modo de solo lectura','Inspección abre el modelo por dentro, sin modificarlo.',[
 L('Arquitectura dibuja sus capas. Haz clic en una para desplegarla, o busca un tensor.','Arquitectura','El mapa de capas del modelo, con buscador','arquitectura','grafo'),
 L('Propuesta ensaya cambios sobre el dibujo, y Diff visual lo compara con otro modelo.','Propuesta · Diff visual','Ensaya sin tocar el archivo y compara con otro modelo','arquitectura','propuesta+diff'),
 L('En Tensores, Muestra lee los pesos reales y calcula su distribución.','Tensores · Muestra','Lee los pesos y calcula media, rango, atípicos e histograma','tensores','muestra'),
 L('El botón por cero nueve apunta ese tensor para bajarle la fuerza más tarde.','×0.9','Añade el tensor a la pila de ediciones, con menos fuerza','tensores','escala'),
 L('Inventario resume cuánto ocupa cada parte, y lo exporta como informe.','Inventario · MD · JSON · CSV','Qué ocupa cada parte del modelo, listo para exportar','inventario','tabla+md')],
 'Resultado: una radiografía real. Este tensor tiene nueve millones de valores, casi todos cerca de cero.','Una radiografía real de los pesos')
sec('circuitos','Intervenir','Circuitos','brain','Tu cuaderno para investigar cómo piensa el modelo','Circuitos es tu cuaderno de investigación. Las notas las escribes tú.',[
 L('Cada nodo es una hipótesis, algo observado, una operación o una memoria externa.','Tipo de nodo','Hipótesis, observable, operación propuesta o memoria externa','circuitos','tipo'),
 L('Marca cuánta certeza tienes, y enlázalo a un tensor si hace falta.','Incertidumbre · Tensor','Cuánto te fías de la idea y a qué parte del modelo apunta','circuitos','incert+tensor'),
 L('Conecta los nodos para contar cómo una idea lleva a la siguiente.','Conectar','Une ideas y explica la relación entre ellas','circuitos','destino'),
 L('Bóveda lo convierte en notas Markdown, listas para Obsidian.','Bóveda · Generar · Sincronizar','Notas Markdown que puedes abrir en Obsidian','boveda','escribir+sync')],
 'Resultado: un mapa de lo que sospechas, lo que viste, y lo que vas a probar.','Tus hipótesis, ordenadas y enlazadas')
sec('editor','Intervenir','Editor','sliders','Cambia cómo se comporta el modelo','Editor cambia cómo se comporta el modelo.',[
 L('En Steering escribes una instrucción. Aplicar la activa al momento, sin tocar los pesos.','Steering · Aplicar','Una instrucción que cambia la conducta sin modificar pesos','editor','texto+aplicar'),
 L('Comparar A B enseña la respuesta con ella y sin ella. También puedes guardarla como modelo nuevo.','Comparar A/B · Persistir','Contrasta el efecto, o guárdalo como modelo en Ollama','editor','ab+derivado'),
 L('Pila acumula cambios sobre los pesos: bajar un tensor, o apagarlo. Todo se puede deshacer.','Pila','Escala o apaga tensores, con deshacer y rehacer','pila','op'),
 L('Preparar crea el programa que escribe esos cambios en un archivo SafeTensors nuevo.','Preparar','Genera el script que hornea la pila en un archivo aparte','pila','hornear'),
 L('Y Hechos deja anotado un dato que quieres corregir, con sus pruebas.','Hechos','Registra qué dato corregir y cómo comprobarlo','hechos','form')],
 'Resultado: la misma pregunta, con dos comportamientos distintos.','Misma pregunta, otro comportamiento')
sec('fusion','Intervenir','Fusión','git-merge','Combina varios modelos en uno solo','Fusión combina varios modelos en uno solo.',[
 L('Elige el método. Slerp mezcla dos modelos; TIES y DARE combinan varios; Frankenmerge apila capas de cada uno.','Método','SLERP, Linear, TIES, DARE-TIES, Task Arithmetic, Model Stock o Frankenmerge','fusion','metodo'),
 L('Después, la precisión, y qué vocabulario se conserva.','Dtype · Tokenizer','La precisión del resultado y el vocabulario que se queda','fusion','dtype+token'),
 L('Marca los modelos. La app comprueba que sean compatibles.','Incluir modelos','Elige cuáles entran; la app valida que encajen','fusion','modelos'),
 L('Compilar escribe la receta, y Fusionar la ejecuta con mergekit.','Compilar · Fusionar','Genera la receta YAML y la ejecuta con mergekit','fusion-yaml','ejecutar+yaml')],
 'Resultado: una receta que puedes leer, guardar y repetir.','Una receta de fusión reproducible')
sec('entrenar','Intervenir','Entrenar','trending-up','Enseña al modelo con tus propios ejemplos','Entrenar le enseña tu trabajo, con tus propios ejemplos.',[
 L('Importa tus datos. La app los revisa y reserva una parte para validar.','Importar','Un JSONL o CSV: lo valida y separa entrenamiento y validación','entrenar','importar'),
 L('Cu Lora gasta poca memoria de vídeo. La versión FSDP reparte la carga con la RAM.','QLoRA · FSDP','Para gráficas modestas, o modelos grandes apoyados en la RAM','entrenar','qlora+fsdp'),
 L('Lora de dieciséis bits gana fidelidad, y SFT completo actualiza todos los pesos.','LoRA 16-bit · SFT','Más fidelidad, o reentrenar el modelo entero','entrenar','lora+sft'),
 L('En ajustes avanzados cambias el ritmo de aprendizaje, las épocas y la semilla.','Ajustes avanzados','Ritmo, lote, épocas, longitud y semilla','entrenar','avanzados'),
 L('Elige TRL o Axolotl, y Generar escribe el programa completo.','TRL · Axolotl · Generar','El formato del entrenamiento, y su script listo para ejecutar','entrenar','trl+axolotl+generar')],
 'Resultado: un programa listo que produce un adaptador ligero. Para ejecutarlo hace falta una gráfica NVIDIA.','De tus ejemplos a un adaptador')
sec('olvido','Intervenir','Olvido','eraser','Que deje de responder algo, sin perder el resto','Olvido sirve para que el modelo deje de responder algo, sin perder lo demás.',[
 L('Arriba escribes lo que debe olvidar. Abajo, lo que debe conservar.','Sondas de olvido y retención','Preguntas con el término que no debe, o sí debe, aparecer','olvido','sondasF+sondasR'),
 L('Los mínimos marcan la nota para dar el cambio por bueno.','Gates','El umbral de olvido y de utilidad que exiges','olvido','gate'),
 L('Evaluar hace esas preguntas al modelo y puntúa sus respuestas.','Evaluar','Pregunta al modelo de verdad y coloca el punto en la gráfica','olvido','evaluar+grafica'),
 L('Debajo eliges el algoritmo y generas el entrenamiento.','Algoritmo · Generar','SimNPO, NPO, GradDiff o RMU, y su script','olvido2','algoritmo+generar'),
 L('Y Limpieza borra los archivos derivados que ya no quieres.','Limpieza','Elimina derivados del proyecto; el original no se toca','olvido2','limpieza')],
 'Resultado: una medición real. El modelo original conserva todo, pero solo supera la mitad del olvido. Aún no pasa.','Una medida honesta: todavía no pasa')
sec('cuantizar','Intervenir','Cuantizar','zap','Reduce el tamaño para que quepa y vaya más rápido','Cuantizar reduce el modelo para que quepa y vaya más rápido.',[
 L('Indica el contexto que vas a usar, y el formato de destino.','Contexto · Formato','Cuánto texto usarás y a qué precisión quieres bajar','cuantizar','ctx+tipo'),
 L('La tabla compara cada formato: cuánto pesará, cuánto cabe en tu gráfica, y qué calidad pierdes.','Tabla de perfiles','De Q2 a F16: peso, ajuste a tu equipo y calidad','cuantizar','tabla'),
 L('Cuantizar crea un archivo aparte. El original nunca se toca.','Cuantizar','Escribe un GGUF nuevo con llama-quantize','cuantizar','cuantizar')],
 'Resultado: la estimación baja de ocho coma siete gigas, a dos coma seis.','El mismo modelo, mucho más ligero')
sec('disenar','Intervenir','Diseñar','boxes','Crea la arquitectura de un modelo desde cero','Diseñar crea la arquitectura de un modelo desde cero.',[
 L('Capas y dimensión deciden su tamaño. Las cabezas, cómo reparte la atención.','Capas · d_model · Cabezas','El tamaño del modelo y cómo reparte su atención','disenar','dim+capas+heads'),
 L('Inicializar prepara un modelo con pesos aleatorios. Exportar guarda su configuración.','Inicializar · Exportar','Script de pesos iniciales y config.json','disenar','inicializar+exportar')],
 'Resultado: el plano de un modelo de cien millones de parámetros, listo para entrenar.','El plano de tu propio modelo')
sec('pruebas','Entregar','Pruebas','flask-conical','Habla con el resultado y mídelo','Pruebas es donde hablas con el resultado.',[
 L('Chat conversa con cualquier modelo de Ollama, y mide cada respuesta.','Chat','Conversa y ve los tiempos reales de cada respuesta','chat','tab+modelo'),
 L('A B lanza la misma pregunta a dos modelos, lado a lado.','A/B','La misma pregunta a dos modelos a la vez','ab','a+b'),
 L('Confianza muestra lo seguro que estaba de cada palabra. En muestreo ajustas creatividad y semilla.','Confianza · Muestreo','Seguridad por palabra; temperatura, semilla y contexto','ab','confianza+muestreo'),
 L('Batch repite una lista de preguntas, y marca cuáles acierta.','Batch','Una lista de pruebas repetible, con aprobado o fallo','batch','tabla')],
 'Resultado: respuestas con números, no con impresiones.','Respuestas con números, no impresiones')
sec('exportar','Entregar','Exportar','download','Prepara el modelo para usarlo fuera de la app','Exportar prepara el modelo para usarlo fuera.',[
 L('Modelfile reúne modelo, instrucción y temperatura, para crearlo en Ollama con un comando.','Modelfile','Modelo, instrucción, temperatura y contexto en un archivo','exportar','modelfile+salida'),
 L('NeuralIR guarda la descripción de su estructura.','NeuralIR','La estructura del modelo en JSON','exportar','neuralir'),
 L('Y Copia SHA duplica el modelo entero, y comprueba que es idéntico.','Copia SHA','Copia completa, con visión y borrador, verificada','exportar','sha')],
 'Resultado: Gem dos, una copia de cuatro coma seis gigas, con la misma huella que el original.','Gem2: una copia exacta y verificada')
sec('publicar','Entregar','Publicar','rocket','Documenta el modelo y compártelo si quieres','Publicar documenta el modelo, y lo comparte si tú quieres.',[
 L('La lista de arriba dice qué falta: licencia, huella, ficha y revisión.','Lista de revisión','Qué falta antes de compartirlo','publicar','lista'),
 L('Model Card redacta la ficha, con el propósito, los cambios y los límites.','Model Card','La ficha del modelo, escrita con los datos del proyecto','publicar','card'),
 L('Ollama local lo crea solo en tu equipo. Subir lo publica, y viene apagado.','Ollama local · Subir','En tu equipo, o en internet con doble confirmación','publicar','local+subir')],
 'Resultado: un modelo documentado, que otra persona puede entender.','Un modelo que otros pueden entender')
sec('historial','Sistema','Historial','git-branch','Guarda cada paso del proyecto','Historial guarda cada paso del proyecto.',[
 L('Importar, exportar, fusionar o entrenar crea una revisión.','Revisiones','Cada paso terminado queda registrado','historial','grafo'),
 L('Compara dos para ver qué cambió, y Activar retoma el trabajo desde una de ellas.','Comparar · Activar','Ve las diferencias y continúa desde cualquier punto','historial','a+b')],
 'Resultado: siempre sabes de dónde salió cada modelo.','Siempre sabes de dónde salió cada modelo')
sec('ajustes','Sistema','Ajustes','settings','Conecta la app con tus herramientas','Ajustes conecta la app con tus herramientas.',[
 L('En General indicas dónde están Ollama, llama punto cpp y Python.','General','Rutas de Ollama, llama.cpp, Python y Obsidian','ajustes','rutas'),
 L('Los permisos empiezan apagados: descargar, ejecutar procesos y publicar. Tú decides.','Permisos','Red, procesos y publicación: apagados hasta que tú quieras','ajustes','red+proc+pub'),
 L('API abre un servidor compatible con OpenAI, solo en tu equipo y con clave de acceso.','API','Servidor local en 127.0.0.1:1337, protegido con token','ajustes-api','panel'),
 L('Y Hardware muestra qué tienes instalado, y qué falta.','Hardware','Tu equipo y las herramientas detectadas','ajustes-hw','panel')],
 'Resultado: tus otros programas pueden usar tus modelos, sin salir de tu equipo.','Tus programas, con tus modelos')
OUTRO=[L('Y si no recuerdas dónde está algo, Control K te lleva.','Ctrl + K','Escribe y salta a cualquier sección','paleta','caja'),L('Importa, entiende, modifica, prueba y entrega.'),L('Neuronal Studio. Tu inteligencia artificial, en tu equipo.')]
def clips():
    out=[]; add=lambda id,l:out.append((id,l['say'] if isinstance(l,dict) else l))
    for i,l in enumerate(INTRO): add(f'intro-{i}',l)
    ch=None
    for s in S:
        if s['ch']!=ch: ch=s['ch']; add('ch-'+ch,CH[ch])
        add(s['id']+'-open',s['open'])
        for i,l in enumerate(s['lines']): add(f"{s['id']}-{i}",l)
        add(s['id']+'-res',s['result'])
    for i,l in enumerate(OUTRO): add(f'outro-{i}',l)
    return out
if __name__=='__main__': c=clips(); print(len(c),'frases',sum(len(t) for _,t in c),'caracteres')
