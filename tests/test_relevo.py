"""python tests/test_relevo.py"""
import os
import sqlite3
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import relevo


class RelevoTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.ws = Path(tmp.name)
        (self.ws / ".coagent").mkdir()
        self.md = self.ws / ".coagent" / "RELEVO.md"
        self.llamadas = []

    def agy(self, ws, prompt, conversacion):
        self.llamadas.append(conversacion)
        return "Revisado: cambié ñ.ts", "conv-1"

    def turno(self, seguido=False, agy=None, sesion="a"):
        return relevo.ciclo(self.ws, seguido, agy or self.agy, lambda ws: "", sesion)

    def pedir(self):
        self.md.write_text("TURNO: antigravity\n\n## Claude\nHice X\n", encoding="utf-8")

    def test_sin_relevo_no_lanza(self):
        self.assertIsNone(self.turno())
        self.md.write_text("TURNO: claude\n", encoding="utf-8")
        self.assertIsNone(self.turno())
        self.assertEqual(self.llamadas, [])

    def test_devuelve_el_mismo_md_a_claude(self):
        self.pedir()
        self.assertEqual(self.turno()["decision"], "block")
        texto = self.md.read_text(encoding="utf-8")
        self.assertTrue(texto.startswith("TURNO: claude\n"))
        self.assertIn("Hice X", texto)
        self.assertIn("cambié ñ.ts", texto)
        self.assertEqual(len(list((self.ws / ".coagent/historial").iterdir())), 1)
        self.assertIsNone(self.turno(True))

    def test_tope_de_rondas_y_reinicio(self):
        for i in range(relevo.MAX_RONDAS):
            self.pedir()
            self.assertIn("decision", self.turno(i > 0))
        self.pedir()
        self.assertNotIn("decision", self.turno(True))
        self.assertEqual(self.llamadas, [None] + ["conv-1"] * (relevo.MAX_RONDAS - 1))
        self.pedir()
        self.assertIn("decision", self.turno(False))
        self.assertIsNone(self.llamadas[-1])

    def test_fallo_avisa_y_no_se_repite(self):
        def roto(*_):
            raise RuntimeError("sin cuota")
        self.pedir()
        r = self.turno(agy=roto)
        self.assertNotIn("decision", r)
        self.assertIn("sin cuota", r["systemMessage"])
        self.assertIn("Hice X", self.md.read_text(encoding="utf-8"))
        self.assertIsNone(self.turno())

    def test_contexto_roto_no_atasca_el_turno(self):
        self.pedir()
        r = relevo.ciclo(self.ws, False, self.agy, lambda ws: 1 / 0)
        self.assertIn("systemMessage", r)
        self.assertTrue(self.md.read_text(encoding="utf-8").startswith("TURNO: error"))

    def test_estado_corrupto_o_no_dict_no_atasca_el_turno(self):
        for contenido in ("{", "null", "[]", '{"ronda": "uno"}', '{"ronda": true}'):
            self.pedir()
            (self.ws / ".coagent/relevo.json").write_text(contenido, encoding="utf-8")
            r = self.turno(True)
            self.assertIn("systemMessage", r)
            self.assertTrue(self.md.read_text(encoding="utf-8").startswith("TURNO: error"))

    def test_sin_git_en_path_no_revienta_rutas_proyecto(self):
        with mock.patch("relevo.subprocess.run", side_effect=FileNotFoundError("git missing")):
            self.assertEqual(relevo.rutas_proyecto(self.ws), [self.ws])

    def test_en_curso_evita_doble_lanzamiento(self):
        def agy(*a):
            self.assertIsNone(self.turno())
            return self.agy(*a)
        self.pedir()
        self.assertIn("decision", self.turno(agy=agy))
        self.assertEqual(len(self.llamadas), 1)

    # Los cuatro casos siguientes son los contraejemplos de TLC (specs/Relevo.tla).
    def test_dos_sesiones_no_lanzan_el_mismo_pedido(self):
        def agy(*a):
            self.assertIsNone(self.turno(sesion="b"))
            self.md.write_text("TURNO: antigravity\notro\n", encoding="utf-8")
            r = self.turno(sesion="b")
            self.assertNotIn("decision", r)
            self.assertIn("en cola", r["systemMessage"])
            return self.agy(*a)
        self.pedir()
        self.turno(agy=agy)
        self.assertEqual(len(self.llamadas), 1)

    def test_pedido_escrito_durante_el_relevo_no_se_pisa(self):
        nuevo = "TURNO: antigravity\n\n## Claude\nHice Y\n"

        def agy(*a):
            self.md.write_text(nuevo, encoding="utf-8")
            return self.agy(*a)
        self.pedir()
        r = self.turno(agy=agy)
        self.assertEqual(self.md.read_text(encoding="utf-8"), nuevo)
        archivo = next((self.ws / ".coagent/historial").iterdir())
        self.assertIn("cambié ñ.ts", archivo.read_text(encoding="utf-8"))
        self.assertIn(archivo.name, r["reason"])

    def test_tope_no_se_reinicia_con_otra_sesion(self):
        for i in range(relevo.MAX_RONDAS):
            self.pedir()
            self.turno(i > 0)
            self.pedir()
            self.turno(False, sesion="b")
        self.pedir()
        self.assertNotIn("decision", self.turno(True))

    def test_relevo_cortado_se_recupera(self):
        curso = self.ws / ".coagent/RELEVO-en-curso.md"
        curso.write_text("TURNO: antigravity\nviejo\n", encoding="utf-8")
        self.pedir()
        self.assertIn("en cola", self.turno()["systemMessage"])  # reciente: puede seguir vivo
        os.utime(curso, (1, 1))
        self.assertIn("decision", self.turno())
        self.assertFalse(curso.exists())
        self.assertTrue(any("viejo" in f.read_text(encoding="utf-8")
                            for f in (self.ws / ".coagent/historial").iterdir()))

    def test_carrera_entre_procesos_tiene_un_solo_ganador(self):
        n = 40
        for i in range(n):
            d = self.ws / str(i) / ".coagent"
            d.mkdir(parents=True)
            (d / "RELEVO.md").write_text("TURNO: antigravity\nx\n", encoding="utf-8")
        codigo = ("import sys; sys.path.insert(0, sys.argv[1]); import relevo; from pathlib import Path\n"
                  f"for i in range({n}):\n"
                  "    if relevo.reclamar(Path(sys.argv[2]) / str(i) / '.coagent'): print(i)")
        ps = [subprocess.Popen([sys.executable, "-c", codigo, str(Path(relevo.__file__).parent), str(self.ws)],
                               stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True) for _ in range(8)]
        salidas = [p.communicate() for p in ps]
        self.assertEqual([e for _, e in salidas if e], [])
        self.assertEqual(sorted(int(x) for o, _ in salidas for x in o.split()), list(range(n)))

    def test_caducado_ya_recuperado_no_borra_el_relevo_vivo(self):
        curso = self.ws / ".coagent/RELEVO-en-curso.md"
        curso.write_text("vivo", encoding="utf-8")
        relevo.recuperar(curso.parent, 1_000)  # otro hook lo vio caducado con esa marca de tiempo
        self.assertTrue(curso.exists())
        os.utime(curso, ns=(2_000, 2_000))
        relevo.recuperar(curso.parent, 2_000)
        self.assertFalse(curso.exists())

    def test_lectura_fallida_devuelve_el_pedido(self):
        self.pedir()
        real = Path.read_text

        def leer(ruta, *a, **k):
            if ruta.name == "RELEVO-en-curso.md":
                raise OSError("bloqueado")
            return real(ruta, *a, **k)
        with mock.patch.object(Path, "read_text", leer):
            self.assertNotIn("decision", self.turno() or {})
        self.assertIn("decision", self.turno())

    def test_lectura_fallida_con_pedido_nuevo_no_pierde_ninguno(self):
        self.pedir()
        real, curso = Path.read_text, self.ws / ".coagent/RELEVO-en-curso.md"

        def leer(ruta, *a, **k):
            if ruta.name == curso.name:
                self.md.write_text("TURNO: antigravity\nHice Y\n", encoding="utf-8")
                raise OSError("bloqueado")
            return real(ruta, *a, **k)
        with mock.patch.object(Path, "read_text", leer):
            relevo.reclamar(curso.parent)
        self.assertFalse(curso.exists())
        self.assertIn("Hice Y", self.md.read_text(encoding="utf-8"))
        archivados = [f.read_text(encoding="utf-8") for f in (curso.parent / "historial").glob("*.md")]
        self.assertTrue(any("Hice X" in t for t in archivados))

    def test_relevo_vivo_no_se_confunde_con_el_caducado(self):
        curso, real = self.ws / ".coagent/RELEVO-en-curso.md", Path.stat
        curso.write_text("caducado", encoding="utf-8")
        os.utime(curso, ns=(10**9, 10**9))
        consultas = []

        def stat(ruta, *a, **k):
            st = real(ruta, *a, **k)
            if ruta.name == curso.name and not consultas:  # otro hook lo recupera y reclama justo después
                consultas.append(st)
                curso.write_text("vivo", encoding="utf-8")
            return st
        with mock.patch.object(Path, "stat", stat):
            relevo.reclamar(curso.parent)
        self.assertTrue(consultas)
        self.assertEqual(curso.read_text(encoding="utf-8"), "vivo")

    def test_pedido_que_desaparece_al_avisar_no_revienta(self):
        self.pedir()
        (self.ws / ".coagent/RELEVO-en-curso.md").write_text("vivo", encoding="utf-8")
        real, veces = Path.read_text, []

        def leer(ruta, *a, **k):
            veces.append(ruta)
            if len(veces) > 1:
                raise FileNotFoundError(ruta)
            return real(ruta, *a, **k)
        with mock.patch.object(Path, "read_text", leer):
            self.assertIsNone(self.turno())

    def test_utf8_invalido_no_atasca(self):
        self.md.write_bytes(b"TURNO: antigravity\nHice \xff\n")
        self.assertIn("decision", self.turno())

    def test_ruta_local_con_porcentaje(self):
        self.assertIn("%20", relevo.normalizar(r"C:\a%20b"))

    def test_sesion_de_la_misma_ruta(self):
        db = self.ws / "s.db"
        c = sqlite3.connect(db)
        c.execute("create table conversation_summaries(conversation_id,title,last_modified_time,"
                  "workspace_uris,status,parent_conversation_id)")
        c.execute("create table conversations_fts(conversation_id,chunk_index,user_body,agent_body)")
        uri = '["file:///c%3A/Users/x/Mi%20App"]'
        c.executemany("insert into conversation_summaries values(?,?,?,?,?,?)", [
            ("vieja", "V", "2026-01-01", uri, "IDLE", ""),
            ("buena", "B", "2026-01-02", uri, "IDLE", ""),
            ("hija", "H", "2026-01-03", uri, "IDLE", "buena"),
            ("vacia", "", "2026-01-05", uri, "IDLE", None),
            ("relevo", "R", "2026-01-06", uri, "IDLE", ""),
            ("otra", "O", "2026-01-04", '["file:///c%3A/Users/x/Mi%20App2"]', "IDLE", "")])
        c.executemany("insert into conversations_fts values('buena',?,?,?)",
                      [(-1, "", ""), (2, "dos", "r2"), (10, "diez", "r10")])
        c.execute("insert into conversations_fts values('vacia',0,null,null)")
        c.execute("insert into conversations_fts values('relevo',0,?,'x')", (relevo.MARCA + " bla",))
        c.commit()
        c.close()
        s = relevo.buscar_sesion([r"C:\Users\x\Mi App"], [db, self.ws / "no-existe.db"])
        self.assertEqual((s["id"], s["usuario"], s["agente"]), ("buena", "diez", "r10"))
        self.assertIsNone(relevo.buscar_sesion([r"C:\nada"], [db]))


if __name__ == "__main__":
    unittest.main()
