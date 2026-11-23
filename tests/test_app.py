"""End-to-end-Rauchtest mit Streamlits AppTest: lädt app.py, klickt jedes Preset, fährt jeden Regler der Seitenleiste an seine Grenzen und klickt den Trainieren-Knopf
(n = 10, 100 Schritte). Geprüft wird, dass kein Python-Fehler auftritt und die erwarteten Meldungen erscheinen (AppTest sieht keine Plotly-Fehler im Browser)."""

import os

import pytest
from streamlit.testing.v1 import AppTest

import znz_constants as C
import znz_modelle as M
import znz_presets as P

APP_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "app.py")
TIMEOUT = int(os.environ.get("APPTEST_TIMEOUT", "300"))
REGLER_ARTEN = ("select_slider", "number_input", "selectbox", "radio")


def _app() -> AppTest:
    at = AppTest.from_file(APP_PATH, default_timeout=TIMEOUT)
    at.run(timeout=TIMEOUT)
    assert not at.exception, [str(e) for e in at.exception]
    return at


def _texte(elemente) -> str:
    return " ".join(e.value for e in elemente)


def _alle_meldungen(at) -> str:
    return " ".join([_texte(at.success), _texte(at.info), _texte(at.warning), _texte(at.error)])


def test_app_laedt_ohne_fehler_und_zeigt_das_vorgerechnete_modell():
    at = _app()
    assert not at.error
    meldungen = _alle_meldungen(at)
    assert "Dieses Netz (Zufalls-Seed 0, 8 000 Schritte, 960 000 Touren)" in meldungen             # E1 zum vorgerechneten Lauf
    assert "In " in meldungen and "von 5 Gewichts-Zufalls-Seeds liegt das Netz mit Greedy unter dem Nächsten Nachbarn" in meldungen   # E2, eingefrorene Messung


@pytest.mark.parametrize("name", list(C.PRESETS))
def test_jedes_preset_laeuft_ohne_fehler(name):
    at = _app()
    at.sidebar.button(key=f"preset_{name}").click().run(timeout=TIMEOUT)
    assert not at.exception, (name, [str(e) for e in at.exception])
    assert not at.error


def test_jeder_regler_der_seitenleiste_an_den_grenzen():
    at = _app()
    regler = [(art, w.key) for art in REGLER_ARTEN for w in getattr(at.sidebar, art) if w.key]
    assert {k for _, k in regler} == set(P.SETTING_SPECS)
    for art, key in regler:
        spec = P.SETTING_SPECS[key]
        werte = (spec.options[0], spec.options[-1]) if spec.options else (spec.lo, spec.hi)
        for wert in werte:
            at = _app()
            if key in ("schritte_select", "init_seed_input"):                       # nur bei „Hier trainieren“ bedienbar
                at.sidebar.radio(key="quelle_select").set_value("trainieren").run(timeout=TIMEOUT)
            if key == "ziehung_input":                                                # nur bei „Gezogen“ bedienbar
                at.sidebar.selectbox(key="einsatz_select").set_value("gezogen").run(timeout=TIMEOUT)
            getattr(at.sidebar, art)(key=key).set_value(wert).run(timeout=TIMEOUT)
            assert not at.exception, (key, wert, [str(e) for e in at.exception])


def test_schritt_regler_der_primaeransicht_an_den_grenzen():
    at = _app()
    s = at.slider(key="e0_schritt_20")
    for wert in (s.min, s.max):
        at.slider(key="e0_schritt_20").set_value(wert).run(timeout=TIMEOUT)
        assert not at.exception
    assert at.slider(key="e0_schritt_20").max == 19


def test_trainingsklick_n10_100_schritte():
    at = _app()
    at.sidebar.button(key="preset_Schnell: 10 Orte").click().run(timeout=TIMEOUT)
    assert "noch kein Modell trainiert" in _texte(at.info)                                       # vor dem Klick: Meldung statt Rechnung
    at.sidebar.select_slider(key="schritte_select").set_value(100).run(timeout=TIMEOUT)
    at.button(key="trainieren_knopf").click().run(timeout=TIMEOUT)
    assert not at.exception, [str(e) for e in at.exception]
    meldungen = _alle_meldungen(at)
    assert "Dieses Netz (Zufalls-Seed 0, 100 Schritte, 12 000 Touren)" in meldungen
    assert "100 Schritte, 12 000 Touren, 108 000 Entscheidungen" in " ".join(c.value for c in at.caption)
    assert at.get("plotly_chart")                                                                  # Lernkurve und Leiter erscheinen
    # das Modell bleibt beim Wechsel eines anderen Reglers erhalten (Einsatz, Instanz)
    at.sidebar.selectbox(key="einsatz_select").set_value("gezogen").run(timeout=TIMEOUT)
    assert not at.exception and "Dieses Netz (Zufalls-Seed 0, 100 Schritte" in _alle_meldungen(at)


def test_zeitwaechter_in_der_app_bricht_ab_mit_meldung(monkeypatch):
    monkeypatch.setattr(C, "ZEITWAECHTER_SEKUNDEN", 0.0)
    at = _app()
    at.sidebar.button(key="preset_Schnell: 10 Orte").click().run(timeout=TIMEOUT)
    at.button(key="trainieren_knopf").click().run(timeout=TIMEOUT)
    assert not at.exception, [str(e) for e in at.exception]
    assert "Nach 0 von 500 Schritten abgebrochen" in _texte(at.warning)


def test_kombination_ohne_vorgerechnetes_modell_meldet_statt_zu_rechnen():
    at = _app()
    at.sidebar.select_slider(key="n_select").set_value(10).run(timeout=TIMEOUT)
    at.sidebar.select_slider(key="d_select").set_value(16).run(timeout=TIMEOUT)
    assert "kein vorgerechnetes Modell" in _texte(at.info) and not at.exception


def test_defektes_vorgerechnetes_modell_gibt_eine_fehlermeldung(tmp_path, monkeypatch):
    (tmp_path / "znz_n20_voll_d32_s0.npz").write_bytes(b"kaputt")
    monkeypatch.setattr(M, "MODELL_ORDNER", tmp_path)
    at = AppTest.from_file(APP_PATH, default_timeout=TIMEOUT)
    at.run(timeout=TIMEOUT)
    assert not at.exception, [str(e) for e in at.exception]
    assert at.error and "unbrauchbar" in _texte(at.error)


def test_handbeispiel_zeigt_die_tabelle_und_den_reinforce_schritt():
    at = _app()
    at.sidebar.button(key="preset_Handbeispiel: fünf Orte").click().run(timeout=TIMEOUT)
    assert not at.exception, [str(e) for e in at.exception]
    text = " ".join(m.value for m in at.markdown)
    assert "0,5212" in text and "0,2241" in text and "0,0670" in text and "0,1877" in text           # Wahrscheinlichkeiten des Handbeispiels
    assert "-0,277571" in text and "-0,615222" in text and "-1,031646" in text                       # Gradienteneinträge
    assert "Für das Mini-Netz gibt es keine Messreihe" in " ".join(c.value for c in at.caption)
    assert "keine Messreihe" in _texte(at.info) or "kein Modell oder keine Messreihe" in _texte(at.info)
