"""Verdikte als reine Funktionen: Schwellen, jede Zahl im Text an handgesetzten Zeilen, Zweige für Nenner 0 und fehlende Intervalle, Zahlenformate."""

import pytest

import znz_evaluation as V


# ------------------------------------------------------------------------------------------------------------- Formate
def test_zahlenformate_deutsch():
    assert V.de(3.14159) == "3,14" and V.de(3.0, 0) == "3" and V.de_vz(0.5) == "+0,50" and V.de_vz(-0.5) == "-0,50"
    assert V.zahl(12480) == "12 480" and V.zahl(960000) == "960 000" and V.zahl(7) == "7" and V.zahl(1850.0) == "1 850"


# ------------------------------------------------------------------------------------------------------------- E1
def _cmp(klasse, v, lo, hi):
    return {"klasse": klasse, "v": v, "lo": lo, "hi": hi, "m": 200}


def test_verdict_lernt_klar_besser_ist_success_mit_allen_zahlen():
    art, text = V.verdict_lernt(3, 500, 60000, 9.5, 17.0, 2.8, _cmp("klar", -7.5, -8.1, -6.9), 200)
    assert art == "success"
    for teil in ("Zufalls-Seed 3", "500 Schritte", "60 000 Touren", "9,50 %", "17,00 %", "7,50 Prozentpunkte weniger", "[Intervall -8,10; -6,90, 200 Instanzen]",
                 "2,80 %", "6,70 Prozentpunkte unter dem Netz"):
        assert teil in text, teil
    assert "das Netz lernt" not in text and "dieses netz" in text.lower()                 # ein Lauf, nicht „das Netz lernt“


def test_verdict_lernt_klar_schlechter_ist_warning():
    art, text = V.verdict_lernt(0, 100, 12000, 20.0, 17.0, 2.8, _cmp("klar", 3.0, 2.0, 4.0), 200)
    assert art == "warning" and "3,00 Prozentpunkte über dem Nächsten Nachbarn" in text


def test_verdict_lernt_gleich_und_klein_sind_info():
    art, text = V.verdict_lernt(0, 100, 12000, 17.05, 17.0, 2.8, _cmp("gleich", 0.05, -0.5, 0.6), 200)
    assert art == "info" and text.startswith("Kein gesicherter Unterschied")
    art, text = V.verdict_lernt(0, 100, 12000, 16.8, 17.0, 2.8, _cmp("klein", -0.2, -0.3, -0.1), 200)
    assert art == "info" and text.startswith("Nur ein kleiner Unterschied") and "-0,20 Prozentpunkte" in text


def test_verdict_lernt_ohne_intervall_und_netz_unter_2opt():
    art, text = V.verdict_lernt(0, 100, 12000, 2.0, 17.0, 2.8, {"klasse": None, "v": -15, "lo": None, "hi": None, "m": 1}, 1)
    assert art == "info" and "mindestens zwei Instanzen (hier 1)" in text and "über dem Netz" in text


# ------------------------------------------------------------------------------------------------------------- E2
@pytest.mark.parametrize("a,b,art", [(5, 0, "success"), (4, 0, "success"), (3, 0, "warning"), (5, 1, "info"), (0, 0, "warning")])
def test_verdict_leiter_arten_und_schwelle_vier_von_fuenf(a, b, art):
    got, text = V.verdict_leiter(a, b, 5, 20, 9.86, 200)
    assert got == art
    assert f"In {a} von 5 Gewichts-Zufalls-Seeds" in text and f"in {b} von 5 unter dem Nächsten Nachbarn mit 2-opt" in text and "n = 20, 200 Instanzen" in text and "9,86 %" in text


def test_verdict_leiter_ohne_seeds_hat_einen_eigenen_zweig():
    art, text = V.verdict_leiter(0, 0, 0, 20, 0.0, 0)
    assert art == "info" and "keine Messreihe" in text


def test_verdict_einheit_zahlen_und_faktor():
    art, text = V.verdict_einheit(190, 190, 246384, 1520, 7.54)
    assert art == "info"
    for teil in ("190 Kandidatenbewertungen", "(190)", "246 384 gegen 1 520", "Faktor 162", "Annahme 8", "nur als Größenordnung belastbar", "7,54 Prozentpunkten", "nicht bei gleichem Rechenaufwand", "das Training kommt hinzu"):
        assert teil in text, teil


def test_verdict_einheit_ohne_vorsprung_und_ohne_nenner():
    art, text = V.verdict_einheit(190, 190, 246384, 1520, -1.5)
    assert "Einen Vorsprung gegen den Nächsten Nachbarn gibt es hier nicht" in text and "+1,50" in text
    art, text = V.verdict_einheit(190, 190, 246384, 0, 1.0)
    assert "keine Zählung" in text and "Faktor" not in text


# ------------------------------------------------------------------------------------------------------------- E3
def _zeilen(unter):
    namen = ["Nur Einbettung", "Nur Attention", "Nur Vorwärtsnetz", "Eine Schicht, d = 16", "Eine Schicht, d = 32"]
    mittel = [19.7, 11.0, 12.0, 10.0, 9.8]
    return [{"name": n, "mittel": m, "unter_nn": u, "s": 5} for n, m, u in zip(namen, mittel, unter)]


def _zeilen_mit_mittelregel(unter, unter_mittel):
    zeilen = _zeilen(unter)
    for z, m in zip(zeilen, unter_mittel):
        z["unter_mittel"] = m
    return zeilen


@pytest.mark.parametrize("unter,zusatz,anzahl", [
    ([0, 5, 5, 5, 5], "Jede der beiden Hälften erreicht allein diese Schwelle.", 4),
    ([0, 5, 2, 5, 5], "Nur Attention erreicht allein diese Schwelle.", 3),
    ([0, 1, 4, 5, 5], "Nur das Vorwärtsnetz erreicht allein diese Schwelle.", 3),
    ([0, 3, 3, 5, 5], "Erst beide Teile zusammen erreichen diese Schwelle.", 2),
    ([0, 0, 0, 0, 0], "Erst beide Teile zusammen erreichen diese Schwelle.", 0),
])
def test_verdict_ablation_zusatz_folgt_der_zaehlung(unter, zusatz, anzahl):
    art, text = V.verdict_ablation(_zeilen(unter))
    assert art == "info" and zusatz in text
    assert f"Von 5 Netzvarianten liegen {anzahl} in mindestens 4 von 5 Seeds unter dem Nächsten Nachbarn" in text
    assert f"Ohne Schicht liegt die Greedy-Lücke bei 19,70 % ({unter[0]} von 5 Seeds" in text and f"mit Schicht bei 9,80 % ({unter[4]} von 5)" in text
    if anzahl == 0:
        assert "(keine)" in text


def test_verdict_ablation_nennt_die_zweite_zaehlregel_und_die_abhaengigkeit():
    art, text = V.verdict_ablation(_zeilen_mit_mittelregel([0, 2, 5, 5, 5], [0, 4, 5, 5, 5]))
    assert "Nur das Vorwärtsnetz erreicht allein diese Schwelle." in text
    assert "bei Nur Attention 4 von 5 und bei Nur Vorwärtsnetz 5 von 5; ob eine Hälfte allein die Schwelle erreicht, hängt dann an der Zählregel." in text
    assert "Im Mittel der Lücke bleibt Nur Attention (11,00 %) hinter Nur Vorwärtsnetz" not in text                           # hier ist Attention im Mittel besser (11,0 gegen 12,0)
    art, text = V.verdict_ablation(_zeilen_mit_mittelregel([0, 5, 5, 5, 5], [0, 5, 5, 5, 5]))
    assert "bei Nur Attention 5 von 5 und bei Nur Vorwärtsnetz 5 von 5." in text and "hängt dann an der Zählregel" not in text
    zeilen = _zeilen_mit_mittelregel([0, 2, 5, 5, 5], [0, 4, 5, 5, 5])
    zeilen[1]["mittel"], zeilen[2]["mittel"] = 16.73, 10.58
    assert "Im Mittel der Lücke bleibt Nur Attention (16,73 %) hinter Nur Vorwärtsnetz (10,58 %) zurück" in V.verdict_ablation(zeilen)[1]


# ------------------------------------------------------------------------------------------------------------- E4 und E5
KURVE = {"schritte": [0, 250, 500, 1000, 2000, 8000], "mittel": [95.0, 12.0, 11.5, 11.0, 10.5, 9.8], "min": [], "max": [], "batch": 120, "val_nn": 16.8, "val_nn_2opt": 2.9}


def test_verdict_kurve_erster_messpunkt_unter_nn_und_nicht_erreicht():
    art, text = V.verdict_kurve(20, KURVE)
    assert art == "info"
    for teil in ("Bei n = 20", "im ersten Messpunkt unter dem Nächsten Nachbarn (16,80 %) bei 250 Schritten (30 000 Touren); dazwischen liegende Schritte sind nicht gemessen", "nach 1 000 Schritten (120 000 Touren) beträgt sie 11,00 %",
                 "nach 8 000 Schritten 9,80 %", "Nächste Nachbar mit 2-opt liegt bei 2,90 %", "im gemessenen Bereich nicht."):
        assert teil in text, teil


def test_verdict_kurve_erreicht_2opt_und_nie_unter_nn():
    k = dict(KURVE, mittel=[95.0, 12.0, 11.5, 11.0, 2.5, 2.0])
    assert "bei 2 000 Schritten." in V.verdict_kurve(20, k)[1]
    k = dict(KURVE, mittel=[95.0, 40.0, 30.0, 25.0, 20.0, 18.0])
    assert "in keinem Messpunkt unter dem Nächsten Nachbarn (16,80 %)" in V.verdict_kurve(20, k)[1]


def test_kurve_kosten_zwei_strecken():
    k = V.kurve_kosten(KURVE)
    # erste Strecke: Schritt 0 bis 250 (30 000 Touren) senkt um 83 Prozentpunkte; zweite: bis 8 000 (930 000 Touren) um 2,2
    assert k["schritt_1"] == 250 and abs(k["pp_1"] - 83.0) < 1e-9 and abs(k["pp_2"] - 2.2) < 1e-9
    assert k["touren_1"] == 30000 and k["touren_2"] == 930000
    assert abs(k["faktor"] - (930000 / 2.2) / (30000 / 83.0)) < 1e-9
    assert V.kurve_kosten(dict(KURVE, mittel=[95.0, 40.0, 30.0, 25.0, 20.0, 18.0])) is None
    assert V.kurve_kosten(dict(KURVE, mittel=[12.0, 11.0, 11.5, 11.0, 10.5, 9.8])) is None            # schon der erste Punkt liegt unter dem Nächsten Nachbarn


def test_verdict_ausblick_zahlen():
    a = {"n": 50, "greedy_direkt": 19.72, "nn": 22.28, "nn_2opt_oropt": 2.19, "seeds_unter_nn_direkt": 5, "seeds": 5, "seeds_unter_nn_null_schuss": 3}
    art, text = V.verdict_ausblick(a)
    assert art == "info"
    for teil in ("n = 50", "19,7 % gegen 22,3 %", "(5 von 5 Seeds darunter)", "17,5 Prozentpunkte über dem Nächsten Nachbarn mit 2-opt und Or-opt", "sind es 3 von 5 Seeds", "Vormessung, nicht in dieser App neu gerechnet"):
        assert teil in text, teil


# ------------------------------------------------------------------------------------------------------------- E0 und Ehrlichkeit
def test_verdict_instanz_mit_und_ohne_messreihe():
    art, text = V.verdict_instanz(20, 4, 4.5, 4.0, 4.8, 200)
    assert art == "info" and "20 Orte, Zufalls-Seed 4" in text and "4,500" in text and "12,5 % über dem Optimum 4,000" in text and "20,0 % darüber" in text and "mittelt über 200 Instanzen" in text
    assert "keine Messreihe" in V.verdict_instanz(5, 0, 16.0, 15.0, 15.0, 0)[1]


def test_ehrlichkeitszeile_nennt_die_voraussetzungen():
    z = V.ehrlichkeit(20, 32, 5, 200)
    for teil in ("Rundtour", "gleichverteilte", "n = 20", "Greedy ab Stadt 0", "eine Schicht, ein Kopf, d = 32", "5 Gewichts-Zufalls-Seeds", "200 Testinstanzen", "ohne Nachbarlisten"):
        assert teil in z
