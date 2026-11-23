"""Jede Zahl der README gegen die eingefrorene Messung (znz_frozen.json) und die Module der Demo.

„Exakt aus der Datei“: die Auswertung der gespeicherten Längen ergibt genau die Zahl der README (auf die gedruckten Stellen). Zusätzlich Bänder um die Zahlen der Vormessung
(Erwartung aus `numpy.default_rng`, hier mit SplitMix64 neu gemessen). Zahlen ohne Test stehen in der README als „Messung dieser README, nicht im Test“ (Zeiten der Kalibrierung).
Die Datei selbst rechnet tests/test_frozen.py an Ausschnitten als Band neu; die Zahlen des Handbeispiels stehen exakt in tests/test_net.py und tests/test_train.py."""

import re
import subprocess
import sys
from pathlib import Path

import numpy as np

import znz_constants as C
import znz_cost as K
import znz_evaluation as V
import znz_stats as S
import znz_texts as TX

ROOT = Path(__file__).resolve().parent.parent
README = (ROOT / "README.md").read_text(encoding="utf-8")
F = V.load_frozen()
de, zahl = V.de, V.zahl


def steht(*teile):
    for teil in teile:
        assert teil in README, f"nicht in der README: {teil}"


def _leiter(n, variante="voll", d=32):
    return V.leiter_zahlen(F, n, variante, d)


# ------------------------------------------------------------------------------------------------------------- Befunde
def _lernen_pruefen(n, band):
    z = _leiter(n)
    assert z["s"] == 5 and z["m"] == C.TEST_N[n]
    assert band[0] <= z["mittel"] <= band[1]                                         # Band um die Vormessung (3,84 bzw. 9,86)
    steht(f"{de(z['mittel'])} % (Streuung der Seed-Mittel {de(z['sd'])}; {de(z['min'])} bis {de(z['max'])})")


def test_befund_lernen_n10():
    _lernen_pruefen(10, (2.8, 5.0))


def test_befund_lernen_n20():
    _lernen_pruefen(20, (8.5, 11.5))


def test_befund_gegner():
    bander = {10: dict(nn=(9.0, 12.0), zw=(0.3, 1.2), zug=(60, 110)), 20: dict(nn=(15.5, 19.5), zw=(2.0, 3.6), zug=(400, 600))}
    for n in (10, 20):
        gg = V.gegner_gaps(F, n)
        z = F["gegner"][str(n)]["nn_2opt"]
        assert bander[n]["nn"][0] <= gg["nn"].mean() <= bander[n]["nn"][1]
        assert bander[n]["zw"][0] <= gg["nn_2opt"].mean() <= bander[n]["zw"][1]
        assert bander[n]["zug"][0] <= z["zugauswertungen_mittel"] <= bander[n]["zug"][1]
        steht(f"{de(gg['nn'].mean())} % / {de(gg['nn_2opt'].mean())} % / {de(gg['zufall'].mean())} %")
        steht(f"{de(z['zugauswertungen_mittel'], 1)} ({z['zugauswertungen_min']} bis {zahl(z['zugauswertungen_max'])})")
        assert z["zugauswertungen_min"] >= K.k_pruefrunde_2opt(n)                      # mindestens eine Prüfrunde
    steht("9,76 % / 17,30 %", "0,59 % / 2,61 %")                                      # Tabelle Vormessung gegen Neumessung
    steht("79,6 / 492,1")


def test_befund_seeds_unter_den_gegnern():
    for n in (10, 20):
        z = _leiter(n)
        assert (z["unter_nn"], z["unter_2opt"]) == (5, 0)
        assert z["unter_nn"] >= 4 and z["unter_2opt"] <= 1                              # Band der Planung: mindestens 4 von 5, höchstens 1 von 5
    steht("n = 10 und n = 20: 5 von 5 / 0 von 5", "in keinem Seed (0 von 5, n = 10 und 20)")


def test_befund_gezogen():
    assert 6.0 < _leiter(10)["gezogen_mittel"] < 6.2 and 15.4 < _leiter(20)["gezogen_mittel"] < 15.5
    steht(f"n = 10: {de(_leiter(10)['gezogen_mittel'])} %; n = 20: {de(_leiter(20)['gezogen_mittel'])} %")
    assert _leiter(20)["gezogen_mittel"] > _leiter(20)["mittel"] and _leiter(10)["gezogen_mittel"] > _leiter(10)["mittel"]   # schlechter als Greedy


def test_befund_zaehlung_k_und_o():
    assert (K.k_konstruktion(10), K.k_konstruktion(20)) == (45, 190)
    o10, o20 = K.ops_netz_tour(10, 32), K.ops_netz_tour(20, 32)
    assert (o10, o20) == (113704, 246384) and (K.ops_kandidaten(45), K.ops_kandidaten(190)) == (360, 1520)
    assert round(o10 / 360) == 316 and round(o20 / 1520) == 162
    steht("45 / 190, beide gleich", "n = 10: 113 704 / 360 (Faktor 316); n = 20: 246 384 / 1 520 (Faktor 162)", "das 162-Fache", "35 184", "34 160")
    steht("n = 10: 480 000 Touren, 4,32 Mio Entscheidungen; n = 20: 960 000 Touren, 18,24 Mio Entscheidungen")
    assert K.training_entscheidungen(4000, 10) == 4320000 and K.training_entscheidungen(8000, 20) == 18240000


def test_befund_lernkurve():
    for n in (10, 20):
        k = V.kurve_zahlen(F, n)
        st_, m = k["schritte"], k["mittel"]
        erste = next(s for s, g in zip(st_, m) if g < k["val_nn"])
        assert erste == 250 and erste <= 500                                             # Band der Planung: spätestens Schritt 500
        assert m[st_.index(250)] < k["val_nn"]
    k10, k20 = V.kurve_zahlen(F, 10), V.kurve_zahlen(F, 20)
    i = k20["schritte"].index
    steht(f"Schritt 0: {de(k20['mittel'][0])} %", f"250 (30 000 Touren): {de(k20['mittel'][i(250)])} %", f"({de(k20['val_nn'])} % auf den Validierungsinstanzen)",
          f"1 000: {de(k20['mittel'][i(1000)])} %", f"8 000: {de(k20['mittel'][i(8000)])} %")
    j = k10["schritte"].index
    steht(f"Schritt 250: {de(k10['mittel'][j(250)])} % (Nächster Nachbar {de(k10['val_nn'])} %)", f"1 000: {de(k10['mittel'][j(1000)])} %", f"4 000: {de(k10['mittel'][j(4000)])} %")
    assert 10.0 <= k20["mittel"][i(1000)] <= 13.0                                        # Band der Planung um 11,46 %
    assert k20["val_nn"] > k20["mittel"][i(250)] > k20["val_nn_2opt"]
    kk = V.kurve_kosten(k20)
    steht(f"rund {zahl(kk['faktor'])}-mal;", "größenordnungsmäßig 400- bis 800-mal so viele Touren")
    assert 400 <= kk["faktor"] <= 800
    for ende, erwartet in ((7000, 750), (6500, 440)):                                    # andere Endpunkte der schwankenden Kurve (README: rund 750 bzw. 440)
        i_e = k20["schritte"].index(ende) + 1
        kk_e = V.kurve_kosten(dict(k20, schritte=k20["schritte"][:i_e], mittel=k20["mittel"][:i_e]))
        assert abs(kk_e["faktor"] - erwartet) < 6, (ende, kk_e["faktor"])
    kk3 = V.kurve_kosten(dict(k20, mittel=k20["mittel"][:-3] + [float(np.mean(k20["mittel"][-3:]))] * 3))                     # Mittel der letzten drei Messpunkte als Endwert
    assert abs(kk3["faktor"] - 660) < 6, kk3["faktor"]
    steht("mit Schritt 7 000 als Endpunkt rund 750, mit Schritt 6 500 rund 440, mit dem Mittel der letzten drei Messpunkte rund 660")


def test_befund_ablation():
    z = {r["name"]: r for r in V.ablation_zeilen(F, 20)}
    e, a, f, d16, d32 = (z[n] for n in ("Nur Einbettung", "Nur Attention", "Nur Vorwärtsnetz", "Eine Schicht, d = 16", "Eine Schicht, d = 32"))
    assert 17.5 <= e["mittel"] <= 22.5 and e["unter_nn"] <= 1                           # Band der Planung (19,70 %, 0 von 5)
    assert 8.5 <= d16["mittel"] <= 11.5 and 8.5 <= d32["mittel"] <= 11.5
    assert (e["unter_nn"], a["unter_nn"], f["unter_nn"], d16["unter_nn"], d32["unter_nn"]) == (0, 2, 5, 5, 5)
    assert (e["unter_mittel"], a["unter_mittel"], f["unter_mittel"], d16["unter_mittel"], d32["unter_mittel"]) == (0, 4, 5, 5, 5)     # einfache Regel: Seed-Mittel unter dem Mittel des Nächsten Nachbarn
    steht(f"nur Einbettung {de(e['mittel'])} % (0 von 5); nur Attention {de(a['mittel'])} % (2 von 5 mit Intervall ohne 0; 4 von 5, wenn nur die mittlere Lücke des Seeds unter der des Nächsten Nachbarn liegen muss); nur Vorwärtsnetz {de(f['mittel'])} % (5 von 5); "
          f"eine Schicht d = 16 {de(d16['mittel'])} % (5 von 5); d = 32 {de(d32['mittel'])} % (5 von 5)")
    steht(f"**Attention allein** ({de(a['mittel'])} %, Streuung zwischen den Seeds {de(a['sd'])} Prozentpunkte) liegen 2 von 5 Seeds darunter", "und 4 von 5, wenn nur die mittlere Lücke des einzelnen Seeds unter der mittleren Lücke des Nächsten Nachbarn",
          f"alle 5 Seeds unter dem Nächsten Nachbarn ({de(f['mittel'])} %, {de(f['mittel'] - d32['mittel'])} Prozentpunkte hinter der vollen Schicht mit {de(d32['mittel'])} %)")
    assert a["mittel"] > f["mittel"] and abs(f["mittel"] - d32["mittel"] - 0.66) < 0.005                # Attention allein bleibt im Mittel hinter dem Vorwärtsnetz allein zurück
    steht(f"{de(e['mittel'])} %, 0 von 5", f"{de(e['mittel'])} % **über** dem Nächsten Nachbarn ({de(V.gegner_gaps(F, 20)['nn'].mean())} %)")
    steht(f"{de(d16['mittel'])} % gegen {de(d32['mittel'])} %")
    assert f["unter_nn"] >= 4 and a["unter_nn"] < 4                                       # der Zusatz des Verdikts folgt dieser Zählung
    text = V.verdict_ablation(V.ablation_zeilen(F, 20))[1]
    assert "Nur das Vorwärtsnetz erreicht allein diese Schwelle." in text
    assert "bei Nur Attention 4 von 5 und bei Nur Vorwärtsnetz 5 von 5; ob eine Hälfte allein die Schwelle erreicht, hängt dann an der Zählregel." in text
    assert e["mittel"] > V.gegner_gaps(F, 20)["nn"].mean()                                  # ohne Schicht über dem Nächsten Nachbarn


def test_befund_anteil_kuerzerer_touren_je_testinstanz():
    """Der Vorsprung gegen den Nächsten Nachbarn gilt im Mittel; je Testinstanz ist die Tour des Netzes (d = 32, volle Schicht) nur auf 67 bis 78 % der Karten kürzer."""
    spannen = {}
    for n in (10, 20):
        gg = V.gegner_gaps(F, n)
        anteile = [float((V.lauf_gaps(F, r) < gg["nn"]).mean()) for r in V.netz_laeufe(F, n, "voll", 32)]
        spannen[n] = (round(100 * min(anteile)), round(100 * max(anteile)))
    assert spannen == {10: (67, 73), 20: (71, 78)}
    steht("nur auf 67 bis 73 % (n = 10) bzw. 71 bis 78 % (n = 20) der Karten kürzer")


def test_ablation_nur_attention_zwei_seeds_nur_knapp_unter_dem_nn():
    """README: die obere Intervallgrenze der zwei gezählten Seeds liegt bei etwa -0,1 Prozentpunkten; die zwei zusätzlich nach dem Seed-Mittel gezählten Seeds haben ein Intervall mit 0."""
    gg = V.gegner_gaps(F, 20)
    cmp_ = [S.compare(V.lauf_gaps(F, r), gg["nn"]) for r in V.netz_laeufe(F, 20, "attention", 32)]
    unter = [c for c in cmp_ if c["v"] < 0 and c["hi"] < 0]
    assert len(unter) == 2 and all(-0.13 < c["hi"] < -0.09 for c in unter)
    assert len([c for c in cmp_ if c["v"] < 0 and c["hi"] >= 0]) == 2
    steht("die obere Intervallgrenze liegt bei etwa −0,1 Prozentpunkten", "die zwei zusätzlich gezählten Seeds haben ein Intervall, das 0 einschließt")


def test_befund_endpunkt_schwankung():
    spannen = {}
    for n in (10, 20):
        sds = [float(np.std([p[1] for p in r["val_kurve"][-6:]], ddof=1)) for r in V.netz_laeufe(F, n, "voll", 32)]
        spannen[n] = (min(sds), max(sds))
        assert V.endpunkt_streuung(F, n) == spannen[n]
    steht(f"n = 20: {de(spannen[20][0])} bis {de(spannen[20][1])} Prozentpunkte; n = 10: {de(spannen[10][0])} bis {de(spannen[10][1])}")


def test_befund_vormessung_gegen_neumessung_tabelle():
    z10, z20 = _leiter(10), _leiter(20)
    steht(f"| {de(z10['mittel'])} % |", f"| {de(z20['mittel'])} % |")
    steht("3,84 %", "9,86 %", "10,58 % / 17,40 %", "0,68 % / 2,78 %", "80 / 501", "19,70 %", "9,99 % gegen 9,76 %", "11,46 %")         # Spalte Vormessung (Messung der Vormessung, nicht im Test)
    k20 = V.kurve_zahlen(F, 20)
    steht(f"| {de(k20['mittel'][k20['schritte'].index(1000)])} % |")
    assert abs((z20["mittel"] - V.gegner_gaps(F, 20)["nn_2opt"].mean()) - 7.3) < 0.1
    steht("rund 7,3 Prozentpunkte über ihm (9,93 gegen 2,61 %)")
    assert max(abs(3.84 - z10["mittel"]), abs(9.86 - z20["mittel"]), abs(10.58 - V.gegner_gaps(F, 10)["nn"].mean()), abs(11.46 - 12.04)) <= 0.9
    steht("höchstens 0,9 Prozentpunkte")
    assert max(abs(80 - 79.6) / 80, abs(501 - 492.1) / 501) <= 0.018                                    # Zugauswertungen NN + 2-opt, Vormessung gegen Neumessung
    steht("die Zugauswertungen um höchstens 1,8 %")


def test_befund_ausblick_n50_nur_gegen_die_datei():
    a = F["ausblick_n50"]
    steht(f"direkt trainiert {de(a['greedy_direkt'])} % gegen {de(a['nn'])} % des Nächsten Nachbarn (5 von 5 Seeds darunter)", f"Nächster Nachbar + 2-opt + Or-opt {de(a['nn_2opt_oropt'])} %",
          f"Null-Schuss (Training bei n = 20, Lernrate 0,001) {de(a['greedy_null_schuss'])} %, 3 von 5 Seeds darunter")
    steht("Lernrate 0,003 für das direkt trainierte Netz", "nur auf 182 von 200 Instanzen als optimal bewiesen", "gepaarter Wilcoxon-Test mit p < 0,05")
    assert (a["referenz_bewiesen"], a["referenz_instanzen"], a["schritte"]) == (182, 200, 4000)


# ------------------------------------------------------------------------------------------------------------- Texte
def test_annahmenblock_der_app_steht_wortgleich_in_der_readme():
    assert TX.ASSUMPTIONS_MARKDOWN.strip() in README


def test_zahlen_der_parameter_in_der_readme():
    steht("12 480 (eine Schicht, d = 32), 3 168 (d = 16), 4 192 (nur Einbettung), 8 288 (nur Attention), 8 384 (nur Vorwärtsnetz), 22 (Mini-Netz des Handbeispiels)")


def test_testzahl_der_readme_stimmt_mit_der_suite_ueberein():
    m = re.search(r"(\d+) Tests in (\d+) Dateien", README)
    assert m, "Testzahl fehlt in der README"
    out = subprocess.run([sys.executable, "-m", "pytest", "--collect-only", "-q", "-p", "no:cacheprovider", str(ROOT / "tests")], capture_output=True, text=True, cwd=ROOT, timeout=170).stdout
    zeilen = [z for z in out.splitlines() if "::" in z]
    assert int(m.group(1)) == len(zeilen)
    assert int(m.group(2)) == len(list((ROOT / "tests").glob("test_*.py")))


def test_verbotene_formulierungen_fehlen():
    texte = {"README": README, "znz_texts": Path(ROOT / "znz_texts.py").read_text(encoding="utf-8"), "app": Path(ROOT / "app.py").read_text(encoding="utf-8"),
             "znz_evaluation": Path(ROOT / "znz_evaluation.py").read_text(encoding="utf-8"), "znz_constants": Path(ROOT / "znz_constants.py").read_text(encoding="utf-8")}
    for name, t in texte.items():
        for wort in (r"\bträgt\b", r"\btragen\b", "TLA", "Saatwert", "Schwanz", "läuft lokal", "Konfiguration ", "Parameterwahl", "Verfahrenswahl", "Wahlregeln"):
            treffer = re.findall(wort, t)
            if name == "app" and wort == "Konfiguration ":
                continue                                                                                 # Permalink-Caption (Standardtext des Portfolios)
            assert not treffer, (name, wort)
    assert "Der Satz „Merkmalsnetz mit 145 Parametern ordnet Züge“" not in README                          # Q1: Netze K und Z
    assert " – " not in TX.INTRO and " – " not in TX.SO_FUNKTIONIERT and " – " not in TX.ASSUMPTIONS_MARKDOWN                   # kein Gedankenstrich im Fließtext der Anzeigetexte


def test_jeder_testverweis_der_readme_gibt_es():
    """Die Spalte „Test“ der Befundtabelle nennt Datei und Testfunktion: beide müssen existieren."""
    verweise = re.findall(r"`(test_[a-z_]+\.py)(?:::(test_[a-z0-9_]+))?`", README)
    assert len(verweise) >= 12
    for datei, funktion in verweise:
        pfad = ROOT / "tests" / datei
        assert pfad.exists(), datei
        if funktion:
            assert f"def {funktion}(" in pfad.read_text(encoding="utf-8"), (datei, funktion)


def test_einschraenkungen_nach_der_aussagenpruefung_stehen_in_readme_und_app_texten():
    steht("Das Mittel enthält die eigene Tour; der erwartete Schritt ist deshalb (B−1)/B-mal der Gradient (hier 119/120)")
    assert "(B−1)/B-mal der Gradient (hier 119/120)" in TX.FORMELN and (C.BATCH - 1, C.BATCH) == (119, 120)
    assert "gemessen in `basislinie-lernen-demo`" in TX.ERKLAERTABELLE
    assert "Wo die Rechenzeit liegt, misst diese Demo nicht." in TX.ZAEHLREGEL and "Wahrheit" not in TX.ZAEHLREGEL
    steht("wo die Rechenzeit liegt, misst diese Demo nicht", "nur die Wahl einer Anzeige-Instanz per Knopf nutzt Python-`random`")
    steht("Multiplikations-Additions-Paare", "nur als Größenordnung belastbar", "Dieses kleine Netz (eine Schicht, ein Kopf, d = 32; Lernrate 0,001, nur für das volle Netz bei n = 20 aus drei Werten gewählt, sonst nicht abgestimmt) schlägt in 5 von 5 Gewichts-Zufalls-Seeds im Mittel über die Testinstanzen den Nächsten Nachbarn, in 0 von 5")
    assert "Multiplikations-Additions-Paare" in TX.ZAEHLREGEL and "Multiplikations-Additions-Paare" in TX.FORMELN
    assert "nur für das volle Netz bei n = 20 aus drei Werten gewählt, sonst nicht abgestimmt" in README and "nur für das volle Netz bei n = 20 aus drei Werten gewählt, sonst nicht abgestimmt" in TX.ASSUMPTIONS_MARKDOWN   # Vormessung: Raster {3e-4, 1e-3, 3e-3}
    assert "gleiche Lernrate 0,001 für alle Varianten (nur für das volle Netz bei n = 20 aus drei Werten gewählt" in Path(ROOT / "app.py").read_text(encoding="utf-8")
    assert "noch nicht ausgelernt" in Path(ROOT / "app.py").read_text(encoding="utf-8")
