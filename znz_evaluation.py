"""Auswertung: Tabellen aus der eingefrorenen Messung, Bewertung eines Modells auf dem Testsatz, das Handbeispiel (REINFORCE-Schritt) und alle Verdikte als reine Funktionen.

Jedes Verdikt gibt `(art, text)` zurück (art: "success", "info", "warning"; die App ruft `getattr(st, art)(text)`). Schwellen sind gesetzt, nicht abgeleitet:
`znz_stats.klasse` (klar ab 0,25 Prozentpunkten mit Intervall ohne 0, gleich unter 0,10 oder mit 0 im Intervall) und mindestens 4 von 5 Seeds."""

import json
from functools import lru_cache
from pathlib import Path

import numpy as np

import znz_constants as C
import znz_cost as K
import znz_exact as E
import znz_gegner as G
import znz_instances as I
import znz_net as N
import znz_stats as S
from znz_rngvec import UStream
from znz_scenario import derive, tour_cost

FROZEN_PFAD = Path(__file__).resolve().parent / "znz_frozen.json"


# ---------------------------------------------------------------------------------------------------------------- Zahlenformate (deutsch)
def de(x: float, stellen: int = 2) -> str:
    """Zahl mit Dezimalkomma."""
    return f"{x:.{stellen}f}".replace(".", ",")


def de_vz(x: float, stellen: int = 2) -> str:
    """Zahl mit Dezimalkomma und Vorzeichen (+ oder -)."""
    return f"{x:+.{stellen}f}".replace(".", ",")


def zahl(n) -> str:
    """Ganzzahl mit Leerzeichen als Tausendertrenner (12 480)."""
    return f"{int(round(n)):,}".replace(",", " ")


# ---------------------------------------------------------------------------------------------------------------- Eingefrorene Messung
@lru_cache(maxsize=2)
def load_frozen(pfad: str = str(FROZEN_PFAD)) -> dict:
    """Die eingefrorene Messung (znz_frozen.json); FileNotFoundError, wenn sie fehlt."""
    return json.loads(Path(pfad).read_text(encoding="utf-8"))


def hat_messung(n: int, frozen: dict | None = None) -> bool:
    """Liegt für n eine Messreihe vor (n = 10 und 20)?"""
    try:
        frozen = frozen or load_frozen()
    except FileNotFoundError:
        return False
    return str(n) in frozen["instanzen"]


def opt_test(frozen: dict, n: int) -> np.ndarray:
    return np.array(frozen["instanzen"][str(n)]["wahrheit_test"])


def opt_val(frozen: dict, n: int) -> np.ndarray:
    return np.array(frozen["instanzen"][str(n)]["wahrheit_val"])


def gegner_gaps(frozen: dict, n: int) -> dict:
    """Lücken je Testinstanz in Prozent: {"zufall", "nn", "nn_2opt"}."""
    opt = opt_test(frozen, n)
    g = frozen["gegner"][str(n)]
    return {k: S.gap(np.array(g[k]["laengen"]), opt) for k in ("zufall", "nn", "nn_2opt")}


def netz_laeufe(frozen: dict, n: int, variante: str, d: int) -> list:
    """Die eingefrorenen Läufe (5 Gewichts-Zufalls-Seeds) einer Variante, nach Zufalls-Seed geordnet."""
    laeufe = [r for r in frozen["netze"] if r["n"] == n and r["variante"] == variante and r["d"] == d]
    return sorted(laeufe, key=lambda r: r["init_seed"])


def lauf_gaps(frozen: dict, lauf: dict, art: str = "greedy") -> np.ndarray:
    """Lücken je Testinstanz in Prozent für einen Lauf (art "greedy" oder "gezogen")."""
    return S.gap(np.array(lauf[f"{art}_laengen"]), opt_test(frozen, lauf["n"]))


def leiter_zahlen(frozen: dict, n: int, variante: str = "voll", d: int = 32) -> dict:
    """Zahlen der Leiter für eine Variante: mittlere Lücken je Seed, Zahl der Seeds unter NN und unter NN + 2-opt (Regel von `znz_stats.unter_gegner`)."""
    gg = gegner_gaps(frozen, n)
    laeufe = netz_laeufe(frozen, n, variante, d)
    gaps = [lauf_gaps(frozen, r) for r in laeufe]
    means = [float(g.mean()) for g in gaps]
    unter_nn = [S.unter_gegner(g, gg["nn"]) for g in gaps]
    unter_2 = [S.unter_gegner(g, gg["nn_2opt"]) for g in gaps]
    return {
        "s": len(laeufe), "m": len(gg["nn"]), "means": means, "mittel": float(np.mean(means)) if means else None, "sd": float(np.std(means, ddof=1)) if len(means) > 1 else None,
        "min": min(means) if means else None, "max": max(means) if means else None, "unter_nn": sum(unter_nn), "unter_2opt": sum(unter_2),
        "unter_mittel": sum(1 for m in means if m < float(gg["nn"].mean())),
        "nn": float(gg["nn"].mean()), "nn_2opt": float(gg["nn_2opt"].mean()), "zufall": float(gg["zufall"].mean()),
        "gezogen_mittel": float(np.mean([lauf_gaps(frozen, r, "gezogen").mean() for r in laeufe])) if laeufe else None,
    }


ABLATION = (("einbettung", 32, "Nur Einbettung"), ("attention", 32, "Nur Attention"), ("vorwaerts", 32, "Nur Vorwärtsnetz"),
            ("voll", 16, "Eine Schicht, d = 16"), ("voll", 32, "Eine Schicht, d = 32"))


def ablation_zeilen(frozen: dict, n: int = 20) -> list:
    """Zeilen der Ablationstabelle (E3) für n: Name, Parameter, Mittel, Streuung, min, max der Seed-Lücken, Seeds unter NN, K, O je Tour."""
    zeilen = []
    for variante, d, name in ABLATION:
        z = leiter_zahlen(frozen, n, variante, d)
        attn, ffn = C.VARIANTE_ATTN_FFN[variante]
        layers = 1 if (attn or ffn) else 0
        zeilen.append({"name": name, "variante": variante, "d": d, "params": N.param_count(d, layers, attn, ffn), "mittel": z["mittel"], "sd": z["sd"], "min": z["min"],
                       "max": z["max"], "unter_nn": z["unter_nn"], "unter_mittel": z["unter_mittel"], "s": z["s"], "k": K.k_konstruktion(n), "o": K.ops_netz_tour(n, d, attn, ffn, layers)})
    return zeilen


def kurve_zahlen(frozen: dict, n: int, variante: str = "voll", d: int = 32) -> dict:
    """Mittlere Validierungslücke der eingefrorenen Läufe gegen Schritte: {"schritte", "mittel", "min", "max"} und die Lücken von NN und NN + 2-opt auf den Validierungsinstanzen."""
    laeufe = netz_laeufe(frozen, n, variante, d)
    schritte = [p[0] for p in laeufe[0]["val_kurve"]]
    mat = np.array([[p[1] for p in r["val_kurve"]] for r in laeufe])
    out = {"schritte": schritte, "mittel": mat.mean(0).tolist(), "min": mat.min(0).tolist(), "max": mat.max(0).tolist(), "batch": laeufe[0]["batch"]}
    out.update(gegner_val_gaps(frozen, n))
    return out


def endpunkt_streuung(frozen: dict, n: int, variante: str = "voll", d: int = 32, letzte: int = 6) -> tuple:
    """(kleinste, größte) Standardabweichung der letzten `letzte` Messpunkte der Validierungslücke je Lauf: die Schwankung des Endpunkts innerhalb eines Laufs."""
    sds = [float(np.std([p[1] for p in r["val_kurve"][-letzte:]], ddof=1)) for r in netz_laeufe(frozen, n, variante, d)]
    return min(sds), max(sds)


def gegner_val_gaps(frozen: dict, n: int) -> dict:
    """Mittlere Lücken von NN und NN + 2-opt auf den Validierungsinstanzen (aus der Messung, sonst live gerechnet)."""
    g = frozen["gegner"][str(n)].get("val")
    if g is None:
        X = val_instanzen(n)
        g = gegner_laengen(X)
    opt = opt_val(frozen, n)
    return {"val_nn": float(S.gap(np.array(g["nn"]), opt).mean()), "val_nn_2opt": float(S.gap(np.array(g["nn_2opt"]), opt).mean())}


@lru_cache(maxsize=4)
def val_instanzen(n: int) -> np.ndarray:
    return I.val_set(n, C.VAL_N[n])


@lru_cache(maxsize=4)
def test_instanzen(n: int) -> np.ndarray:
    return I.test_set(n, C.TEST_N[n])


def gegner_laengen(X: np.ndarray) -> dict:
    """Längen von NN und NN + 2-opt (Start Stadt 0) je Instanz, reines Python."""
    nn_l, zw_l = [], []
    for i in range(X.shape[0]):
        D = I.distance_lists(X[i])
        t, _ = G.nn_tour_k(D, 0)
        nn_l.append(tour_cost(D, t))
        zw_l.append(G.two_opt_k(D, t)[1])
    return {"nn": nn_l, "nn_2opt": zw_l}


# ---------------------------------------------------------------------------------------------------------------- Modell auf dem Testsatz (live)
def modell_laengen(P: dict, n: int, seed: int = 0) -> dict:
    """Greedy-Längen und die Längen je einer gezogenen Tour auf dem Testsatz (n = 10: 300, n = 20: 200 Instanzen)."""
    X = test_instanzen(n)
    starts = np.zeros((X.shape[0], 1), dtype=np.int64)
    greedy = N.tour_lengths(X, N.greedy_tours(P, X, starts))[:, 0]
    us = UStream(derive(C.ZWECK_SAMPLE, n, N.describe(P)["d"], 1000 + seed))
    gezogen = N.tour_lengths(X, N.sample_tours(P, X, 1, us))[:, 0]
    return {"greedy": greedy, "gezogen": gezogen}


def modell_gaps(frozen: dict, P: dict, n: int, seed: int = 0) -> dict:
    """Lücken je Testinstanz des Modells (Greedy und gezogen) gegen die exakten Längen der Messung."""
    L = modell_laengen(P, n, seed)
    opt = opt_test(frozen, n)
    return {"greedy": S.gap(L["greedy"], opt), "gezogen": S.gap(L["gezogen"], opt)}


def leiter_tabelle(frozen: dict, P: dict, n: int, seed: int = 0) -> list:
    """Zeilen der Leiter (E2) für ein Modell: Name, mittlere Lücke, 95-%-Intervall, K, O (None, wo die Einheit nicht gilt)."""
    info = N.describe(P)
    d, attn, ffn, layers = info["d"], info["attn"], info["ffn"], info["layers"]
    gg = gegner_gaps(frozen, n)
    mg = modell_gaps(frozen, P, n, seed)
    k_nn = K.k_konstruktion(n)
    z = frozen["gegner"][str(n)]["nn_2opt"]
    k_2 = k_nn + z["zugauswertungen_mittel"]
    o_net = K.ops_netz_tour(n, d, attn, ffn, layers)

    def zeile(name, gaps, k, o):
        ci = S.bootstrap_ci(gaps)
        return {"name": name, "gap": float(np.mean(gaps)), "lo": ci[0] if ci else None, "hi": ci[1] if ci else None, "k": k, "o": o}

    return [
        zeile("Zufallstour", gg["zufall"], None, None),
        zeile("Nächster Nachbar", gg["nn"], k_nn, K.ops_kandidaten(k_nn)),
        zeile("Netz, Greedy", mg["greedy"], k_nn, o_net),
        zeile("Netz, eine Tour gezogen", mg["gezogen"], k_nn, o_net),
        zeile("Nächster Nachbar + 2-opt", gg["nn_2opt"], k_2, K.ops_kandidaten(k_2)),
    ]


# ---------------------------------------------------------------------------------------------------------------- Instanz (E0, live)
def exakte_tour(x: np.ndarray) -> tuple:
    """(Länge, Tour ab Ort 0) der kürzesten Rundtour einer Instanz x (n, 2), Held-Karp (n = 20: einige Zehntelsekunden, rund 80 MB)."""
    return E.held_karp_tour(I.distance_matrix_np(x))


def instanz_bericht(P: dict | None, x: np.ndarray, einsatz: str = "greedy", ziehung: int = 0, exakt: tuple | None = None) -> dict:
    """Eine Instanz x (n, 2): Tour des Netzes (Greedy oder gezogen; ohne Netz `P=None` entfallen Netztour und Wahrscheinlichkeiten), Nächster Nachbar, exakte Tour
    (`exakt` = (Länge, Tour) aus `exakte_tour`, sonst wird sie gerechnet), Längen, Wahrscheinlichkeiten je Schritt entlang der Netztour."""
    n = x.shape[0]
    D = I.distance_lists(x)
    nn_t, _ = G.nn_tour_k(D, 0)
    opt_l, opt_t = exakt if exakt is not None else exakte_tour(x)
    out = {"nn_tour": nn_t, "nn_laenge": tour_cost(D, nn_t), "opt_tour": list(opt_t), "opt_laenge": float(opt_l)}
    if P is None:
        return out
    X = x[None]
    starts = np.zeros((1, 1), dtype=np.int64)
    if einsatz == "gezogen":
        t = N.sample_tours(P, X, 1, UStream(derive(C.ZWECK_SAMPLE, n, N.describe(P)["d"], 5000 + ziehung)))[0, 0].tolist()
    else:
        t = N.greedy_tours(P, X, starts)[0, 0].tolist()
    ps, us = N.probabilities_along(P, x, t, with_u=True)
    out.update({"tour": t, "laenge": tour_cost(D, t), "wahrscheinlichkeiten": ps, "werte_u": us})
    return out


# ---------------------------------------------------------------------------------------------------------------- Handbeispiel
HAND_TOUR_A = (0, 4, 1, 2, 3)      # Länge 15
HAND_TOUR_B = (0, 1, 3, 2, 4)      # Länge 18
HAND_SCHRITTWEITE = 0.005


def hand_laenge(tour) -> float:
    """Länge einer Tour auf dem Handbeispiel (Rechteck 4 x 3 mit Mitte, ursprüngliche Einheiten)."""
    pts = C.HAND_PUNKTE
    return float(sum(np.hypot(pts[tour[i]][0] - pts[tour[(i + 1) % len(tour)]][0], pts[tour[i]][1] - pts[tour[(i + 1) % len(tour)]][1]) for i in range(len(tour))))


def hand_reinforce() -> dict:
    """Ein REINFORCE-Schritt des Mini-Netzes auf dem Handbeispiel (PLAN-01, Teil 6): zwei Touren A und B, Referenzwert = Mittel, Gewichte w = (L - b) / 2,
    Gradient gegen endliche Differenzen geprüfbar, ein Schritt gegen den Gradienten der Weite 0,005. Rückgabe: Längen, w, Gradienteneinträge, log p vorher und nachher, Verhältnis p(A)/p(B)."""
    P = N.hand_params()
    x = I.hand_instance()
    X = np.stack([x, x])
    tours = np.array([[list(HAND_TOUR_A)], [list(HAND_TOUR_B)]])
    starts = np.zeros((2, 1), dtype=np.int64)
    LA, LB = hand_laenge(HAND_TOUR_A), hand_laenge(HAND_TOUR_B)
    b = (LA + LB) / 2.0
    w = np.array([[(LA - b) / 2.0], [(LB - b) / 2.0]])
    F0, G0 = N.loss_and_grad(P, X, starts, w, tours)

    def logps(Pq):
        H, _ = N.encode(Pq, X, keep=False)
        return N.decode(Pq, H, starts, mode="forced", forced=tours, keep=False)["logp"][:, 0]

    vorher = logps(P)
    Pn = {k: P[k] - HAND_SCHRITTWEITE * G0[k] for k in P}
    nachher = logps(Pn)
    Fn, _ = N.loss_and_grad(Pn, X, starts, w, tours)
    return {
        "LA": LA, "LB": LB, "b": b, "wA": float(w[0, 0]), "wB": float(w[1, 0]), "F_vorher": F0, "F_nachher": Fn,
        "grad_Wkd_00": float(G0["Wkd"][0, 0]), "grad_Wl_11": float(G0["Wc"][4 + 1, 1]), "grad_b0_0": float(G0["b0"][0]),
        "logp_A_vorher": float(vorher[0]), "logp_B_vorher": float(vorher[1]), "logp_A_nachher": float(nachher[0]), "logp_B_nachher": float(nachher[1]),
        "verhaeltnis_vorher": float(np.exp(vorher[0] - vorher[1])), "verhaeltnis_nachher": float(np.exp(nachher[0] - nachher[1])),
    }


# ---------------------------------------------------------------------------------------------------------------- Verdikte
def ehrlichkeit(n: int, d: int, s: int, m: int) -> str:
    """Voraussetzungen einer eingefrorenen Aussage, unter jedem Verdikt der Messung."""
    return (f"Voraussetzungen: Rundtour, erzeugte gleichverteilte Instanzen, n = {n}, Greedy ab Stadt 0, eigene Umsetzung (eine Schicht, ein Kopf, d = {d}), "
            f"{s} Gewichts-Zufalls-Seeds, {m} Testinstanzen, Vergleichsverfahren in einfachster Fassung ohne Nachbarlisten.")


def verdict_instanz(n: int, s: int, laenge: float, opt: float, nn_laenge: float, m: int) -> tuple:
    """E0: eine einzelne Instanz, ohne Urteil über die Reihenfolge (Art info). `s` ist der Zufalls-Seed der Instanz, `m` die Zahl der Instanzen von Experiment 2."""
    g = 100.0 * (laenge - opt) / opt
    gn = 100.0 * (nn_laenge - opt) / opt
    return ("info", f"Auf dieser Instanz ({n} Orte, Zufalls-Seed {s}) baut das Netz eine Tour der Länge {de(laenge, 3)}, {de(g, 1)} % über dem Optimum {de(opt, 3)}; "
                    f"der Nächste Nachbar liegt {de(gn, 1)} % darüber. Eine einzelne Instanz sagt über die Reihenfolge wenig; "
                    + (f"Experiment 2 mittelt über {m} Instanzen." if m > 0 else "für diese Größe gibt es keine Messreihe über viele Instanzen."))


def verdict_lernt(seed: int, schritte: int, touren: int, g_netz: float, g_nn: float, g_2opt: float, cmp_nn: dict, m: int) -> tuple:
    """E1: ein einzelner Lauf (ein Zufalls-Seed) gegen den Nächsten Nachbarn und den Nächsten Nachbarn mit 2-opt. `cmp_nn` aus `znz_stats.compare(netz, nn)`."""
    kopf = f"Dieses Netz (Zufalls-Seed {seed}, {zahl(schritte)} Schritte, {zahl(touren)} Touren) baut mit Greedy im Mittel {de(g_netz)} % über der exakten Lösung; der Nächste Nachbar liegt bei {de(g_nn)} %"
    v2 = g_netz - g_2opt
    zusatz = f" Der Nächste Nachbar mit 2-opt liegt bei {de(g_2opt)} %, also {de(abs(v2))} Prozentpunkte {'unter' if v2 > 0 else 'über'} dem Netz."
    if cmp_nn["klasse"] is None:
        return ("info", f"{kopf}. Ein Intervall braucht mindestens zwei Instanzen (hier {m})." + zusatz)
    v, lo, hi = cmp_nn["v"], cmp_nn["lo"], cmp_nn["hi"]
    iv = f"[Intervall {de_vz(lo)}; {de_vz(hi)}, {m} Instanzen]"
    if cmp_nn["klasse"] == "klar" and v < 0:
        return ("success", f"{kopf}, das sind {de(abs(v))} Prozentpunkte weniger {iv}." + zusatz)
    if cmp_nn["klasse"] == "klar":
        return ("warning", f"{kopf}; das Netz liegt {de(v)} Prozentpunkte über dem Nächsten Nachbarn {iv}." + zusatz)
    wort = "Kein gesicherter Unterschied" if cmp_nn["klasse"] == "gleich" else "Nur ein kleiner Unterschied"
    return ("info", f"{wort} zum Nächsten Nachbarn: {kopf}, Differenz {de_vz(v)} Prozentpunkte {iv}." + zusatz)


def verdict_leiter(a: int, b: int, s: int, n: int, g: float, m: int) -> tuple:
    """E2: Zahl der Gewichts-Zufalls-Seeds unter dem Nächsten Nachbarn (a) und unter dem Nächsten Nachbarn mit 2-opt (b) von s Seeds."""
    if s == 0:
        return ("info", "Für diese Einstellung liegt keine Messreihe mit mehreren Gewichts-Zufalls-Seeds vor.")
    text = (f"In {a} von {s} Gewichts-Zufalls-Seeds liegt das Netz mit Greedy unter dem Nächsten Nachbarn, in {b} von {s} unter dem Nächsten Nachbarn mit 2-opt "
            f"(n = {n}, {m} Instanzen, eingefrorene Messung; verglichen wird die mittlere Lücke über die Testinstanzen, nicht jede einzelne Karte). Mittlere Lücke des Netzes {de(g)} %.")
    if a < C.SEEDS_MIN_UNTER:
        return ("warning", text + f" Unter dem Nächsten Nachbarn liegt das Netz hier nicht in mindestens {C.SEEDS_MIN_UNTER} von {s} Seeds.")
    if b >= 1:
        return ("info", text + f" In {b} Seeds auch unter dem Nächsten Nachbarn mit 2-opt: dort gilt „nicht unter dem Nächsten Nachbarn mit 2-opt“ nicht.")
    return ("success", text)


def verdict_einheit(k_net: int, k_nn: int, o_net: int, o_nn: float, d_pp: float) -> tuple:
    """E2: dieselbe Tour in zwei Einheiten (K und O); d_pp = Vorsprung des Netzes gegen den Nächsten Nachbarn in Prozentpunkten (positiv: Netz besser)."""
    if o_nn <= 0:
        return ("info", f"Eine Tour des Netzes kostet {zahl(k_net)} Kandidatenbewertungen und {zahl(o_net)} grobe Operationen; für den Nächsten Nachbarn liegt keine Zählung vor.")
    f = o_net / o_nn
    kopf = (f"Eine Tour des Netzes kostet {zahl(k_net)} Kandidatenbewertungen, so viele wie eine des Nächsten Nachbarn ({zahl(k_nn)}); in groben Operationen sind es "
            f"{zahl(o_net)} gegen {zahl(o_nn)} (Faktor {de(f, 0)}, Annahme {C.OPS_JE_KANDIDAT} je Kandidatenbewertung; nur als Größenordnung belastbar).")
    if d_pp > 0:
        return ("info", kopf + f" Der Vorsprung von {de(d_pp)} Prozentpunkten gilt bei gleicher Zahl Konstruktionen, nicht bei gleichem Rechenaufwand; das Training kommt hinzu.")
    return ("info", kopf + f" Einen Vorsprung gegen den Nächsten Nachbarn gibt es hier nicht ({de_vz(-d_pp)} Prozentpunkte); das Training kommt zu den Kosten der Tour hinzu.")


def verdict_ablation(zeilen: list) -> tuple:
    """E3: Zahl der Varianten, die in mindestens 4 von s Seeds unter dem Nächsten Nachbarn liegen; Ohne-Schicht-Zeile gegen Mit-Schicht-Zeile (d = 32).
    Der Zusatz zu Nur Attention und Nur Vorwärtsnetz ist eine Funktion der gemessenen Zählung."""
    z = {r["name"]: r for r in zeilen}
    s = max(r["s"] for r in zeilen)
    gut = [r["name"] for r in zeilen if r["unter_nn"] >= C.SEEDS_MIN_UNTER]
    e, v = z["Nur Einbettung"], z["Eine Schicht, d = 32"]
    a, f = z["Nur Attention"], z["Nur Vorwärtsnetz"]
    text = (f"Von {len(zeilen)} Netzvarianten liegen {len(gut)} in mindestens {C.SEEDS_MIN_UNTER} von {s} Seeds unter dem Nächsten Nachbarn ({', '.join(gut) if gut else 'keine'}). "
            f"Ohne Schicht liegt die Greedy-Lücke bei {de(e['mittel'])} % ({e['unter_nn']} von {s} Seeds unter dem Nächsten Nachbarn), mit Schicht bei {de(v['mittel'])} % ({v['unter_nn']} von {s}).")
    ga, gf = a["unter_nn"] >= C.SEEDS_MIN_UNTER, f["unter_nn"] >= C.SEEDS_MIN_UNTER
    if ga and gf:
        text += " Jede der beiden Hälften erreicht allein diese Schwelle."
    elif ga:
        text += " Nur Attention erreicht allein diese Schwelle."
    elif gf:
        text += " Nur das Vorwärtsnetz erreicht allein diese Schwelle."
    else:
        text += " Erst beide Teile zusammen erreichen diese Schwelle."
    ma, mf = a.get("unter_mittel"), f.get("unter_mittel")
    if ma is not None and mf is not None:
        text += (f" Zählt man statt mit Intervall nur danach, ob das Mittel eines Seeds unter dem Mittel des Nächsten Nachbarn liegt, sind es bei Nur Attention {ma} von {s} und bei Nur Vorwärtsnetz {mf} von {s}"
                 + ("; ob eine Hälfte allein die Schwelle erreicht, hängt dann an der Zählregel." if (ma >= C.SEEDS_MIN_UNTER, mf >= C.SEEDS_MIN_UNTER) != (ga, gf) else "."))
    if a["mittel"] > f["mittel"]:
        text += f" Im Mittel der Lücke bleibt Nur Attention ({de(a['mittel'])} %) hinter Nur Vorwärtsnetz ({de(f['mittel'])} %) zurück; das gilt für diese Lernrate und Schrittzahl."
    return ("info", text)


def verdict_kurve(n: int, kurve: dict) -> tuple:
    """E4: erster Messpunkt der mittleren Validierungslücke unter dem Nächsten Nachbarn, Werte bei 1 000 Schritten und am Ende, Abstand zum Nächsten Nachbarn mit 2-opt."""
    st, mt, b = kurve["schritte"], kurve["mittel"], kurve["batch"]
    g_nn, g_2 = kurve["val_nn"], kurve["val_nn_2opt"]
    erste = next((s for s, g in zip(st, mt) if g < g_nn), None)
    mitte = min(st, key=lambda s: abs(s - 1000))
    g_mitte, g_ende = mt[st.index(mitte)], mt[-1]
    s4 = next((s for s, g in zip(st, mt) if g <= g_2), None)
    ende = (f"nach {zahl(mitte)} Schritten ({zahl(mitte * b)} Touren) beträgt sie {de(g_mitte)} %, nach {zahl(st[-1])} Schritten {de(g_ende)} %. "
            f"Der Nächste Nachbar mit 2-opt liegt bei {de(g_2)} %, die Kurve erreicht ihn im gemessenen Bereich "
            + ("nicht." if s4 is None else f"bei {zahl(s4)} Schritten."))
    if erste is None:
        return ("info", f"Bei n = {n} liegt die mittlere Validierungslücke in keinem Messpunkt unter dem Nächsten Nachbarn ({de(g_nn)} %); {ende}")
    return ("info", f"Bei n = {n} liegt die mittlere Validierungslücke im ersten Messpunkt unter dem Nächsten Nachbarn ({de(g_nn)} %) bei {zahl(erste)} Schritten ({zahl(erste * b)} Touren); dazwischen liegende Schritte sind nicht gemessen; {ende}")


def kurve_kosten(kurve: dict) -> dict | None:
    """E4: Kosten je Prozentpunkt zweier Strecken der mittleren Validierungslücke: von Schritt 0 bis zum ersten Messpunkt unter dem Nächsten Nachbarn (erste Strecke)
    und von dort bis zum letzten Messpunkt (zweite Strecke). None, wenn die Kurve nie unter den Nächsten Nachbarn fällt oder die zweite Strecke keine Verbesserung bringt."""
    st, mt, b = kurve["schritte"], kurve["mittel"], kurve["batch"]
    i1 = next((i for i, g in enumerate(mt) if g < kurve["val_nn"]), None)
    if i1 is None or i1 == 0 or i1 == len(st) - 1:
        return None
    pp1, pp2 = mt[0] - mt[i1], mt[i1] - mt[-1]
    if pp1 <= 0 or pp2 <= 0:
        return None
    t1, t2 = (st[i1] - st[0]) * b, (st[-1] - st[i1]) * b
    return {"schritt_1": st[i1], "pp_1": pp1, "touren_1": t1, "pp_2": pp2, "schritt_2": st[-1], "touren_2": t2, "faktor": (t2 / pp2) / (t1 / pp1)}


def verdict_ausblick(a: dict) -> tuple:
    """E5: Textbaustein zum Ausblick n = 50 (Zahlen der Vormessung, nicht neu gerechnet)."""
    x = a["greedy_direkt"] - a["nn_2opt_oropt"]
    return ("info", f"Bei n = {a['n']} liegt das direkt trainierte Netz mit Greedy bei {de(a['greedy_direkt'], 1)} % gegen {de(a['nn'], 1)} % für den Nächsten Nachbarn "
                    f"({a['seeds_unter_nn_direkt']} von {a['seeds']} Seeds darunter), aber {de(x, 1)} Prozentpunkte über dem Nächsten Nachbarn mit 2-opt und Or-opt. "
                    f"Mit Training bei n = 20 und Einsatz bei n = {a['n']} sind es {a['seeds_unter_nn_null_schuss']} von {a['seeds']} Seeds. Gezählt wird nach der Regel der Vormessung (kleinere mittlere Länge und gepaarter Wilcoxon-Test mit p < 0,05), nicht nach dem Bootstrap-Intervall der übrigen Experimente; "
                    "das direkt trainierte Netz lief mit der Lernrate 0,003 (am Rand des geprüften Rasters), das Null-Schuss-Netz mit 0,001. Vormessung, nicht in dieser App neu gerechnet.")
