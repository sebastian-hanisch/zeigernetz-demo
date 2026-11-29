"""Ein Netz baut eine Tour (Zeigernetz) - interaktive Konzept-Demo
Sebastian Hanisch - Operations Research und Machine Learning

Ein von Hand in numpy gebautes Zeigernetz lernt mit REINFORCE (Referenzwert „Mittel“), Rundtouren zu bauen, und wird gegen den Nächsten Nachbarn, den Nächsten Nachbarn mit 2-opt
und die exakte Lösung gemessen. Aufbau nach DEMO-PLAYBOOK §2: Kopf, Einleitung, Erklär-Expander, Primäransicht (eine Tour entsteht), fünf Experimente, Grenzen, Formeln.

Lauffähig mit: streamlit run app.py
"""
# ruff: noqa: E402  (die BLAS-Umgebungsvariablen müssen vor dem ersten Import von numpy stehen)

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")          # vor dem ersten Import von numpy: ein BLAS-Thread (mehr Threads kamen bei den kleinen Matrizen kaum voran)

import numpy as np
import streamlit as st

# ruff: noqa: E402  (die Hilfsimporte stehen absichtlich hinter dem ersten Aufruf von modul_frisch)
import modul_frisch

modul_frisch.aktualisieren(__file__)      # vor den Hilfsimporten: nach einem Update neu laden, bevor einzelne Namen importiert werden

import znz_constants as C
import znz_cost as K
import znz_evaluation as V
import znz_exact as EX
import znz_instances as I
import znz_layout as L
import znz_modelle as M
import znz_net as N
import znz_presets as PR
import znz_stats as S
import znz_texts as TX
import znz_train as T
import znz_visualization as VIS

modul_frisch.aktualisieren(__file__)      # zweiter Aufruf: Stand der eben erst geladenen Hilfsmodule merken

st.set_page_config(page_title="Ein Netz baut eine Tour (Zeigernetz) – Sebastian Hanisch", layout="wide")


# ---------------------------------------------------------------------------------------------------------------- Zwischenspeicher
@st.cache_data(show_spinner=False)
def _frozen():
    try:
        return V.load_frozen()
    except FileNotFoundError:
        return None


@st.cache_data(show_spinner=False)
def _instanz(n, idx):
    """Gezeigte Instanz: bei n = 5 ist Instanz 0 das Handbeispiel, sonst die Instanz der Quelle mit Zufalls-Seed idx."""
    if n == C.N_HAND and idx == 0:
        return I.hand_instance()
    return I.instance_unit("gleich", n, idx)


@st.cache_data(show_spinner=False)
def _exakt(n, idx):
    return V.exakte_tour(_instanz(n, idx))


@st.cache_data(show_spinner=False)
def _leiter(modell_id, n, ziehung_seed, _P):
    return V.leiter_tabelle(_frozen(), _P, n, ziehung_seed)


@st.cache_data(show_spinner=False)
def _modell_laengen(modell_id, n, _P):
    return V.modell_laengen(_P, n, 0)


@st.cache_data(show_spinner=False)
def _modell_gaps(modell_id, n, _P):
    return V.modell_gaps(_frozen(), _P, n, 0)


@st.cache_data(show_spinner=False)
def _val_daten(n):
    return V.val_instanzen(n), V.opt_val(_frozen(), n)


# ---------------------------------------------------------------------------------------------------------------- Kopf, Einleitung, Erklärung
st.html(L.kopf_css(L.dunkles_design()))
with st.container(key="kopf"):
    st.title(TX.TITEL)
st.markdown(TX.INTRO)

# erklaerseite:einfach:start (erzeugt von tools/set_demo_explainer.py (Website-Repo) aus tools/content/explainers/zeigernetz-erklaert.json, nicht von Hand ändern)
with st.expander("💬 In einfachen Worten"):
    st.markdown(
        """
Stellen Sie sich einen Beifahrer vor, der auf der Karte jeweils auf den nächsten Stopp einer Rundtour zeigt. Dazu gibt er jedem Ort, den die Tour noch nicht berührt hat, eine Punktzahl und zeigt auf den höchsten. Das **Zeigernetz** dieser Demo macht genau das, Ort für Ort.

Niemand sagt ihm, welcher Zeigezug gut war. Er erfährt nur, wie lang die fertige Tour wurde. War sie kürzer als der Durchschnitt der Übungstouren, verstärkt er die Neigungen, die ihn so zeigen ließen, sonst schwächt er sie ab. Die Demo fragt, ob das reicht, um mit einfachen Regeln mitzuhalten, und was es kostet.

[Ausführlich und verständlich erklärt, mit Fachteil](https://sebastianhanisch.net/zeigernetz-erklaert.html)
        """
    )
# erklaerseite:einfach:end

with st.expander("So funktioniert ein Zeigernetz", expanded=True):
    st.markdown(TX.SO_FUNKTIONIERT)

with st.expander("Wie hier gezählt wird (K und O)"):
    st.markdown(TX.ZAEHLREGEL)

with st.expander("Benannte Verfahren kurz erklärt"):
    st.markdown(TX.ERKLAERTABELLE)

st.caption("🔗 Die Adresszeile oben spiegelt Ihre aktuelle Konfiguration wider, einfach kopieren, um ein Szenario zu teilen.")

PR.load_permalink_settings()
PR.init_session_state_defaults()

# ---------------------------------------------------------------------------------------------------------------- Seitenleiste
with st.sidebar:
    PR.sidebar_presets()  # Schnellstart oben, das aktive Preset ist hervorgehoben
    st.header("⚙️ Netz und Instanz")
    st.markdown("**Netz**")
    n = st.select_slider("Orte n", options=PR.options("n_select"), key="n_select",
                         help="Größe von Instanz, Training und Test. n = 5 gibt es nur für das Handbeispiel (Instanz 0 ist dann das Rechteck mit Mitte).")
    variante = st.selectbox("Netz", options=PR.options("variante_select"), format_func=C.VARIANTE_ANZEIGE.get, key="variante_select",
                            help="Aufbau des Kodierers: mit Attention und Vorwärtsnetz, nur die Einbettung, nur Attention oder nur das Vorwärtsnetz.")
    d = st.select_slider("Breite d", options=PR.options("d_select"), key="d_select",
                         help="Breite der Stadtvektoren: 32 (12 480 Parameter mit Schicht) oder 16 (3 168). d = 2 gibt es nur für das Mini-Netz des Handbeispiels.")
    st.markdown("**Modell**")
    quelle = st.radio("Modell", options=PR.options("quelle_select"), format_func=C.QUELLE_ANZEIGE.get, key="quelle_select",
                      help="Vorgerechnet: Gewichts-Zufalls-Seed 0, volle Schrittzahl der Messung (nur für sechs Kombinationen und das Handbeispiel). Hier trainieren: Training in der App, Batch 120 und Lernrate 0,001 sind fest.")
    trainiert_ok = quelle == "trainieren"
    schritte = st.select_slider("Schritte (nur bei „Hier trainieren“)", options=PR.options("schritte_select"), key="schritte_select", disabled=not trainiert_ok,
                                help="Trainingsschritte zu je 120 Touren; höchstens 1 500, danach bricht ein Zeitwächter nach 100 Sekunden ab.")
    init_seed = st.number_input("Gewichts-Zufalls-Seed (nur bei „Hier trainieren“)", *PR.bounds("init_seed_input"), key="init_seed_input", step=1, disabled=not trainiert_ok,
                                help="Koppelt Anfangsgewichte und Trainingsinstanzen.")
    st.markdown("**Instanz und Einsatz**")
    instanz = st.number_input("Instanz (Zufalls-Seed der gezeigten Instanz)", *PR.bounds("instanz_input"), key="instanz_input", step=1,
                              help="Welche Instanz Experiment 0 zeigt (Zufalls-Seed 0 bis 29).")
    st.button("🎲 Neue Instanz", width="stretch", on_click=PR.randomize_instance)
    einsatz = st.selectbox("Einsatz", options=PR.options("einsatz_select"), format_func=C.EINSATZ_ANZEIGE.get, key="einsatz_select",
                           help="Wie Experiment 0 die Tour baut: die wahrscheinlichste Stadt je Schritt oder eine Zufallsziehung.")
    ziehung = st.number_input("Zufalls-Seed der Ziehung (nur bei „Gezogen“)", *PR.bounds("ziehung_input"), key="ziehung_input", step=1, disabled=einsatz != "gezogen",
                              help="Strom der Zufallsziehung in Experiment 0.")

n, d, schritte, init_seed, instanz, ziehung = int(n), int(d), int(schritte), int(init_seed), int(instanz), int(ziehung)
PR.sync_query_params({"n_select": n, "variante_select": variante, "d_select": d, "quelle_select": quelle, "schritte_select": schritte, "init_seed_input": init_seed,
                      "instanz_input": instanz, "einsatz_select": einsatz, "ziehung_input": ziehung})

frozen = _frozen()
messreihe = frozen is not None and V.hat_messung(n, frozen)
aufbau = M.aufbau(variante)
modelle = st.session_state.setdefault("modelle", {})
modell_key = (n, variante, d, schritte, init_seed)

# ---------------------------------------------------------------------------------------------------------------- Modell bestimmen
P, modell_info = None, None
if quelle == "vorgerechnet":
    try:
        geladen = M.lade_vorgerechnet(n, variante, d)
    except ValueError as fehler:
        st.error(f"Das vorgerechnete Modell ist unbrauchbar: {fehler}")
        geladen = None
    if geladen is not None:
        P, meta = geladen
        hand = M.ist_hand(n, variante, d)
        modell_info = {"art": "hand" if hand else "vorgerechnet", "schritte": int(meta.get("steps", 0)), "touren": int(meta.get("steps", 0)) * C.BATCH,
                       "seed": int(meta.get("init_seed", 0)), "id": f"vor_{n}_{variante}_{d}"}
else:
    eintrag = modelle.get(modell_key)
    if eintrag is not None:
        P = eintrag["P"]
        modell_info = {"art": "trainiert", "schritte": eintrag["counts"]["schritte"], "touren": eintrag["counts"]["touren"], "seed": init_seed,
                       "id": f"tr_{'_'.join(map(str, modell_key))}_{eintrag['counts']['schritte']}"}

# ---------------------------------------------------------------------------------------------------------------- E0: eine Tour entsteht
st.markdown(f"## 🧭 {TX.KERNFRAGEN[0]}")
x = _instanz(n, instanz)
if P is None:
    if quelle == "vorgerechnet":
        st.info("Für diese Kombination aus Orten, Netz und Breite gibt es kein vorgerechnetes Modell. Wähle „Hier trainieren“ und klicke bei Experiment 1 auf den Trainieren-Knopf.")
    else:
        st.info("Für diese Einstellung ist noch kein Modell trainiert. Der Trainieren-Knopf steht bei Experiment 1; bis dahin zeigt die Karte nur den Nächsten Nachbarn und das Optimum.")
bericht = V.instanz_bericht(P, x, einsatz, ziehung, _exakt(n, instanz))
if P is not None:
    tour = bericht["tour"]
    schritt = st.slider("Schritt (Entscheidung t)", 1, n - 1, 1, key=f"e0_schritt_{n}",
                        help="Nach t − 1 Entscheidungen zeigt das Netz vom aktuellen Ort auf die freien Orte; gewählt wird der markierte.")
    zeige_nn = st.toggle("Nächsten Nachbarn zeigen", key="e0_nn")
    zeige_opt = st.toggle("Optimum zeigen", key="e0_opt")
    c_karte, c_rechts = st.columns([3, 2])
    p_t = bericht["wahrscheinlichkeiten"][schritt - 1]
    u_t = bericht["werte_u"][schritt - 1]
    with c_karte:
        st.plotly_chart(VIS.karte(x, tour, schritt, p_t, bericht["nn_tour"] if zeige_nn else None, bericht["opt_tour"] if zeige_opt else None),
                        width="stretch", key=f"e0_karte_{n}_{schritt}_{zeige_nn}_{zeige_opt}")
    with c_rechts:
        besucht = set(tour[:schritt])
        st.plotly_chart(VIS.wahrscheinlichkeiten_balken(p_t, besucht, tour[schritt]), width="stretch", key=f"e0_balken_{n}_{schritt}")
        zeilen = ["| Ort | Wert u | Wahrscheinlichkeit |", "|---|---|---|"]
        for j in range(n):
            if j not in besucht:
                zeilen.append(f"| {j}{' (gewählt)' if j == tour[schritt] else ''} | {V.de(u_t[j], 3)} | {V.de(100 * p_t[j], 1)} % |")
        st.markdown("\n".join(zeilen))
        st.caption(f"Entscheidung {schritt} von {n - 1}: vom Ort {tour[schritt - 1]} aus. Besuchte Orte sind maskiert (Wahrscheinlichkeit 0).")
    kl, kn, ko = st.columns(3)
    kl.metric("Länge der Netztour", V.de(bericht["laenge"], 3), delta=f"{V.de_vz(bericht['laenge'] - bericht['opt_laenge'], 3)} gegen das Optimum", delta_color="inverse")
    kn.metric("Länge Nächster Nachbar", V.de(bericht["nn_laenge"], 3), delta=f"{V.de_vz(bericht['nn_laenge'] - bericht['opt_laenge'], 3)} gegen das Optimum", delta_color="inverse")
    ko.metric("Optimum (Held-Karp)", V.de(bericht["opt_laenge"], 3), delta="Referenz", delta_color="off")
    art, text = V.verdict_instanz(n, instanz, bericht["laenge"], bericht["opt_laenge"], bericht["nn_laenge"], len(V.test_instanzen(n)) if messreihe else 0)
    getattr(st, art)(text)
    if modell_info["art"] == "hand":
        st.markdown("**Handbeispiel (Mini-Netz, d = 2, ohne Schicht, 22 Parameter, ungelernt).** Fünf Orte im Rechteck 4 × 3 mit Mitte (0 = links unten, 1 = rechts unten, 2 = rechts oben, 3 = links oben, 4 = Mitte).")
        ps1 = N.probabilities_along(P, x, [0, 4, 1, 2, 3])[0]
        st.markdown("| Schritt 1 von Ort 0 aus | Ort 1 | Ort 2 | Ort 3 | Ort 4 |\n|---|---|---|---|---|\n"
                    f"| Wahrscheinlichkeit | {V.de(ps1[1], 4)} | {V.de(ps1[2], 4)} | {V.de(ps1[3], 4)} | {V.de(ps1[4], 4)} |")
        st.caption("Die Zahlen stimmen mit der Handrechnung überein (tests/test_net.py). Das Netz ist ungelernt: die Greedy-Tour ist länger als das Optimum. "
                   "Längen in den Einheiten der Eingabe des Netzes (Rechteck durch 4 geteilt): 4,000 entspricht 16 und 3,750 entspricht 15 in den Einheiten des Handbeispiels.")
else:
    c_karte, c_rechts = st.columns([3, 2])
    with c_karte:
        grundtour = bericht["opt_tour"]
        st.plotly_chart(VIS.karte(x, grundtour, 1, None, bericht["nn_tour"], bericht["opt_tour"]), width="stretch", key=f"e0_karte_leer_{n}_{instanz}")
    with c_rechts:
        st.metric("Länge Nächster Nachbar", V.de(bericht["nn_laenge"], 3))
        st.metric("Optimum (Held-Karp)", V.de(bericht["opt_laenge"], 3))
        st.caption("Ohne Modell zeigt die Karte nur den Nächsten Nachbarn (rot gestrichelt) und das Optimum (blau gestrichelt).")

st.markdown("---")

# ---------------------------------------------------------------------------------------------------------------- E1: Lernt das Netz?
st.subheader(f"🔬 {TX.KERNFRAGEN[1]}")
frozen_n = frozen is not None and messreihe
if modell_info is not None and modell_info["art"] == "hand":
    r = V.hand_reinforce()
    st.markdown(f"**Ein REINFORCE-Schritt am Handbeispiel.** Zwei Touren auf derselben Instanz: A = 0, 4, 1, 2, 3 (Länge {V.de(r['LA'], 0)}) und B = 0, 1, 3, 2, 4 (Länge {V.de(r['LB'], 0)}). "
                f"Referenzwert ist das Mittel {V.de(r['b'], 1)}; die Gewichte w = (L − b)/2 sind {V.de(r['wA'], 2)} für A und {V.de_vz(r['wB'], 2)} für B.")
    st.markdown("| Größe | Wert |\n|---|---|\n"
                f"| Gradient nach Wkd[0][0] | {V.de(r['grad_Wkd_00'], 6)} |\n| Gradient nach Wl[1][1] | {V.de(r['grad_Wl_11'], 6)} |\n| Gradient nach b0[0] | {V.de(r['grad_b0_0'], 6)} |\n"
                f"| log p(A) vorher, nachher | {V.de(r['logp_A_vorher'], 5)}, {V.de(r['logp_A_nachher'], 5)} |\n| log p(B) vorher, nachher | {V.de(r['logp_B_vorher'], 5)}, {V.de(r['logp_B_nachher'], 5)} |\n"
                f"| Verhältnis p(A) zu p(B) vorher, nachher | {V.de(r['verhaeltnis_vorher'], 2)}, {V.de(r['verhaeltnis_nachher'], 2)} |")
    st.info("Ein Schritt gegen den Gradienten (Schrittweite 0,005) senkt den Verlust und verschiebt das Verhältnis von p(A) zu p(B). Garantiert ist nur dieses Verhältnis: beide Touren verlieren dabei Wahrscheinlichkeit, weil andere Touren gewinnen.")
    st.caption("Für das Mini-Netz gibt es keine Messreihe; die Experimente 2 bis 5 zeigen die Messung der größeren Netze.")
elif quelle == "trainieren":
    touren_plan = K.training_touren(schritte)
    st.caption(f"Training: {C.BATCH} frische Instanzen je Schritt mit je einer gezogenen Tour, Lernrate {V.de(C.LERNRATE, 3)} (fest). Aufwand dieses Laufs: {V.zahl(schritte)} Schritte × {C.BATCH} Touren = "
               f"{V.zahl(touren_plan)} Touren, {V.zahl(K.training_entscheidungen(schritte, n))} Entscheidungen. Nach {int(C.ZEITWAECHTER_SEKUNDEN)} Sekunden bricht ein Zeitwächter ab, das Zwischenmodell bleibt nutzbar.")
    if st.button(f"🏋️ Trainieren ({V.zahl(schritte)} Schritte × {C.BATCH} Touren = {V.zahl(touren_plan)} Touren)", key="trainieren_knopf"):
        val = _val_daten(n) if frozen_n else None
        balken = st.progress(0.0, text="Initialisierung der Gewichte")

        def _fortschritt(s, gesamt, t):
            balken.progress(s / gesamt, text=f"Schritt {V.zahl(s)} von {V.zahl(gesamt)}, {V.zahl(t)} Touren")

        with st.spinner(f"Training: {V.zahl(schritte)} Schritte, {V.zahl(touren_plan)} Touren ({n} Orte, Breite {d})"):
            P_neu, hist, counts = T.train(n, schritte, d=d, layers=aufbau["layers"], attn=aufbau["attn"], ffn=aufbau["ffn"], init_seed=init_seed, data_seed=init_seed,
                                          val=val, eval_every=C.EVAL_ALLE, progress=_fortschritt, max_seconds=C.ZEITWAECHTER_SEKUNDEN)
        modelle.clear()                      # nur das jüngste Modell bleibt im Speicher
        modelle[modell_key] = {"P": P_neu, "history": hist, "counts": counts}
        st.rerun()
    eintrag = modelle.get(modell_key)
    if eintrag is not None:
        counts, hist = eintrag["counts"], eintrag["history"]
        if counts["abgebrochen"]:
            st.warning(f"Nach {V.zahl(counts['schritte'])} von {V.zahl(schritte)} Schritten abgebrochen (Zeitwächter {int(C.ZEITWAECHTER_SEKUNDEN)} Sekunden); das Zwischenmodell wird gezeigt.")
        st.caption(f"Dieser Lauf: {V.zahl(counts['schritte'])} Schritte, {V.zahl(counts['touren'])} Touren, {V.zahl(counts['entscheidungen'])} Entscheidungen, {V.de(counts['sekunden'], 1)} Sekunden "
                   "(Zeit ist keine Aussage über das Verfahren).")
        if frozen_n and hist:
            kz = V.kurve_zahlen(frozen, n, "voll", 32) if V.netz_laeufe(frozen, n, "voll", 32) else None
            vg = V.gegner_val_gaps(frozen, n)
            st.plotly_chart(VIS.lernkurve(hist, vg["val_nn"], vg["val_nn_2opt"], band=kz if (kz and variante == "voll" and d == 32) else None), width="stretch", key="e1_kurve")
            st.caption(f"Validierungslücke auf {C.VAL_N[n]} Instanzen, Messpunkt alle {C.EVAL_ALLE} Schritte; vor dem Training (Schritt 0) {V.de(hist[0]['val_gap'], 1)} % (außerhalb des Bildes); "
                       f"Endwert (Mittel der letzten drei Messpunkte): {V.de(T.end_gap(hist) or 0.0)} %. Der Endpunkt schwankt von Lauf zu Lauf.")
        elif not frozen_n:
            st.caption("Für diese Größe gibt es keine Validierungsmenge und keine exakten Längen, darum keine Lernkurve und keinen Vergleich.")
elif modell_info is not None and frozen_n:
    laeufe = V.netz_laeufe(frozen, n, variante, d)
    if laeufe:
        st.caption("Vorgerechnetes Modell (Gewichts-Zufalls-Seed 0). Die Lernkurve unten gehört zu diesem Lauf; selbst trainieren geht mit „Hier trainieren“ in der Seitenleiste.")
        kz = V.kurve_zahlen(frozen, n, variante, d)
        kurve0 = [{"step": s, "val_gap": g} for s, g in laeufe[0]["val_kurve"]]
        st.plotly_chart(VIS.lernkurve(kurve0, kz["val_nn"], kz["val_nn_2opt"], band=kz), width="stretch", key="e1_kurve_vor")
        st.caption(f"Validierungslücke auf {C.VAL_N[n]} Instanzen, Messpunkt alle {C.EVAL_ALLE_FROZEN} Schritte; vor dem Training (Schritt 0) {V.de(kurve0[0]['val_gap'], 1)} % (außerhalb des Bildes).")
else:
    st.info("Für diese Kombination gibt es weder ein vorgerechnetes Modell noch eine Lernkurve. Wähle „Hier trainieren“ und starte das Training.")

if P is not None and frozen_n and modell_info["art"] != "hand":
    gg = V.gegner_gaps(frozen, n)
    mg = _modell_gaps(modell_info["id"], n, P)
    vergleich = S.compare(mg["greedy"], gg["nn"])
    art, text = V.verdict_lernt(modell_info["seed"], modell_info["schritte"], modell_info["touren"], float(mg["greedy"].mean()), float(gg["nn"].mean()), float(gg["nn_2opt"].mean()),
                                vergleich, len(gg["nn"]))
    getattr(st, art)(text)
    st.caption("Ein Lauf hat einen Zufalls-Seed: die Aussage über mehrere Seeds steht bei Experiment 2.")

st.markdown("---")

# ---------------------------------------------------------------------------------------------------------------- E2: Wo steht das Netz?
st.subheader(f"🔬 {TX.KERNFRAGEN[2]}")
if P is None or not frozen_n or (modell_info and modell_info["art"] == "hand"):
    st.info("Für diese Einstellung gibt es kein Modell oder keine Messreihe (die Testmengen gibt es für n = 10 und n = 20). Wähle ein Preset mit 10 oder 20 Orten.")
else:
    mitzaehlen = st.toggle("Training mitzählen", value=True, key="e2_training")
    zeilen = _leiter(modell_info["id"], n, 0, P)
    st.markdown("| Verfahren | Lücke zur exakten Länge (Mittel, 95-%-Intervall) | K (Kandidatenbewertungen je Tour) | O (grobe Operationen je Tour) |\n|---|---|---|---|\n" + "\n".join(
        f"| {z['name']} | {V.de(z['gap'])} % ({V.de(z['lo'])} bis {V.de(z['hi'])}) | {V.zahl(z['k']) if z['k'] is not None else '-'} | {V.zahl(z['o']) if z['o'] is not None else '-'} |" for z in zeilen)
        + f"\n| Exakt (Held-Karp) | 0 | andere Einheit: {V.zahl(EX.dp_uebergaenge(n))} Übergänge der Teilmengen-DP, nur zur Einordnung | - |")
    st.caption(f"Testsatz: {len(V.test_instanzen(n))} Instanzen mit {n} Orten, Mittel der Lücken je Instanz. K begünstigt das Netz (ein Zeigerwert ist teurer als ein Vergleich), O benachteiligt es "
               f"(O zählt Multiplikations-Additions-Paare der Matrixprodukte des Netzes, Annahme {C.OPS_JE_KANDIDAT} Operationen je Kandidatenbewertung der klassischen Verfahren; Faktoren nur als Größenordnung). Beim Zufallsverfahren zählen wir nicht.")
    if mitzaehlen:
        st.markdown(f"**Training (dritter Posten):** {V.zahl(modell_info['touren'])} Touren, {V.zahl(modell_info['touren'] * (n - 1))} Entscheidungen "
                    f"({V.zahl(modell_info['schritte'])} Schritte × {C.BATCH} Touren).")
    z_net, z_nn = zeilen[2], zeilen[1]
    art, text = V.verdict_einheit(z_net["k"], z_nn["k"], z_net["o"], z_nn["o"], z_nn["gap"] - z_net["gap"])
    getattr(st, art)(text)
    st.plotly_chart(VIS.leiter_balken(zeilen), width="stretch", key="e2_leiter")
    st.plotly_chart(VIS.streudiagramm(_modell_laengen(modell_info["id"], n, P)["greedy"], np.array(frozen["gegner"][str(n)]["nn"]["laengen"])), width="stretch", key="e2_streu")
    st.caption("Je Punkt eine Testinstanz; unter der Diagonalen ist die Tour des Netzes kürzer als die des Nächsten Nachbarn.")
    laeufe = V.netz_laeufe(frozen, n, variante, d)
    if laeufe:
        lz = V.leiter_zahlen(frozen, n, variante, d)
        st.markdown(f"**Eingefrorene Messung: {lz['s']} Gewichts-Zufalls-Seeds** (Variante {C.VARIANTE_ANZEIGE[variante]}, d = {d}, {V.zahl(laeufe[0]['schritte'])} Schritte = {V.zahl(laeufe[0]['touren'])} Touren je Lauf)")
        st.markdown("| Gewichts-Zufalls-Seed | " + " | ".join(str(r["init_seed"]) for r in laeufe) + " |\n|---|" + "---|" * len(laeufe) + "\n| Greedy-Lücke in % | " + " | ".join(V.de(m) for m in lz["means"]) + " |")
        art, text = V.verdict_leiter(lz["unter_nn"], lz["unter_2opt"], lz["s"], n, lz["mittel"], lz["m"])
        getattr(st, art)(text)
        st.caption(V.ehrlichkeit(n, d, lz["s"], lz["m"]))
        st.caption(f"Eine gezogene Tour statt Greedy: Mittel der {lz['s']} Seeds {V.de(lz['gezogen_mittel'])} % (in dieser Messung ist die Zufallsziehung schlechter als die wahrscheinlichste Tour; Mehrfachziehen gehört zu `rechnen-beim-einsatz-demo`).")
    else:
        st.info("Für diese Netzvariante gibt es keine eingefrorene Messung über mehrere Seeds.")

st.markdown("---")

# ---------------------------------------------------------------------------------------------------------------- E3: Ablation
st.subheader(f"🔬 {TX.KERNFRAGEN[3]}")
if frozen is None or not V.hat_messung(20, frozen):
    st.info("Die eingefrorene Messung fehlt.")
else:
    st.markdown("Gemessen bei n = 20, eingefroren. Was vom Kodierer übrig bleibt:")
    st.markdown("| Variante | Einbettung | Attention | Vorwärtsnetz |\n|---|---|---|---|\n| Nur Einbettung | ja | nein | nein |\n| Nur Attention | ja | ja | nein |\n| Nur Vorwärtsnetz | ja | nein | ja |\n| Eine Schicht | ja | ja | ja |")
    zeilen = V.ablation_zeilen(frozen, 20)
    k = zeilen[0]["s"]
    st.markdown("| Variante | Parameter | Greedy-Lücke (Mittel, SD, min bis max) | Seeds unter dem Nächsten Nachbarn (Intervall ohne 0) | Seeds mit Mittel unter dem Mittel des Nächsten Nachbarn | K je Tour | O je Tour |\n|---|---|---|---|---|---|---|\n" + "\n".join(
        f"| {z['name']} | {V.zahl(z['params'])} | {V.de(z['mittel'])} % ({V.de(z['sd'])}; {V.de(z['min'])} bis {V.de(z['max'])}) | {z['unter_nn']} von {z['s']} | {z['unter_mittel']} von {z['s']} | {V.zahl(z['k'])} | {V.zahl(z['o'])} |" for z in zeilen))
    art, text = V.verdict_ablation(zeilen)
    getattr(st, art)(text)
    gz = V.leiter_zahlen(frozen, 20, "voll", 32)
    st.caption(f"{k} Gewichts-Zufalls-Seeds, 8 000 Schritte je Lauf, n = 20, gleiche Lernrate 0,001 für alle Varianten (nur für das volle Netz bei n = 20 aus drei Werten gewählt, für die anderen Varianten nicht nachgestellt): die Aussage gilt für dieses Aufwandsniveau, nicht für „Attention ist nötig“ im Allgemeinen. "
               + V.ehrlichkeit(20, 32, k, gz["m"]))
    if modell_info is not None and modell_info["art"] == "trainiert" and n == 20:
        gm = _modell_gaps(modell_info["id"], 20, P)
        st.markdown(f"**Dein Modell** ({C.VARIANTE_ANZEIGE[variante]}, d = {d}, Zufalls-Seed {init_seed}, {V.zahl(modell_info['schritte'])} Schritte): Greedy-Lücke {V.de(float(gm['greedy'].mean()))} % auf dem Testsatz (ein Lauf).")

st.markdown("---")

# ---------------------------------------------------------------------------------------------------------------- E4: Wie viel Training reicht?
st.subheader(f"🔬 {TX.KERNFRAGEN[4]}")
n_kurve = n if n in (10, 20) else 20
if frozen is None or not V.netz_laeufe(frozen, n_kurve, "voll", 32):
    st.info("Die eingefrorene Messung fehlt.")
else:
    kurve = V.kurve_zahlen(frozen, n_kurve, "voll", 32)
    if n not in (10, 20):
        st.caption("Für n = 5 gibt es keine Messung; gezeigt wird n = 20.")
    cursor = st.select_slider("Trainingsschritte (Cursor)", options=kurve["schritte"], value=kurve["schritte"][-1], key=f"e4_cursor_{n_kurve}")
    live = modelle.get(modell_key)["history"] if (modell_key in modelle and n == n_kurve and variante == "voll" and d == 32) else None
    st.plotly_chart(VIS.kurve_frozen(kurve, cursor, live), width="stretch", key=f"e4_kurve_{n_kurve}")
    i = kurve["schritte"].index(cursor)
    st.markdown("| Schritte | Touren | Entscheidungen | mittlere Validierungslücke | min bis max |\n|---|---|---|---|---|\n"
                f"| {V.zahl(cursor)} | {V.zahl(cursor * kurve['batch'])} | {V.zahl(K.training_entscheidungen(cursor, n_kurve))} | {V.de(kurve['mittel'][i])} % | {V.de(kurve['min'][i])} bis {V.de(kurve['max'][i])} % |")
    art, text = V.verdict_kurve(n_kurve, kurve)
    getattr(st, art)(text)
    sd_lo, sd_hi = V.endpunkt_streuung(frozen, n_kurve)
    kk = V.kurve_kosten(kurve)
    if kk is not None:
        st.markdown(f"Die erste Strecke (bis Schritt {V.zahl(kk['schritt_1'])}, {V.zahl(kk['touren_1'])} Touren) senkt die mittlere Lücke um {V.de(kk['pp_1'])} Prozentpunkte, die zweite (bis Schritt {V.zahl(kk['schritt_2'])}, "
                    f"{V.zahl(kk['touren_2'])} Touren) um {V.de(kk['pp_2'])}: ein Prozentpunkt kostet dort in diesem Rechenbeispiel rund {V.de(kk['faktor'], 0)}-mal so viele Touren. "
                    + ("Die Zahl hängt an zwei einzelnen Messpunkten; mit einem anderen Endpunkt der schwankenden Kurve (etwa Schritt 6 500 oder 7 000) ergeben sich bei n = 20 rund 440 bis 750, also einige Hundert." if n_kurve == 20
                       else "Die Zahl hängt an zwei einzelnen Messpunkten der schwankenden Kurve."))
    st.caption(f"Mittel über 5 Gewichts-Zufalls-Seeds auf 100 Validierungsinstanzen; vor dem Training (Schritt 0) {V.de(kurve['mittel'][0], 1)} % (außerhalb des Bildes). Die Spanne min bis max ist Streuung zwischen Seeds, nicht Rauschen der Zeichnung. "
               f"Innerhalb eines Laufs streuen die letzten sechs Messpunkte um {V.de(sd_lo)} bis {V.de(sd_hi)} Prozentpunkte (Standardabweichung je Lauf).")

st.markdown("---")

# ---------------------------------------------------------------------------------------------------------------- E5: Ausblick n = 50
st.subheader(f"🔬 {TX.KERNFRAGEN[5]}")
if frozen is None:
    st.info("Die eingefrorene Messung fehlt.")
else:
    a = frozen["ausblick_n50"]
    st.markdown(f"**{a['quelle']}.**")
    st.markdown("| Verfahren (n = 50) | mittlere Lücke zur Referenz |\n|---|---|\n"
                f"| Netz Greedy, direkt trainiert ({V.zahl(a['schritte'])} Schritte, {V.zahl(a['touren'])} Touren) | {V.de(a['greedy_direkt'])} % (SD {V.de(a['greedy_direkt_sd'])}) |\n"
                f"| Netz Greedy, Training bei n = 20, Einsatz bei n = 50 (Null-Schuss) | {V.de(a['greedy_null_schuss'])} % (SD {V.de(a['greedy_null_schuss_sd'])}) |\n"
                f"| Nächster Nachbar | {V.de(a['nn'])} % |\n| Nächster Nachbar + 2-opt | {V.de(a['nn_2opt'])} % |\n| Nächster Nachbar + 2-opt + Or-opt | {V.de(a['nn_2opt_oropt'])} % |")
    st.caption(f"Referenz: auf {a['referenz_bewiesen']} von {a['referenz_instanzen']} Instanzen als optimal bewiesen (CP-SAT), sonst beste bekannte Länge; Lücken sind dort Untergrenzen. "
               f"{a['instanzen']} Instanzen, {a['seeds']} Gewichts-Zufalls-Seeds. Ein einzelner Lauf mit 12 000 Schritten kam auf {V.de(a['lauf_12000_schritte'])} % gegen {V.de(a['lauf_4000_schritte_gleicher_seed'])} % bei 4 000 Schritten desselben Seeds: bei diesem einen Seed war das Training nach 4 000 Schritten noch nicht ausgelernt.")
    art, text = V.verdict_ausblick(a)
    getattr(st, art)(text)

st.markdown("---")

# ---------------------------------------------------------------------------------------------------------------- Grenzen und Formeln
st.subheader("🚧 Wo die Annahmen enden")
st.markdown(TX.ASSUMPTIONS_MARKDOWN)

st.markdown("---")

with st.expander("📐 Mathematische Formulierung"):
    # erklaerseite:lesehilfe:start (erzeugt von tools/set_demo_explainer.py (Website-Repo) aus tools/content/explainers/zeigernetz-erklaert.json, nicht von Hand ändern)
    st.markdown(
        r"""
**Lesehilfe.** Gegeben sind $n$ Orte im Einheitsquadrat; gesucht ist eine kurze geschlossene Tour. Ein Netz mit Gewichten $\theta$ baut die Tour Ort für Ort; die Gewichte werden so verschoben, dass kürzere Touren wahrscheinlicher werden. Der Block gibt Kodierer, Dekodierer, Einsatz, Training und Zählregel an; was nicht darin steht, nennt die Zeile „Nicht in der Formel“.

| Symbol | Bedeutung |
|---|---|
| $n$, $x_i \in [0,1]^2$ | Zahl der Orte, Koordinaten im Einheitsquadrat (Zeilenvektoren) |
| $\pi = (\pi_0, \dots, \pi_{n-1})$ | Tour (Permutation), $\pi_0 = 0$ fest, Indizes zyklisch |
| $L(\pi)$ | Tourlänge, Summe der Abstände $\lVert x_{\pi_k} - x_{\pi_{k+1}} \rVert_2$ |
| $d$, $H$ | Breite (16 oder 32), Matrix der Stadtvektoren ($n \times d$) |
| $W_0$, $b_0$ | Einbettung: Zeile $i$ ist $h_i = x_i W_0 + b_0$ |
| $W_q$, $W_k$, $W_v$, $W_o$ | Attention (nur in der Variante mit Attention) |
| $W_1$, $b_1$, $W_2$, $b_2$ | Vorwärtsnetz (nur in der Variante mit Vorwärtsnetz) |
| $W_g$, $W_f$, $W_l$, $W_D$ | Kontext des Dekodierers (die drei ersten zusammen $W_c$, $3d \times d$) und Schlüsselmatrix |
| $c_t$, $k_j$, $s_{tj}$, $u_{tj}$ | Kontext in Schritt $t$, Schlüssel des Ortes $j$, Wert, begrenzter Wert |
| $C = 10$ | Begrenzung der Werte |
| $M_t = \{\pi_0, \dots, \pi_{t-1}\}$ | Maske: bereits besuchte Orte |
| $p_t(j)$ | Wahrscheinlichkeit, in Schritt $t$ zu Ort $j$ zu gehen |
| $\theta$, $B$, $\bar b$ | alle Gewichte, Batchgröße (120), Referenzwert (Mittel der Tourlängen des Schritts) |

[Schritt für Schritt erklärt, mit Herleitung und Literatur](https://sebastianhanisch.net/zeigernetz-erklaert.html#fachleute)
        """
    )
    # erklaerseite:lesehilfe:end
    st.markdown(TX.FORMELN)

st.markdown("---")
st.caption(
    "Diese Demo ist Teil des Portfolios von [Sebastian Hanisch](https://sebastianhanisch.net) – "
    "Operations Research und Machine Learning ([Über mich](https://sebastianhanisch.net/ueber-mich.html)). "
    "Mehr zur Reihe: [Neuronale kombinatorische Optimierung](https://sebastianhanisch.net/konzepte-neuronale-kombinatorische-optimierung.html)."
)
