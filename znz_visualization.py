"""Plotly-Figuren: Karte mit den Zeigerkanten, Wahrscheinlichkeitsbalken, Lernkurven, Leiter und Streudiagramm. Alle Achsen fest (fixedrange)."""

import numpy as np
import plotly.graph_objects as go

import znz_constants as C

_RGB_NETZ = "47,107,101"


def _fest(fig, hoehe: int, x_titel: str | None = None, y_titel: str | None = None):
    """Feste Achsen, Legende über dem Bild. Der Titel der x-Achse steht als Annotation unter dem Bild: ein Achsentitel an der x-Achse erzeugte beim ersten Zeichnen im Browser Konsolenmeldungen
    („<text> attribute y: Expected length, -Infinity“, Plotly, Titel der x-Achse bei fester Höhe); die Annotation mit Papierkoordinaten tut das nicht (gemessen in `basislinie-lernen-demo`)."""
    fig.update_xaxes(fixedrange=True)
    fig.update_yaxes(fixedrange=True, title=y_titel)
    fig.update_layout(height=hoehe, margin=dict(l=10, r=10, t=40, b=48 if x_titel else 10), legend=dict(orientation="h", x=0, xanchor="left", y=1.0, yanchor="bottom"), dragmode=False)
    if x_titel:
        fig.add_annotation(xref="paper", yref="paper", x=0.5, y=0.0, yshift=-30, text=x_titel, showarrow=False, xanchor="center", yanchor="top", font=dict(size=12))
    return fig


def _linie(x, a, b, **stil):
    return go.Scatter(x=[x[a][0], x[b][0]], y=[x[a][1], x[b][1]], mode="lines", showlegend=False, hoverinfo="skip", **stil)


def karte(x: np.ndarray, tour, schritt: int, p_schritt=None, nn_tour=None, opt_tour=None) -> go.Figure:
    """Karte nach `schritt` Entscheidungen (1 bis n-1): die gebaute Tour bis zum aktuellen Ort, vom aktuellen Ort aus die möglichen nächsten Kanten
    (Strichstärke und Deckung nach der Wahrscheinlichkeit des Zeigers), die gewählte Kante kräftig, besuchte Orte grau. Optional der Nächste Nachbar (grau gestrichelt) und das Optimum (blau gestrichelt)."""
    n = len(x)
    gebaut = list(tour[:schritt])               # besuchte Orte vor der Entscheidung
    aktuell = gebaut[-1]
    gewaehlt = tour[schritt]
    fig = go.Figure()
    for nutz, name, farbe in ((opt_tour, "Optimum", C.COLOR_OPT), (nn_tour, "Nächster Nachbar", C.COLOR_NN)):
        if nutz is not None:
            xs = [x[i][0] for i in list(nutz) + [nutz[0]]]
            ys = [x[i][1] for i in list(nutz) + [nutz[0]]]
            fig.add_trace(go.Scatter(x=xs, y=ys, mode="lines", name=name, line=dict(color=farbe, width=2, dash="dash"), opacity=0.6, hoverinfo="skip"))
    for a, b in zip(gebaut[:-1], gebaut[1:]):
        fig.add_trace(_linie(x, a, b, line=dict(color=C.COLOR_NETZ, width=3)))
    if p_schritt is not None:
        for j in range(n):
            if j in gebaut:
                continue
            p = float(p_schritt[j])
            if j == gewaehlt:
                fig.add_trace(_linie(x, aktuell, j, line=dict(color=C.COLOR_NETZ, width=1 + 9 * p)))
            else:
                fig.add_trace(_linie(x, aktuell, j, line=dict(color=f"rgba({_RGB_NETZ},{0.12 + 0.6 * p:.3f})", width=1 + 9 * p, dash="dot")))
    fig.add_trace(go.Scatter(x=[x[i][0] for i in range(n)], y=[x[i][1] for i in range(n)], mode="markers+text", text=[str(i) for i in range(n)], textposition="top center",
                             marker=dict(size=14, color=[C.COLOR_GRAU if i in gebaut else "#ffffff" for i in range(n)],
                                         line=dict(width=2, color=[C.COLOR_NETZ if i == aktuell else ("#000000" if i == 0 else "#666666") for i in range(n)])),
                             showlegend=False, hoverinfo="text", hovertext=[f"Ort {i}" for i in range(n)]))
    fig.update_xaxes(range=[-0.06, 1.06], showgrid=False, zeroline=False, showticklabels=False)
    fig.update_yaxes(range=[-0.06, 1.06 if float(np.max(x[:, 1])) > 0.8 else 0.86], showgrid=False, zeroline=False, showticklabels=False)
    return _fest(fig, 520)


def wahrscheinlichkeiten_balken(p_schritt, besucht, gewaehlt: int) -> go.Figure:
    """Balken der Wahrscheinlichkeiten p_t(j) der noch freien Orte; die gewählte Stadt in der Farbe des Netzes."""
    frei = [j for j in range(len(p_schritt)) if j not in besucht]
    fig = go.Figure(go.Bar(x=[str(j) for j in frei], y=[float(p_schritt[j]) for j in frei], marker_color=[C.COLOR_NETZ if j == gewaehlt else C.COLOR_GRAU for j in frei]))
    fig.update_yaxes(range=[0, 1.0], tickformat=".0%")
    return _fest(fig, 260, "freier Ort", "Wahrscheinlichkeit")


def lernkurve(history, g_nn: float, g_2opt: float, band=None, kurve_frozen=None) -> go.Figure:
    """Validierungslücke gegen Schritt: Kurve des Laufs, Linien für den Nächsten Nachbarn und den Nächsten Nachbarn mit 2-opt, optional die Spanne der 5 vorgerechneten Läufe."""
    fig = go.Figure()
    if band is not None:
        fig.add_trace(go.Scatter(x=band["schritte"] + band["schritte"][::-1], y=band["max"] + band["min"][::-1], fill="toself", fillcolor=C.COLOR_BAND, line=dict(width=0),
                                 name="Spanne der 5 vorgerechneten Läufe", hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=[h["step"] for h in history], y=[h["val_gap"] for h in history], mode="lines+markers", name="dieser Lauf", line=dict(color=C.COLOR_NETZ, width=3)))
    fig.add_hline(y=g_nn, line_dash="dash", line_color=C.COLOR_NN, annotation_text="Nächster Nachbar", annotation_position="top right")
    fig.add_hline(y=g_2opt, line_dash="dash", line_color=C.COLOR_2OPT, annotation_text="Nächster Nachbar + 2-opt", annotation_position="bottom right")
    fig.update_yaxes(range=[0, 1.5 * g_nn])                  # der Anfangswert (Schritt 0) liegt weit darüber und wird abgeschnitten; die App nennt ihn in der Bildunterschrift
    return _fest(fig, 360, "Trainingsschritte", "Lücke zur exakten Länge in %")


def kurve_frozen(kurve: dict, cursor: int, live=None) -> go.Figure:
    """Eingefrorene Lernkurve: Mittel der 5 Läufe mit Spanne min bis max, Linien der Vergleichsverfahren, senkrechte Marke beim Cursor, optional die Kurve des Laufs aus Experiment 1."""
    fig = go.Figure()
    st = kurve["schritte"]
    fig.add_trace(go.Scatter(x=st + st[::-1], y=kurve["max"] + kurve["min"][::-1], fill="toself", fillcolor=C.COLOR_BAND, line=dict(width=0), name="Spanne min bis max", hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=st, y=kurve["mittel"], mode="lines+markers", name="Mittel der 5 Läufe", line=dict(color=C.COLOR_NETZ, width=3)))
    if live:
        fig.add_trace(go.Scatter(x=[h["step"] for h in live], y=[h["val_gap"] for h in live], mode="lines+markers", name="Lauf aus Experiment 1", line=dict(color="#7f7f7f", dash="dot")))
    fig.add_hline(y=kurve["val_nn"], line_dash="dash", line_color=C.COLOR_NN, annotation_text="Nächster Nachbar", annotation_position="top right")
    fig.add_hline(y=kurve["val_nn_2opt"], line_dash="dash", line_color=C.COLOR_2OPT, annotation_text="Nächster Nachbar + 2-opt", annotation_position="bottom right")
    fig.add_vline(x=cursor, line_color="#999999", line_width=1)
    fig.update_yaxes(range=[0, 1.5 * kurve["val_nn"]])       # Schritt 0 liegt weit darüber und wird abgeschnitten (Bildunterschrift nennt ihn)
    return _fest(fig, 380, "Trainingsschritte", "Validierungslücke in %")


def leiter_balken(zeilen: list) -> go.Figure:
    """Balken der mittleren Lücken der Leiter (E2)."""
    farben = {"Netz, Greedy": C.COLOR_NETZ, "Netz, eine Tour gezogen": C.COLOR_NETZ, "Nächster Nachbar": C.COLOR_NN, "Nächster Nachbar + 2-opt": C.COLOR_2OPT}
    ohne_zufall = [z for z in zeilen if z["name"] != "Zufallstour"]
    fig = go.Figure(go.Bar(x=[z["gap"] for z in ohne_zufall], y=[z["name"] for z in ohne_zufall], orientation="h", marker_color=[farben.get(z["name"], C.COLOR_GRAU) for z in ohne_zufall],
                           error_x=dict(type="data", symmetric=False, array=[(z["hi"] - z["gap"]) if z["hi"] is not None else 0 for z in ohne_zufall],
                                        arrayminus=[(z["gap"] - z["lo"]) if z["lo"] is not None else 0 for z in ohne_zufall])))
    fig.update_yaxes(autorange="reversed")
    return _fest(fig, 280, "mittlere Lücke zur exakten Länge in % (Zufallstour nicht gezeigt)", None)


def streudiagramm(l_netz, l_nn) -> go.Figure:
    """Länge des Netzes gegen Länge des Nächsten Nachbarn je Instanz; Punkte unter der Diagonalen: das Netz ist kürzer."""
    l_netz, l_nn = np.asarray(l_netz), np.asarray(l_nn)
    lo, hi = float(min(l_netz.min(), l_nn.min())) * 0.97, float(max(l_netz.max(), l_nn.max())) * 1.03
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=[lo, hi], y=[lo, hi], mode="lines", line=dict(color="#999999", dash="dash"), showlegend=False, hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=l_nn, y=l_netz, mode="markers", marker=dict(size=6, color=C.COLOR_NETZ, opacity=0.7), showlegend=False))
    fig.update_xaxes(range=[lo, hi])
    fig.update_yaxes(range=[lo, hi])
    return _fest(fig, 380, "Länge Nächster Nachbar", "Länge Netz (Greedy)")
