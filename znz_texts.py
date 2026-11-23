"""Feste Texte der App: Einleitung, Einordnung, Zählregel, Erklärtabelle, Annahmen und der Formelblock.

ASSUMPTIONS_MARKDOWN steht wortgleich in der README (tests/test_claims.py vergleicht). Zahlen aus Messungen stehen hier nicht: sie kommen aus den Verdikten der App."""

TITEL = "🧠 Ein Netz baut eine Tour (Zeigernetz)"

INTRO = """
Ein **Zeigernetz (Pointer Network)** baut eine Rundtour Stadt für Stadt: In jedem Schritt vergibt es an die noch nicht besuchten Städte Wahrscheinlichkeiten, und die Tour folgt ihnen. Gelernt wird ohne Musterlösungen, allein aus der **Länge der selbst gebauten Touren als Belohnung** (REINFORCE, Referenzwert „Mittel“); das Netz ist von Hand in numpy geschrieben und lässt sich hier im Browser trainieren. Gemessen wird es gegen den **Nächsten Nachbarn**, den Nächsten Nachbarn mit **2-opt** und die **exakte Lösung**, in zwei Einheiten nebeneinander: **Kandidatenbewertungen (K)** und **grobe Operationen (O)**. Das ist die erste Demo der Reihe „Neuronale kombinatorische Optimierung erklärt“; unten stehen fünf Experimente, die Grenzen der Annahmen (🚧) und die Formeln (📐). Wer zuerst ohne Fachbegriffe lesen will, öffnet **💬 In einfachen Worten**.
"""

SO_FUNKTIONIERT = """
1. **Kodierer.** Aus jeder Stadt wird ein Vektor. Mit **Attention** schaut jede Stadt auf alle anderen; ein **Vorwärtsnetz** rechnet danach jeden Vektor einzeln weiter. Beide Teile lassen sich abschalten (Auswahl „Netz“ in der Seitenleiste).
2. **Dekodierer.** Aus dem Mittel aller Stadtvektoren, der Startstadt und der aktuellen Stadt wird ein **Kontext**.
3. **Zeiger.** Jede freie Stadt bekommt einen Wert: das Skalarprodukt aus Kontext und Stadtvektor, auf ±10 begrenzt, daraus eine Wahrscheinlichkeit. **Maske:** besuchte Städte bekommen die Wahrscheinlichkeit 0.
4. **Einsatz.** **Greedy** nimmt die wahrscheinlichste Stadt, **Gezogen** würfelt nach den Wahrscheinlichkeiten.

**Namensregel.** „Zeiger“ heißt hier das Gewicht, mit dem das Netz auf die nächste Stadt zeigt; in anderen Demos des Portfolios heißt „Zeiger“ etwas anderes (Union-Find, Zeigerlisten). Die Maske, die besuchte Städte ausschließt, ist auch der Platz, an dem sich Nebenbedingungen einhängen ließen; das wird hier weder gebaut noch gemessen.
"""

ZAEHLREGEL = """
* Eine **Kandidatenbewertung (K)** ist ein bewerteter Kandidat: der Abstandsvergleich beim Nächsten Nachbarn, das Delta eines 2-opt-Zugs, ein Zeigerwert des Netzes. Eine **Konstruktion** kostet n(n-1)/2 Kandidatenbewertungen, nie 1; eine volle 2-opt-Prüfrunde n(n-3)/2.
* **Grobe Operationen (O)** zählen je Matrixprodukt des Netzes a·b·c Multiplikations-Additions-Paare (nicht Multiplikationen und Additionen einzeln) und 4n elementweise Operationen je Dekodierschritt; für die Kandidatenbewertungen der klassischen Verfahren gelten 8 Operationen je Stück (Annahme). Faktoren zwischen Netz und Nächstem Nachbarn sind nur als Größenordnung belastbar.
* **Leserichtung:** K begünstigt das Netz (ein Zeigerwert ist teurer als ein Vergleich), O benachteiligt es (der Nächste Nachbar rechnet fast nichts). Wo die Rechenzeit liegt, misst diese Demo nicht.
* Das **Training** steht als dritter Posten daneben: Touren (Schritte mal Batch) und Entscheidungen (Touren mal n-1). Es wird nirgends in K oder O umgerechnet.
* **Sekunden sind kein Befund:** sie hängen von Rechner und Auslastung ab.
"""

ERKLAERTABELLE = """
| Verfahren | Was es tut | Rolle in der Demo |
|---|---|---|
| **Nächster Nachbar** | geht von der Startstadt jeweils zur nächsten noch nicht besuchten Stadt; bei gleichem Abstand gewinnt der kleinere Index | einfachste Konstruktion, Maßstab für das Netz |
| **2-opt** | tauscht zwei Kanten der Tour gegen zwei andere, solange das die Tour verkürzt (erste Verbesserung, ohne Nachbarlisten, ohne Or-opt) | einfachste Verbesserung, wird auf die Tour des Nächsten Nachbarn angewandt |
| **Held-Karp** | exakte Rundtour über Teilmengen der Orte (dynamische Programmierung) | liefert die kürzeste Tour, gegen die jede Lücke gemessen wird |
| **REINFORCE** | zieht Touren, misst ihre Längen und verschiebt die Gewichte so, dass kürzere Touren wahrscheinlicher werden | Lernverfahren des Netzes |
| **Referenzwert „Mittel“** | zieht von jeder Tourlänge das Mittel des Schritts ab | senkt die Streuung des Gradienten (gemessen in `basislinie-lernen-demo`, dort auch andere Formen) |
| **Greedy / Gezogen** | wahrscheinlichste Stadt je Schritt gegen Zufallsziehung nach den Wahrscheinlichkeiten | zwei Arten, die Tour zu bauen |
| **Adam** | Schrittweitenregel mit gleitenden Mittelwerten des Gradienten | verschiebt die Gewichte |
"""

KERNFRAGEN = {
    0: "Wie baut das Netz eine Tour?",
    1: "Lernt das Netz, und wie schnell?",
    2: "Wo steht das Netz gegen die einfachen Verfahren und die exakte Lösung?",
    3: "Was macht die Schicht im Kodierer?",
    4: "Wie viel Training reicht?",
    5: "Hält das bei größeren Instanzen?",
}

ASSUMPTIONS_MARKDOWN = """
| Annahme | Was passiert, wenn sie verletzt ist | Wer setzt an |
|---|---|---|
| **Erzeugte Rundtour**, gleichverteilt im Einheitsquadrat, n = 10 und 20 (n = 50 nur als Ausblick der Vormessung) | Für andere Verteilungen, Größen und echte Daten gibt es hier keine Messung; die Aussagen der Tabellen gelten dort nicht. | `netz-fremde-instanzen-demo` |
| **Eigenes kleines Netz** (eine Schicht, ein Kopf, d = 32 oder 16) | Die Literatur rechnet mit größeren Netzen (Kool u. a. 2019: drei Schichten, acht Köpfe, Einbettung 128); die dortigen Lücken sind mit diesen Zahlen nicht vergleichbar. | - |
| **Referenzwert „Mittel“**, nicht gegen andere Formen abgestimmt | Ob ein anderer Referenzwert schneller oder stabiler lernt, zeigt diese Demo nicht. | `basislinie-lernen-demo` |
| **Lernrate 0,001 und Batch 120 fest**; die Lernrate ist nur für das volle Netz bei n = 20 aus drei Werten gewählt, sonst nicht abgestimmt; kein Lernratenabfall | Der Endpunkt der Lernkurve schwankt innerhalb eines Laufs und zwischen den Läufen (Experiment 4); für „nur Attention“, „nur Vorwärtsnetz“, „nur Einbettung“, d = 16 und n = 10 ist die Lernrate nicht nachgestellt (das kann die volle Schicht begünstigen); ob eine andere Lernrate oder Breite die Rangfolge der Ablation ändert, misst diese Demo nicht. | - |
| **Vergleichsverfahren in einfachster Fassung** (erste Verbesserung, keine Nachbarlisten, kein Or-opt, kein Lin-Kernighan) | Gegen stärkere Vergleichsverfahren fällt der Vergleich für das Netz ungünstiger aus; wie viel, zeigt die genannte Demo. | `netz-gegen-gegner-demo` |
| **O zählt 8 Operationen je Kandidatenbewertung** der klassischen Verfahren und Multiplikations-Additions-Paare der Matrixprodukte des Netzes | Die Zahl 8 ist eine Annahme; wer Multiplikationen und Additionen einzeln zählt, erhält etwa doppelt so viele Operationen für das Netz. Belastbar ist nur die Größenordnung. | - |
| **Netz mit absoluten Koordinaten** | Das Netz ist nicht unabhängig von Skala und Lage der Instanz; Verschieben und Vergrößern ändert seine Touren. Normierte Eingaben und andere Größen misst eine andere Demo. | `netz-fremde-instanzen-demo` |
| **Greedy ab Stadt 0, eine Tour je Instanz** | Mehrfachstart, Ziehen mehrerer Touren, Beam-Suche und aktive Suche stehen hier nicht. | `rechnen-beim-einsatz-demo` |
| **Rechenzeit und Speicher im Browser** sind nicht gemessen | Darum gibt es vorgerechnete Modelle; das Training in der App ist auf 1 500 Schritte begrenzt und hat einen Zeitwächter. | - |
| **Kein Bezug zum Betrieb** | Die Demo belegt keinen Nutzen in Logistik, Lager oder Fertigung. | - |
"""

FORMELN = r"""
**Kodierer** (ohne Schicht nur die Einbettung; mit Schicht sind Attention und Vorwärtsnetz einzeln abschaltbar):

$$h_i = x_i W_0 + b_0,\qquad H^{(0)} = (h_i)_{i=1}^{n}$$

$$S = \tfrac{1}{\sqrt d}\,(H W_q)(H W_k)^{\top},\quad A = \operatorname{softmax}_{\text{Zeile}}(S),\quad H' = H + A\,(H W_v)\,W_o$$

$$H'' = H' + \max(0,\; H' W_1 + b_1)\,W_2 + b_2$$

**Dekodierer** (Schritt t = 1, …, n − 1; h_i steht für die Zeile i der Ausgabe des Kodierers, Schlüssel k_j = H_j W_D, ḡ = Zeilenmittel von H):

$$c_t = \bar g\,W_g + h_{\pi_0} W_f + h_{\pi_{t-1}} W_l$$

$$s_{tj} = c_t \cdot k_j,\qquad u_{tj} = C\,\tanh\!\big(s_{tj}/\sqrt d\big)$$

$$p_t(j) = \frac{e^{u_{tj}}}{\sum_{i\notin M_t} e^{u_{ti}}}\quad (j \notin M_t),\qquad p_t(j) = 0\quad (j \in M_t)$$

$$p_\theta(\pi \mid x) = \prod_{t=1}^{n-1} p_t(\pi_t)$$

**Einsatz.** Greedy: π_t ist der freie Ort mit größtem p_t (Gleichstand: kleinster Index). Gezogen: mit einer gleichverteilten Zahl u in [0, 1) der erste freie Ort j, dessen kumulierte Wahrscheinlichkeit mindestens (1 − u) mal die Summe der freien p_t erreicht (Inversionsverfahren, ein SplitMix64-Strom je Ziehung).

**Training (REINFORCE mit Referenzwert „Mittel“):**

$$J(\theta) = \mathbb E_{x}\,\mathbb E_{\pi\sim p_\theta(\cdot\mid x)}\big[L(\pi)\big]$$

$$\nabla_\theta J = \mathbb E\big[(L(\pi) - b)\,\nabla_\theta \log p_\theta(\pi\mid x)\big]\quad\text{für jeden von }\pi\text{ unabhängigen Referenzwert } b$$

$$\hat g = \frac1B\sum_{i=1}^{B}(L_i - \bar b)\,\nabla_\theta\log p_\theta(\pi_i\mid x_i),\qquad \bar b = \frac1B\sum_{i=1}^{B}L_i$$

Das Mittel b̄ enthält die eigene Tour L_i und ist daher nicht unabhängig von π: der erwartete Schritt ist (B−1)/B-mal der Gradient (hier 119/120). Die Wirkung auf das Lernen misst diese Demo nicht.

Je Schritt B = 120 frische Instanzen mit je einer gezogenen Tour (Start Stadt 0); Adam (β₁ = 0,9, β₂ = 0,999, ε = 10⁻⁸, Lernrate 10⁻³), die Euklid-Norm des Gradienten wird auf 1 begrenzt. Rückwärtspass je Zeigerschritt (w = Gewicht der Tour, a = gewählter Ort):

$$\frac{\partial\,w\log p_t(a)}{\partial s_{tj}} = w\,(\delta_{ja} - p_t(j))\,\frac{C - u_{tj}^2/C}{\sqrt d}\quad (j\notin M_t)$$

Danach folgen die Produktregel durch s = c · k, die Kontextsumme, die Einbettung (Gradient der Stadtvektoren) und W₀; die Teile des Kodierers rückwärts wie üblich (Softmax der Attention, ReLU).

**Zählregel.**

$$K_{\text{Konstruktion}} = \frac{n(n-1)}{2},\qquad K_{\text{Prüfrunde 2-opt}} = \frac{n(n-3)}{2}$$

$$O_{\text{Kodierer}} = 2nd + L\,(8nd^2 + 2n^2d) + nd^2,\qquad O_{\text{Tour}} = 2d^2 + (n-1)\,(d^2 + nd + 4n)$$

O zählt Multiplikations-Additions-Paare der Matrixprodukte (a·b·c je Produkt a × b mal b × c). Dabei ist L = 1 mit Attention und Vorwärtsnetz; ohne Attention fallen 4nd² + 2n²d weg, ohne Vorwärtsnetz 4nd². Im Dekodierer zählen zwei Produkte für den Kontext der Startstadt, je Schritt ein Produkt mit W_l, ein Skalarprodukt je freiem Ort und 4n elementweise Operationen.

**Nicht in der Formel:** Glimpse, mehrere Köpfe, Normalisierung, andere Referenzwerte als „Mittel“, Nebenbedingungen, Gewichtsverfall, Instanz-Augmentierung.

**Literatur.** Vinyals, Fortunato, Jaitly (2015): Pointer Networks, Advances in Neural Information Processing Systems 28, S. 2692 bis 2700 (überwacht trainiert). Bello, Pham, Le, Norouzi, Bengio (2016/2017): Neural Combinatorial Optimization with Reinforcement Learning, arXiv 1611.09940 (Zeigernetz mit Verstärkungslernen). Kool, van Hoof, Welling (2019): Attention, Learn to Solve Routing Problems!, ICLR 2019 (Maske, Kontext, Beschneidung der Werte auf ±10, Referenzwert aus einem Rollout).
"""
