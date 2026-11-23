# Ein Netz baut eine Tour (Zeigernetz) – Streamlit-Demo

<!-- Nach dem Deploy: direkt hierher den Live-Link setzen (Leerzeile davor und danach):
**[→ Demo live ausprobieren](https://sebastianhanisch-zeigernetz-demo.streamlit.app/)** -->

Erste Demo der Reihe „Neuronale kombinatorische Optimierung erklärt“ (Wurzel der Reihe) in der „Konzepte“-Reihe für die Website „Sebastian Hanisch – Operations Research und Machine Learning“. Fahrzeug ist eine **erzeugte Rundtour** (gleichverteilte Orte im Einheitsquadrat, Euklid, Start Stadt 0): ein **Zeigernetz (Pointer Network)** wird von Hand in numpy gebaut und mit REINFORCE (Referenzwert „Mittel“) im Browser trainiert, einschließlich einer Ablation des Kodierers. Aufgabe (Rundtour) und Vergleichsverfahren sind klassisch. Die Instanzen stammen aus `hyperheuristik-demo` (Kopie von `hhw_scenario.py`), der Zufall in den Messungen ist SplitMix64 (kein `numpy.random`); nur die Wahl einer Anzeige-Instanz per Knopf nutzt Python-`random`. Keine Neuheitsaussage: Zeigernetze für Rundtouren sind Stand der Literatur (Vinyals, Fortunato, Jaitly 2015, Advances in Neural Information Processing Systems 28; Bello u. a. 2016/2017, arXiv 1611.09940; Kool, van Hoof, Welling 2019, ICLR 2019); diese Demo baut ein viel kleineres Netz (eine Schicht, ein Kopf) und misst es ehrlich gegen einfache Verfahren.

## Kernfrage

Ist ein Netz, das Touren baut, besser als der Nächste Nachbar, und wie weit ist es vom Nächsten Nachbarn mit 2-opt und von der exakten Lösung entfernt? **Befund** (Voraussetzungen: Rundtour, n = 10 und 20, gleichverteilt, Greedy ab Stadt 0 mit einer Tour je Instanz, eigene Umsetzung mit einer Schicht, einem Kopf und d = 32, 5 Gewichts-Zufalls-Seeds, 300 bzw. 200 Testinstanzen, Vergleichsverfahren in einfachster Fassung ohne Nachbarlisten und ohne Or-opt): Dieses kleine Netz (eine Schicht, ein Kopf, d = 32; Lernrate 0,001, nur für das volle Netz bei n = 20 aus drei Werten gewählt, sonst nicht abgestimmt) schlägt in 5 von 5 Gewichts-Zufalls-Seeds im Mittel über die Testinstanzen den Nächsten Nachbarn, in 0 von 5 den Nächsten Nachbarn mit 2-opt (Zählregel: kleinere mittlere Lücke und gepaartes Bootstrap-Intervall der Differenz ohne 0). Je Testinstanz ist die Tour des Netzes nur auf 67 bis 73 % (n = 10) bzw. 71 bis 78 % (n = 20) der Karten kürzer als die des Nächsten Nachbarn (je Seed). In der Zählregel der Reihe kostet die Tour des Netzes **dieselben** n(n-1)/2 Kandidatenbewertungen (K) wie die des Nächsten Nachbarn, in groben Operationen (O, gezählt als Multiplikations-Additions-Paare der Matrixprodukte) aber das 162-Fache bei n = 20 (unter der Annahme 8 je Kandidatenbewertung, nur als Größenordnung belastbar): der Vorsprung gilt bei gleicher Zahl Konstruktionen, nicht bei gleichem Rechenaufwand, und das Training (960 000 Touren bei n = 20) kommt als dritter Posten dazu. Die Ablation (n = 20, 5 Seeds) zeigt, dass das Netz allein mit der Einbettung (ohne Attention und ohne Vorwärtsnetz) mit 19,39 % **über** dem Nächsten Nachbarn (17,30 %) bleibt.

## Befunde und Korrekturen gegenüber der Vormessung

Die Vormessung (eine frühere Messreihe mit `numpy.default_rng`) ist hier mit den Zufallsströmen der Demo (SplitMix64), 5 Gewichts-Zufalls-Seeds je Variante und 8 000 bzw. 4 000 Trainingsschritten neu gerechnet. Die Aussagen der Kernfrage haben gehalten, die Zahlen liegen in den Bändern der Tests; ein Satz der Vormessung („auf dessen Niveau“, Netz ohne Schicht) war nicht richtig (siehe unten):

| Größe | Vormessung | Neumessung (diese Demo) |
|---|---|---|
| Greedy-Lücke n = 10 (Mittel über 5 Seeds, 300 Instanzen) | 3,84 % | 3,48 % |
| Greedy-Lücke n = 20 (5 Seeds, 200 Instanzen) | 9,86 % | 9,93 % |
| Nächster Nachbar n = 10 / n = 20 | 10,58 % / 17,40 % | 9,76 % / 17,30 % |
| Nächster Nachbar + 2-opt n = 10 / n = 20 | 0,68 % / 2,78 % | 0,59 % / 2,61 % |
| Zugauswertungen NN + 2-opt (Mittel je Instanz) n = 10 / n = 20 | 80 / 501 | 79,6 / 492,1 |
| Seeds unter dem Nächsten Nachbarn / unter NN + 2-opt (n = 10 und 20) | 5 von 5 / 0 von 5 | 5 von 5 / 0 von 5 |
| Nur Einbettung, n = 20 | 19,70 %, 0 von 5 unter dem Nächsten Nachbarn | 19,39 %, 0 von 5 |
| d = 16 gegen d = 32, n = 20 | 9,99 % gegen 9,76 % | 10,07 % gegen 9,93 % |
| erster Messpunkt unter dem Nächsten Nachbarn (Validierung, n = 20) | Schritt 250 | Schritt 250 |
| Validierungslücke n = 20 nach 1 000 Schritten | 11,46 % | 12,04 % |

Die Lücken verschoben sich um höchstens 0,9 Prozentpunkte, die Zugauswertungen um höchstens 1,8 %; die Instanzmengen sind andere (Testmengen: Zufalls-Seed 0 bis 299 bzw. 199 der Quelle `hhw_scenario`, nicht `numpy.default_rng`). **Neu gemessen und eine Lücke der Vormessung geschlossen:** welcher Teil des Kodierers zählt. Die Vormessung verglich nur „mit Schicht“ gegen „nur Einbettung“. Mit dem **Vorwärtsnetz allein** liegen alle 5 Seeds unter dem Nächsten Nachbarn (10,58 %, 0,66 Prozentpunkte hinter der vollen Schicht mit 9,93 %); mit **Attention allein** (16,73 %, Streuung zwischen den Seeds 1,73 Prozentpunkte) liegen 2 von 5 Seeds darunter, wenn das gepaarte Bootstrap-Intervall der Differenz 0 ausschließen muss (beide nur knapp: die obere Intervallgrenze liegt bei etwa −0,1 Prozentpunkten), und 4 von 5, wenn nur die mittlere Lücke des einzelnen Seeds unter der mittleren Lücke des Nächsten Nachbarn (17,30 %) liegen muss (die zwei zusätzlich gezählten Seeds haben ein Intervall, das 0 einschließt). Ob Attention allein die Schwelle von 4 von 5 Seeds erreicht, hängt also an der Zählregel; im Mittel der Lücke bleibt Attention allein (16,73 %) hinter dem Vorwärtsnetz allein (10,58 %) zurück. Das gilt für dieses Netz mit 8 000 Schritten und einer Lernrate, die nur für das volle Netz bei n = 20 gewählt und für die anderen Varianten nicht nachgestellt wurde (das kann die volle Schicht begünstigen), nicht für „Attention ist unnötig“ oder „Attention genügt nicht“ im Allgemeinen. Weitere Korrekturen: Der Dekodierer wird mit 35 184 Operationen je Tour (n = 20, d = 32) gezählt, nicht mit 34 160 der Vormessung (das zweite Produkt des Kontextes der Startstadt fehlte dort); die Tour des Netzes in K ist n(n-1)/2 (190), nicht eine „Tourlängen-Auswertung“. Das Netz ohne Schicht liegt mit 19,39 % **über** dem Nächsten Nachbarn (17,30 %), nicht „auf dessen Niveau“.

## Modell

Gegeben sind n Orte im Einheitsquadrat; gesucht ist eine kurze Rundtour. Das **Zeigernetz** hat einen **Kodierer** (Einbettung, optional Attention und Vorwärtsnetz mit Rest-Verbindungen, ein Kopf), einen **Dekodierer** (Kontext aus dem Mittel aller Stadtvektoren, der Startstadt und der aktuellen Stadt; Wert je freier Stadt als Skalarprodukt, mit C = 10 begrenzt; Softmax nur über die freien Städte, besuchte Städte haben Wahrscheinlichkeit 0) und wird mit **REINFORCE** trainiert: je Schritt 120 frische Instanzen mit je einer gezogenen Tour, Referenzwert „Mittel“, Adam (Lernrate 0,001, in einer Vormessung für das volle Netz bei n = 20 aus {0,0003; 0,001; 0,003} gewählt, sonst nicht abgestimmt; Norm des Gradienten auf 1 begrenzt). Das Mittel enthält die eigene Tour; der erwartete Schritt ist deshalb (B−1)/B-mal der Gradient (hier 119/120), die Wirkung auf das Lernen misst diese Demo nicht. Der 📐-Expander der App enthält das vollständige Modell mit Lesehilfe. Parameter: 12 480 (eine Schicht, d = 32), 3 168 (d = 16), 4 192 (nur Einbettung), 8 288 (nur Attention), 8 384 (nur Vorwärtsnetz), 22 (Mini-Netz des Handbeispiels). Die verdeckte Breite des Vorwärtsnetzes ist 2d (64 bei d = 32).

## Methodik

Gelernt wird nur aus der Länge der eigenen Touren (keine Musterlösungen). Gemessen wird in **Prozent über der exakten Lösung** (Held-Karp, Teilmengen-DP; Mittel der Lücken je Instanz), Greedy ab Stadt 0, eine Tour je Instanz. Vergleichsverfahren: Nächster Nachbar, Nächster Nachbar mit 2-opt (erste Verbesserung, ohne Nachbarlisten, ohne Or-opt), Zufallstour. **Zählung** (Reihenfolge der Reihe): **K** = Kandidatenbewertungen (Konstruktion n(n-1)/2, 2-opt-Prüfrunde n(n-3)/2, ein Zeigerwert ist eine Kandidatenbewertung) und **O** = grobe Operationen (je Matrixprodukt a·b·c Multiplikations-Additions-Paare, dazu 4n elementweise Operationen je Dekodierschritt; 8 je Kandidatenbewertung der klassischen Verfahren, Annahme; Faktoren zwischen Netz und Nächstem Nachbarn sind nur als Größenordnung belastbar). K begünstigt das Netz, O benachteiligt es; wo die Rechenzeit liegt, misst diese Demo nicht; das Training steht als dritter Posten daneben. Ein Gewichts-Zufalls-Seed zählt als „unter dem Gegner“, wenn seine mittlere Lücke kleiner ist und das gepaarte Bootstrap-Intervall (2 000 Ziehungen, SplitMix64) der Differenz 0 ausschließt; zählt man nur, ob die mittlere Lücke des einzelnen Seeds unter der mittleren Lücke des Gegners liegt, ändert sich in der Ablation nur „nur Attention“ (4 statt 2 von 5). Die Verdikte der App sind reine Funktionen in `znz_evaluation.py` mit gesetzten Schwellen (klar ab 0,25 Prozentpunkten mit Intervall ohne 0; gleich unter 0,10 Prozentpunkten oder mit 0 im Intervall, dazwischen klein; die Zählung „unter dem Gegner“ nutzt diese Marken nicht, sie verlangt nur die kleinere mittlere Lücke und ein Intervall ohne 0; mindestens 4 von 5 Seeds). Die schwere Messreihe liegt eingefroren in `znz_frozen.json` (erzeugt von `tools/znz_make_frozen.py`, 0,2 MB); die App rechnet live nur das Modell auf dem Testsatz, die Gegner und das Training (höchstens 1 500 Schritte, Zeitwächter 100 Sekunden). Sechs vorgerechnete Modelle (`znz_models/`) sind der Rückfall.

## Befunde (gemessen, keine Behauptungen)

Voraussetzungen der Zeilen zu Greedy-Lücken und Gegnern: Rundtour, erzeugte gleichverteilte Instanzen, Greedy ab Stadt 0, eigene Umsetzung (eine Schicht, ein Kopf), 5 Gewichts-Zufalls-Seeds (0 bis 4), Mittel der Lücken je Instanz in Prozent über der exakten Lösung, 300 Testinstanzen bei n = 10 und 200 bei n = 20, Vergleichsverfahren in einfachster Fassung. Abweichende Voraussetzungen nennt die jeweilige Zeile (Lernkurve: 100 Validierungsinstanzen; Zugauswertungen: nur Nächster Nachbar mit 2-opt; K und O: keine Instanzen; Ausblick n = 50: andere Instanzen, andere Referenz).

| Frage | Ergebnis | Test |
|---|---|---|
| Greedy-Lücke des Netzes n = 10 (d = 32, 4 000 Schritte = 480 000 Touren) | 3,48 % (Streuung der Seed-Mittel 0,51; 2,84 bis 4,23) | `test_claims.py::test_befund_lernen_n10` |
| Greedy-Lücke des Netzes n = 20 (d = 32, 8 000 Schritte = 960 000 Touren) | 9,93 % (Streuung der Seed-Mittel 0,62; 9,20 bis 10,86) | `test_claims.py::test_befund_lernen_n20` |
| Nächster Nachbar / Nächster Nachbar + 2-opt / Zufallstour, n = 10 | 9,76 % / 0,59 % / 81,71 % | `test_claims.py::test_befund_gegner` |
| dasselbe, n = 20 | 17,30 % / 2,61 % / 171,19 % | `test_claims.py::test_befund_gegner` |
| Seeds unter dem Nächsten Nachbarn / unter NN + 2-opt | n = 10 und n = 20: 5 von 5 / 0 von 5 | `test_claims.py::test_befund_seeds_unter_den_gegnern` |
| Eine gezogene Tour statt Greedy (Mittel der 5 Seeds) | n = 10: 6,10 %; n = 20: 15,44 % (schlechter als Greedy) | `test_claims.py::test_befund_gezogen` |
| K je Tour: Netz, Nächster Nachbar (n = 10 / 20) | 45 / 190, beide gleich | `test_klassik.py::test_kandidatenbewertungen` |
| O je Tour: Netz / Nächster Nachbar (d = 32; Multiplikations-Additions-Paare der Matrixprodukte, 8 je Kandidatenbewertung angenommen) | n = 10: 113 704 / 360 (Faktor 316); n = 20: 246 384 / 1 520 (Faktor 162); nur als Größenordnung belastbar | `test_klassik.py::test_grobe_operationen_einzeln_gezaehlt_gegen_die_formel` |
| NN + 2-opt: Zugauswertungen je Instanz (Mittel; kleinster und größter Wert) | n = 10: 79,6 (35 bis 175); n = 20: 492,1 (170 bis 1 020) | `test_claims.py::test_befund_gegner` |
| Training (dritter Posten) | n = 10: 480 000 Touren, 4,32 Mio Entscheidungen; n = 20: 960 000 Touren, 18,24 Mio Entscheidungen | `test_klassik.py::test_trainingsaufwand` |
| Lernkurve n = 20 (mittlere Validierungslücke, 100 Instanzen, 5 Seeds) | Schritt 0: 83,70 %; 250 (30 000 Touren): 13,69 %, erster Messpunkt (Raster 250 Schritte) unter dem Nächsten Nachbarn (18,52 % auf den Validierungsinstanzen); 1 000: 12,04 %; 8 000: 10,65 % | `test_claims.py::test_befund_lernkurve` |
| dasselbe n = 10 | Schritt 250: 5,94 % (Nächster Nachbar 11,25 %); 1 000: 5,27 %; 4 000: 4,21 % | `test_claims.py::test_befund_lernkurve` |
| Kosten der Kurve | n = 20: im Rechenbeispiel (Schritt 250 gegen 8 000) kostet ein Prozentpunkt zwischen Schritt 250 und 8 000 größenordnungsmäßig 400- bis 800-mal so viele Touren wie bis Schritt 250 (Rechnung mit den Messpunkten 250 und 8 000: rund 715-mal; mit Schritt 7 000 als Endpunkt rund 750, mit Schritt 6 500 rund 440, mit dem Mittel der letzten drei Messpunkte rund 660, denn der Endpunkt der Kurve schwankt) | `test_claims.py::test_befund_lernkurve` |
| Ablation n = 20, Greedy-Lücke und Seeds unter dem Nächsten Nachbarn | nur Einbettung 19,39 % (0 von 5); nur Attention 16,73 % (2 von 5 mit Intervall ohne 0; 4 von 5, wenn nur die mittlere Lücke des Seeds unter der des Nächsten Nachbarn liegen muss); nur Vorwärtsnetz 10,58 % (5 von 5); eine Schicht d = 16 10,07 % (5 von 5); d = 32 9,93 % (5 von 5) | `test_claims.py::test_befund_ablation` |
| Schwankung des Endpunkts | Streuung der letzten 6 Messpunkte je Lauf: n = 20: 0,42 bis 1,15 Prozentpunkte; n = 10: 0,38 bis 0,61 | `test_claims.py::test_befund_endpunkt_schwankung` |
| Ausblick n = 50 (Vormessung, nicht neu gerechnet; andere Instanzen und anderer Zufallsstrom als die übrigen Zeilen, 4 000 Schritte, Lernrate 0,003 für das direkt trainierte Netz) | direkt trainiert 19,72 % gegen 22,28 % des Nächsten Nachbarn (5 von 5 Seeds darunter), Nächster Nachbar + 2-opt + Or-opt 2,19 %; Null-Schuss (Training bei n = 20, Lernrate 0,001) 20,82 %, 3 von 5 Seeds darunter. „Lücke“ meint hier die Länge gegen eine Referenz, die nur auf 182 von 200 Instanzen als optimal bewiesen ist (sonst beste bekannte Länge, die Lücken sind dort Untergrenzen). „Darunter“ zählt nach der Regel der Vormessung (kleinere mittlere Länge und gepaarter Wilcoxon-Test mit p < 0,05 über die 200 Instanzen), nicht nach dem Bootstrap-Intervall der übrigen Zeilen. Die Lernrate 0,003 liegt am Rand des in der Vormessung geprüften Rasters {0,0003; 0,001; 0,003} | `test_frozen.py::test_ausblick_n50_steht_wie_in_der_vormessung` (nur gegen die Datei) |

Die Zahlen sind exakt aus der eingefrorenen Messung ausgewertet (die Datei rechnet `test_frozen.py` an Ausschnitten als Band neu: ein Training mit n = 10 und 250 Schritten, ein Rückfallmodell auf 50 Validierungsinstanzen, die Vergleichsverfahren auf 100 Testinstanzen exakt, Held-Karp einiger Instanzen). Die Zeilen mit Vormessung gegen Neumessung stehen oben.

## Ehrliche Grenzen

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

Negative und einschränkende Befunde stehen gleichrangig: das Netz schlägt den Nächsten Nachbarn mit 2-opt in keinem Seed (0 von 5, n = 10 und 20), liegt bei n = 20 rund 7,3 Prozentpunkte über ihm (9,93 gegen 2,61 %) und braucht in O das 162-Fache des Nächsten Nachbarn je Tour (nur als Größenordnung belastbar); die Gesamtkosten gegen abgestimmte Vergleichsverfahren misst diese Demo nicht. Zahlen der Literatur sind mit diesen Zahlen nicht vergleichbar (anderes Netz, anderes Training, andere Instanzmengen). Die Zeitangaben der Messung (siehe Tests) sind keine Aussage über das Verfahren.

## Tests

251 Tests in 16 Dateien (`pytest tests/`, rund 70 Sekunden in einem Prozess, Messung dieser README). Zusammensetzung: **Kern in kleinen Einheiten** (`test_net.py`: Parameterzahlen, Mini-Netz des Handbeispiels von Hand nachgerechnet, Maske, Summe der Wahrscheinlichkeiten aller Touren gleich 1, Gradienten-Check aller Parameter gegen zentrale endliche Differenzen für vier Varianten, Eigenschaften wie Umnummerieren; `test_train.py`: Adam gegen Handrechnung, REINFORCE-Schritt am Handbeispiel, Politikgradient gegen die exakte Erwartung über alle 24 Touren, Zeitwächter; `test_klassik.py`: Held-Karp gegen Aufzählung, Zählung K und O, Statistik), **Orakel** in `test_oracle_zeigernetz.py` (Mini-Netz in reinem Python gegen den Rückwärtspass, Held-Karp gegen CP-SAT bei n = 12 bis 14 mit `importorskip`, Nächster Nachbar und 2-opt gegen Aufzählung, Zählung durch Zählen), **Kopier-Tests** (`znz_rng.py` gegen die Vorlage, `znz_rngblock.py` und `znz_scenario.py` gegen `hyperheuristik-demo`, übersprungen, wenn die Quelle fehlt; eingefrorene Instanzwerte der Quelle), **eingefrorene Messung** (`test_frozen.py`), **Verdikte** (`test_verdicts.py`: Schwellen, jede Zahl im Text, Zweige für Nenner 0), **Claims** (`test_claims.py`: jede Zahl dieser README, Annahmenblock gleich App, Testzahl), **Oberfläche** (`test_app.py`: jedes Preset, jeder Regler an den Grenzen, Trainingsklick mit n = 10 und 100 Schritten, Zeitwächter, defekte Modelldatei; `test_layout.py`, `test_footer.py`, `test_runtime_imports.py`, `test_modul_frisch.py`). Die Prüfungen des Handbeispiels stehen als Tests in `test_net.py`, `test_train.py`, `test_klassik.py` und `test_oracle_zeigernetz.py`. Neu-Rechnen-Tests sind Bänder, nie bytegleich (Plattformen, BLAS-Summen); eine Linux-Prüfung steht vor dem ersten Push aus.

**Cloud-Näherung (Zeiten sind keine Befunde):** ein Prozess, ein BLAS-Thread, Entwicklungsrechner: n = 20, d = 32: 18,9 Millisekunden je Trainingsschritt (1 500 Schritte rund 28 Sekunden); n = 10, d = 32: 8,9 Millisekunden; n = 20, d = 16: 10,8 Millisekunden; Held-Karp für eine Instanz mit n = 20: 0,51 Sekunden bei einer Speicherspitze der numpy-Zuteilungen von rund 100 MB (darum live nur für die gezeigte Instanz). Streamlit Cloud selbst ist nicht gemessen.

## Dateistruktur

| Datei | Inhalt |
|---|---|
| `app.py` | Streamlit-App: Kopf, Erklärung, Primäransicht (eine Tour entsteht), fünf Experimente, Grenzen, Formeln |
| `znz_net.py` | Zeigernetz: Parameter, Kodierer, Dekodierer, Rückwärtspass von Hand, Einsatz, Modelldatei |
| `znz_train.py` | Adam, REINFORCE-Schritt, Trainingsschleife mit Rückmeldung und Zeitwächter |
| `znz_rngvec.py`, `znz_rngblock.py`, `znz_rng.py` | SplitMix64: vektorisierte Ziehung, Blockstrom, skalare Vorlage |
| `znz_scenario.py`, `znz_instances.py` | Instanzen (Quelle `hyperheuristik-demo`), Test-, Validierungs-, Trainingsmengen, Normierung |
| `znz_exact.py`, `znz_gegner.py`, `znz_cost.py`, `znz_stats.py` | Held-Karp, Nächster Nachbar und 2-opt mit Zähler, Zählung K und O, Statistik |
| `znz_evaluation.py`, `znz_texts.py`, `znz_visualization.py`, `znz_presets.py`, `znz_layout.py`, `znz_constants.py`, `znz_modelle.py` | Verdikte als reine Funktionen, Texte, Figuren, Presets und Permalink, Kopf, Konstanten, Rückfallmodelle |
| `znz_frozen.json`, `znz_models/` | eingefrorene Messung (Format `znz-frozen-1`) und sechs vorgerechnete Modelle (Format `znz-modell-1`) |
| `tools/znz_make_frozen.py`, `tools/znz_kalibrierung.py` | erzeugt die Messung in Stufen (wiederaufnehmbar) und rechnet Ausschnitte als Band neu; Zeitkalibrierung |
| `modul_frisch.py` | lädt geänderte Hilfsmodule nach einem Update neu |
| `tests/` | siehe Tests |

## Bewusst nicht enthalten

Referenzwert-Formen außer „Mittel“ (`basislinie-lernen-demo`); Mehrfachstart, Ziehen mehrerer Touren, Beam-Suche, aktive Suche, Netz als Startlösung (`rechnen-beim-einsatz-demo`); Verbesserungsnetze (`zugwahl-lernen-demo`); andere Verteilungen, Skalen und Größen, normierte Eingabe als Schalter (`netz-fremde-instanzen-demo`; der Baustein `normalize_unit` liegt bereit, ist hier nicht angezeigt); abgestimmte Vergleichsverfahren, Rangtests und Gesamtkosten (`netz-gegen-gegner-demo`); Heatmap, Nebenbedingungen, Zeitfenster, Glimpse, mehrere Köpfe, Lernratenabfall, Sprachmodelle, torch; ein Nutzen im Betrieb.

## Lokal ausführen

```bash
python3 -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate

pip install -r requirements.txt
streamlit run app.py
```

Tests: `pip install -r requirements-dev.txt` und `pytest tests/ -v`. Neu messen (Stufen, wiederaufnehmbar, rund 50 Rechenminuten): `python tools/znz_make_frozen.py --stage alle`.

Gebaut mit Streamlit, Plotly und numpy.

---

Diese Demo ist Teil des Portfolios von [Sebastian Hanisch](https://sebastianhanisch.net) – Operations Research und Machine Learning ([Über mich](https://sebastianhanisch.net/ueber-mich.html)). Mehr zur Reihe: [Neuronale kombinatorische Optimierung](https://sebastianhanisch.net/konzepte-neuronale-kombinatorische-optimierung.html).
