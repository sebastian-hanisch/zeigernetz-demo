"""Randfälle (Plan Z5): Nenner 0, fehlende Messreihe, leere Validierungsmenge, Rückfall ohne Datei, falsche Form, Zählung mit s = 0, Intervall mit einer Instanz."""

import numpy as np
import pytest
from conftest import zufallsinstanz

import znz_evaluation as V
import znz_modelle as M
import znz_net as N
import znz_stats as S
import znz_train as T
from znz_rngvec import UStream


def test_messreihe_fehlt_oder_gibt_es_nicht_fuer_diese_groesse(tmp_path):
    assert V.hat_messung(5) is False and V.hat_messung(50) is False
    assert V.hat_messung(10, {"instanzen": {}}) is False and V.hat_messung(10, {"instanzen": {"10": {}}}) is True
    with pytest.raises(FileNotFoundError):
        V.load_frozen(str(tmp_path / "gibt_es_nicht.json"))


def test_leerer_validierungssatz_gibt_keine_kurve_aber_ein_modell():
    P, hist, counts = T.train(6, 3, batch=4, d=8, val=(np.zeros((0, 6, 2)), np.zeros(0)), eval_every=1)
    assert hist == [] and counts["schritte"] == 3 and T.end_gap(hist) is None
    assert N.is_permutation(N.greedy_tours(P, zufallsinstanz(6, 1)[None], np.zeros((1, 1), dtype=np.int64)))


def test_zaehlung_unter_dem_gegner_ohne_seeds_und_intervall_mit_einer_instanz():
    assert S.zaehle_unter([]) == (0, 0)
    art, text = V.verdict_leiter(0, 0, 0, 20, float("nan"), 0)
    assert art == "info" and "keine Messreihe" in text
    assert S.bootstrap_ci([3.0]) is None and S.unter_gegner([1.0], [2.0]) is False


def test_rueckfallmodell_fehlt_als_datei(tmp_path, monkeypatch):
    monkeypatch.setattr(M, "MODELL_ORDNER", tmp_path)
    assert M.lade_vorgerechnet(20, "voll", 32) is None                  # Datei fehlt: kein Modell, kein Absturz
    assert M.lade_vorgerechnet(5, "einbettung", 2) is not None            # das Handbeispiel braucht keine Datei


def test_rueckfallmodell_mit_falscher_form_gibt_valueerror(tmp_path, monkeypatch):
    P = N.init_params(8, UStream(1))
    N.save_model(tmp_path / "znz_n20_voll_d32_s0.npz", P, {})            # d = 8 statt 32: Form passt zum Namen nicht, aber in sich stimmig
    monkeypatch.setattr(M, "MODELL_ORDNER", tmp_path)
    geladen = M.lade_vorgerechnet(20, "voll", 32)
    assert geladen is not None and N.describe(geladen[0])["d"] == 8        # die Datei ist in sich gültig; die App prüft den Namen nicht gegen d
    roh = dict(np.load(tmp_path / "znz_n20_voll_d32_s0.npz", allow_pickle=False))
    roh["Wkd"] = np.zeros((3, 3))
    np.savez(tmp_path / "znz_n20_voll_d32_s0.npz", **roh)
    with pytest.raises(ValueError, match="Form"):
        M.lade_vorgerechnet(20, "voll", 32)


def test_kleinste_instanzen_im_leiter_und_instanzbericht(hand_P, hand_x):
    r = V.instanz_bericht(hand_P, hand_x, "greedy")
    assert r["tour"] == [0, 1, 4, 2, 3] and abs(r["opt_laenge"] - 3.75) < 1e-12          # Eingabe durch 4 geteilt: 15 / 4
    assert abs(r["nn_laenge"] - 3.75) < 1e-12 and r["wahrscheinlichkeiten"].shape == (4, 5)
    ohne = V.instanz_bericht(None, hand_x)
    assert "tour" not in ohne and ohne["opt_tour"][0] == 0
    gezogen = V.instanz_bericht(hand_P, hand_x, "gezogen", 3)
    assert sorted(gezogen["tour"]) == [0, 1, 2, 3, 4] and gezogen["tour"] == V.instanz_bericht(hand_P, hand_x, "gezogen", 3)["tour"]
