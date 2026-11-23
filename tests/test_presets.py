"""Presets: Vollständigkeit, gültige Werte, Standard-Preset = Standardeinstellungen, Permalink einrasten, Verfügbarkeit der Rückfallmodelle."""

import pytest

import znz_constants as C
import znz_modelle as M
import znz_presets as P


def test_jedes_preset_hat_hilfetext_und_alle_schluessel():
    assert set(C.PRESETS) == set(C.PRESET_HELP)
    for name, preset in C.PRESETS.items():
        assert set(preset) == set(P.PRESET_KEYS), name
        assert C.PRESET_HELP[name]


def test_preset_werte_liegen_in_den_reglergrenzen():
    for name, preset in C.PRESETS.items():
        for key, state_key in P.PRESET_KEYS.items():
            spec = P.SETTING_SPECS[state_key]
            if spec.options is not None:
                assert preset[key] in spec.options, (name, key)
            else:
                assert spec.lo <= preset[key] <= spec.hi, (name, key)
    assert max(C.SCHRITTE_STUFEN) == C.SCHRITTE_MAX == 1500


def test_standard_preset_ist_das_erste_und_gleich_den_standardeinstellungen():
    erstes = C.PRESETS[next(iter(C.PRESETS))]
    standard = {key: P.SETTING_SPECS[state_key].default for key, state_key in P.PRESET_KEYS.items()}
    assert erstes == standard and (erstes["quelle"], erstes["n"], erstes["d"], erstes["variante"]) == ("vorgerechnet", 20, 32, "voll")


def test_setting_specs_decken_jeden_preset_schluessel_ab():
    assert set(P.PRESET_KEYS.values()) == set(P.SETTING_SPECS)


def test_presets_sind_die_geplanten_sechs():
    assert list(C.PRESETS) == ["Vorgerechnet: 20 Orte", "Handbeispiel: fünf Orte", "Schnell: 10 Orte", "Standard: 20 Orte", "Ausführlich: 20 Orte", "Ohne Schicht: 20 Orte"]
    p = C.PRESETS
    assert (p["Schnell: 10 Orte"]["n"], p["Schnell: 10 Orte"]["schritte"], p["Schnell: 10 Orte"]["quelle"]) == (10, 500, "trainieren")
    assert (p["Standard: 20 Orte"]["n"], p["Standard: 20 Orte"]["schritte"]) == (20, 500)
    assert p["Ausführlich: 20 Orte"]["schritte"] == 1500
    assert (p["Handbeispiel: fünf Orte"]["n"], p["Handbeispiel: fünf Orte"]["d"], p["Handbeispiel: fünf Orte"]["variante"]) == (5, 2, "einbettung")
    assert p["Ohne Schicht: 20 Orte"]["variante"] == "einbettung" and p["Ohne Schicht: 20 Orte"]["quelle"] == "vorgerechnet"


def test_einrasten_des_permalinks():
    spec = P.SETTING_SPECS["n_select"]
    assert P.clamp(spec, 12) == 10 and P.clamp(spec, 100) == 20 and P.clamp(spec, 1) == 5
    assert P.clamp(P.SETTING_SPECS["variante_select"], "unsinn") is None and P.clamp(P.SETTING_SPECS["variante_select"], "attention") == "attention"
    assert P.clamp(P.SETTING_SPECS["init_seed_input"], 50) == 9 and P.clamp(P.SETTING_SPECS["instanz_input"], -3) == 0


@pytest.mark.parametrize("n,variante,d,da", [(10, "voll", 32, True), (20, "voll", 32, True), (20, "voll", 16, True), (20, "einbettung", 32, True), (20, "attention", 32, True),
                                             (20, "vorwaerts", 32, True), (5, "einbettung", 2, True), (10, "voll", 16, False), (10, "attention", 32, False), (5, "voll", 32, False)])
def test_vorgerechnete_modelle_liegen_vor_oder_nicht(n, variante, d, da):
    assert M.vorgerechnet_vorhanden(n, variante, d) is da
    geladen = M.lade_vorgerechnet(n, variante, d)
    assert (geladen is not None) is da
    if da:
        P_, meta = geladen
        assert meta["n_params"] == sum(v.size for v in P_.values())


def test_aufbau_der_varianten():
    assert M.aufbau("voll") == {"attn": True, "ffn": True, "layers": 1}
    assert M.aufbau("einbettung") == {"attn": False, "ffn": False, "layers": 0}
    assert M.aufbau("attention")["ffn"] is False and M.aufbau("vorwaerts")["attn"] is False
