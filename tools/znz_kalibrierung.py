"""Bau-Vormessung Stufe K: Zeit je Trainingsschritt, Initialisierung, Held-Karp und Speicherspitze in der Näherung der Cloud (ein BLAS-Thread, ein Prozess).

Aufruf: python tools/znz_kalibrierung.py   (Wurzelordner der Demo). Gibt Zahlen aus, die in README und BAU_1.md als Richtwert stehen; die Streamlit Cloud selbst ist damit
NICHT gemessen. Zeit ist kein Befund über das Verfahren, nur eine Größenordnung für die Obergrenzen der App. Speicher: Spitze der numpy-Zuteilungen (tracemalloc)."""

import os
import sys
import time
import tracemalloc
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import znz_exact as E  # noqa: E402
import znz_instances as I  # noqa: E402
import znz_net as N  # noqa: E402
import znz_train as T  # noqa: E402
from znz_rngvec import UStream  # noqa: E402


def sek_je_schritt(n: int, d: int, attn=True, ffn=True, schritte: int = 60) -> float:
    layers = 1 if (attn or ffn) else 0
    t0 = time.perf_counter()
    T.train(n, schritte, d=d, layers=layers, attn=attn, ffn=ffn)
    return (time.perf_counter() - t0) / schritte


def main() -> None:
    for n, d, attn, ffn in ((10, 32, True, True), (20, 32, True, True), (10, 16, True, True), (20, 16, True, True), (20, 32, False, False)):
        print(f"Zeit je Schritt n={n} d={d} attn={attn} ffn={ffn}: {1000 * sek_je_schritt(n, d, attn, ffn):.1f} ms")
    t0 = time.perf_counter()
    N.init_params(32, UStream(1))
    print(f"Initialisierung d=32: {1000 * (time.perf_counter() - t0):.1f} ms")
    x = I.instance_unit("gleich", 20, 0)
    D = I.distance_matrix_np(x)
    tracemalloc.start()
    t0 = time.perf_counter()
    E.held_karp(D)
    dt = time.perf_counter() - t0
    _, spitze = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    print(f"Held-Karp n=20: {dt:.2f} s, Speicherspitze {spitze / 1e6:.0f} MB")
    tracemalloc.start()
    T.train(20, 30, d=32)
    _, spitze = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    print(f"Training n=20 d=32 (30 Schritte): Speicherspitze {spitze / 1e6:.0f} MB")


if __name__ == "__main__":
    main()
