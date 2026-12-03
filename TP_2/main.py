# TP2: corre el problema 1 y el problema 2, uno después del otro.

import subprocess
import sys
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent

SCRIPTS = [
    ("PROBLEMA 1 - Monedas y dados", BASE_DIR / "problema_1" / "problema_1.py"),
    ("PROBLEMA 2 - Detección de patentes", BASE_DIR / "problema_2" / "problema_2.py"),
]

fallidos = []

for titulo, ruta in SCRIPTS:
    print("=" * 50)
    print(titulo)
    print("=" * 50, flush=True)

    # Cada script corre como un proceso aparte, igual que si se ejecutara solo
    resultado = subprocess.run([sys.executable, str(ruta)])

    if resultado.returncode != 0:
        fallidos.append(ruta.name)

    print()

if fallidos:
    print("Terminaron con error:", ", ".join(fallidos))
    sys.exit(1)

print("Listo: los dos problemas se ejecutaron sin errores.")
