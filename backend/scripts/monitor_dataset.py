"""Dataset generation monitor — log dosyasını izler."""
import os
import re
import time
from pathlib import Path

LOG_PATH = Path(r"C:\Coding\VsCode\Education\docker\project_is_kanunu\dataset_gen.log")
TARGET = 200
RE_TOTAL = re.compile(r"toplam:\s*(\d+)")
RE_RATE = re.compile(r"h[ıi]z:\s*([\d.]+)/dk")

print("=" * 60)
print("DATASET GENERATION MONITOR")
print("=" * 60)
print(f"Hedef: {TARGET} ornek")
print(f"Log: {LOG_PATH}")
print("=" * 60)

last_count = 0
log_size = 0
start = time.time()

while True:
    # Log dosyasını oku, en son toplam sayıyı bul
    count = 0
    rate = 0.0
    last_line = ""
    if LOG_PATH.exists():
        try:
            with open(LOG_PATH, "r", encoding="utf-8", errors="ignore") as f:
                content = f.read()
                totals = RE_TOTAL.findall(content)
                if totals:
                    count = int(totals[-1])
                rates = RE_RATE.findall(content)
                if rates:
                    rate = float(rates[-1])
                # Son dataset satırını bul
                for line in content.split("\n")[::-1]:
                    if "[dataset]" in line and "örnek" in line:
                        last_line = line
                        break
        except Exception:
            pass

    elapsed = time.time() - start
    pct = (count / TARGET) * 100 if TARGET > 0 else 0
    bar_len = 40
    filled = int(bar_len * count / TARGET) if TARGET > 0 else 0
    bar = "#" * filled + "-" * (bar_len - filled)

    if rate > 0 and count < TARGET:
        eta_min = (TARGET - count) / rate
    else:
        eta_min = 0

    os.system("cls" if os.name == "nt" else "clear")
    print("=" * 60)
    print("  DATASET GENERATION MONITOR")
    print("=" * 60)
    print()
    print(f"  [{bar}] {count}/{TARGET} ({pct:.1f}%)")
    print()
    print(f"  Hız:        {rate:.1f} ornek/dk")
    print(f"  Gecen:      {elapsed/60:.1f} dk")
    print(f"  Kalan:      ~{eta_min:.1f} dk")
    print()
    if last_line:
        # ilk 100 karakter
        snippet = last_line.strip()[:90]
        print(f"  Son log:    {snippet}")
    print()
    print("  (Cikmak icin Ctrl+C)")
    print("=" * 60)

    if count >= TARGET:
        print("\n  [OK] Hedef tamamlandı!")
        break

    time.sleep(3)
