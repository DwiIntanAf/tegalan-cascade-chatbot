"""Hitung Human Score dari lembar budayawan yang sudah diisi (tanpa GPU / tanpa vast.ai).

Pakai:  python nilai_human.py
Membaca  human/Mix/kunci_human.csv + Lembar_Human_Penilai_1..2.xlsx
Menulis  hasil/Mix/tabel/T4_human.csv, T4_human_per_penilai.csv, lalu mengisi kolom
Human Score di Tabel 2 (lewat tabel2_excel.py). Logika sama dengan skor_human() di notebook.
Berhenti bila ada skor kosong/di luar 1-5 atau urutan baris lembar tidak cocok dengan kunci.
"""
import os, sys, subprocess
import numpy as np
import pandas as pd

BASE = os.path.dirname(os.path.abspath(__file__))
HUMAN_DIR, OUT_DIR, N_PENILAI = f"{BASE}/human/Mix", f"{BASE}/hasil/Mix", 2


def kappa_kuadrat(a, b, k=5):
    a, b = np.asarray(a, int) - 1, np.asarray(b, int) - 1
    O = np.zeros((k, k))
    for x, y in zip(a, b):
        O[x, y] += 1
    W = np.array([[(i - j) ** 2 for j in range(k)] for i in range(k)]) / (k - 1) ** 2
    E = np.outer(O.sum(1), O.sum(0)) / O.sum()
    return 1 - (W * O).sum() / (W * E).sum()


kunci = pd.read_csv(f"{HUMAN_DIR}/kunci_human.csv")
S, salah = [], []
for p in range(1, N_PENILAI + 1):
    d = pd.read_excel(f"{HUMAN_DIR}/Lembar_Human_Penilai_{p}.xlsx", sheet_name="Penilaian")
    for c in ("no", "pertanyaan", "jawaban"):
        if len(d) != len(kunci) or not (d[c].astype(str).str.strip() == kunci[c].astype(str).str.strip()).all():
            salah.append(f"Penilai {p}: urutan/isi kolom '{c}' tidak cocok dengan kunci (baris jangan diurutkan/dihapus)")
            break
    s = pd.to_numeric(d["skor(1-5)"], errors="coerce")
    bad = d.loc[~(s.between(1, 5) & (s % 1 == 0)), "no"].astype(int).tolist()
    if bad:
        salah.append(f"Penilai {p}: {len(bad)} skor kosong/tidak valid di no {bad}")
    S.append(s.values)
if salah:
    sys.exit("BELUM BISA DIHITUNG:\n  " + "\n  ".join(salah))

S = [np.asarray(x, int) for x in S]
for p, x in enumerate(S, 1):
    kunci[f"penilai_{p}"] = x
kunci["skor"] = np.mean(S, axis=0)
H = kunci.groupby("skenario")["skor"].agg(["mean", "std", "count"]).round(2).rename(columns={"mean": "Human Score (1-5)"})
os.makedirs(f"{OUT_DIR}/tabel", exist_ok=True)
H.to_csv(f"{OUT_DIR}/tabel/T4_human.csv")
kunci.groupby("skenario")[[f"penilai_{p}" for p in range(1, N_PENILAI + 1)]].mean().round(2) \
     .to_csv(f"{OUT_DIR}/tabel/T4_human_per_penilai.csv")
print(H.to_string())
a, b = S[0], S[1]
print(f"\nKesepakatan penilai 1 vs 2 (n={len(a)}): sama persis {np.mean(a == b):.1%}, selisih <= 1 "
      f"{np.mean(abs(a - b) <= 1):.1%}, kappa berbobot kuadrat {kappa_kuadrat(a, b):.3f}")
subprocess.run([sys.executable, f"{BASE}/tabel2_excel.py", OUT_DIR], check=True)
