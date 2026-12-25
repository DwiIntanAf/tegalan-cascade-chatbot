import pandas as pd, numpy as np, json
from pathlib import Path
from scipy.stats import spearmanr
CB = Path(".")
TAB = CB / "hasil" / "Mix" / "tabel"

t2 = pd.read_csv(TAB / "T2_metrik_otomatis.csv").set_index("NO")
pk = pd.read_csv(TAB / "per_kasus.csv")
kunci = pd.read_csv(CB / "human" / "Mix" / "kunci_human.csv")
for p in (1, 2):
    kunci["h%d" % p] = pd.to_numeric(pd.read_excel(
        CB / "human" / "Mix" / ("Lembar_Human_Penilai_%d.xlsx" % p), sheet_name="Penilaian")["skor(1-5)"],
        errors="coerce")
kunci["h"] = (kunci.h1 + kunci.h2) / 2
TEG = [n for n in t2.index if t2.loc[n, "Input Bahasa"] == "Tegalan"]

m = kunci.merge(pk, left_on=["skenario", "id"], right_on=["no", "id"])
m["rl_out"] = np.where(m.skenario.isin(TEG), m.rougeL, m.rougeL_ind)
m["kata"] = m.jawaban.astype(str).str.split().str.len()

def sp(a, b): 
    r = spearmanr(a, b, nan_policy="omit"); return r.correlation, r.pvalue

def partial_spearman(x, y, z):
    """Spearman parsial: korelasi Pearson atas residu regresi peringkat."""
    d = pd.DataFrame({"x": x, "y": y, "z": z}).dropna()
    rx, ry, rz = (d[c].rank().values for c in ("x", "y", "z"))
    def resid(v):
        A = np.column_stack([np.ones(len(rz)), rz])
        return v - A @ np.linalg.lstsq(A, v, rcond=None)[0]
    ex, ey = resid(rx), resid(ry)
    n = len(d); r = np.corrcoef(ex, ey)[0, 1]
    # uji t dengan df = n - 3 (satu kovariat)
    from scipy.stats import t as tdist
    tv = r * np.sqrt((n - 3) / max(1e-12, 1 - r ** 2))
    return r, 2 * tdist.sf(abs(tv), n - 3), n

out = {}
out["rho_rl_h"] = sp(m.rl_out, m.h)
out["rho_faith_h"] = sp(m.faith, m.h)
out["rho_kata_h"] = sp(m.kata, m.h)
out["rho_kata_rl"] = sp(m.kata, m.rl_out)
out["partial_rl_h_given_kata"] = partial_spearman(m.rl_out, m.h, m.kata)
out["partial_faith_h_given_kata"] = partial_spearman(m.faith, m.h, m.kata)

mt = m[m.skenario.isin(TEG)]
out["teg_rho_rl_h"] = sp(mt.rl_out, mt.h)
out["teg_partial_rl_h_given_kata"] = partial_spearman(mt.rl_out, mt.h, mt.kata)
out["teg_rho_kata_h"] = sp(mt.kata, mt.h)

# ---- kekerasan penilai
out["mean_r1"], out["mean_r2"] = float(kunci.h1.mean()), float(kunci.h2.mean())
out["sd_r1"], out["sd_r2"] = float(kunci.h1.std()), float(kunci.h2.std())
out["rho_r1_r2"] = sp(kunci.h1, kunci.h2)
# z-skor per penilai lalu rata-rata
k = kunci.copy()
for p in (1, 2):
    k["z%d" % p] = (k["h%d" % p] - k["h%d" % p].mean()) / k["h%d" % p].std()
k["hz"] = (k.z1 + k.z2) / 2
m2 = k.merge(pk, left_on=["skenario", "id"], right_on=["no", "id"])
m2["rl_out"] = np.where(m2.skenario.isin(TEG), m2.rougeL, m2.rougeL_ind)
m2["kata"] = m2.jawaban.astype(str).str.split().str.len()
out["rho_rl_hz"] = sp(m2.rl_out, m2.hz)
out["partial_rl_hz_given_kata"] = partial_spearman(m2.rl_out, m2.hz, m2.kata)
out["rho_rl_h1"] = sp(m2.rl_out, m2.h1)
out["rho_rl_h2"] = sp(m2.rl_out, m2.h2)
out["rho_faith_h1"] = sp(m2.faith, m2.h1)
out["rho_faith_h2"] = sp(m2.faith, m2.h2)

# selisih Tegalan vs Indonesia per penilai (klaim inti)
per = k.groupby("skenario")[["h1", "h2", "hz"]].mean()
tg = [n for n in per.index if n in TEG]; idn = [n for n in per.index if n not in TEG]
for c in ("h1", "h2", "hz"):
    out["gap_" + c] = (float(per.loc[tg, c].mean()), float(per.loc[idn, c].mean()))

json.dump(out, open("hasil_r2r3.json", "w"), indent=1, default=float)
for key, v in out.items():
    print("%-32s %s" % (key, v))
