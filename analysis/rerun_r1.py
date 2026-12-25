# R1: terjemah ulang jawaban Indonesia ke Tegalan dengan kendala repetisi.
# Tidak melatih ulang apa pun; hanya mengganti parameter decoding pada modul MT yang sama.
import json, os, re, sys, time, glob
import torch
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

GEN = "."
BENCH = "."
MODEL = "mt_model/korpus_v2/models/korpus_v2_nllb_Mix_bidi_s42"
OUT = "r1_hasil.json"
CACHE = "r1_cache.json"
_SPLIT = re.compile(r"(?<=[.!?])\s+(?=[\"'A-ZÀ-Ý0-9(])")
_tok = lambda s: re.findall(r"\w+", s.lower())

def rouge_l(h, r):
    a, b = _tok(h), _tok(r)
    if not a or not b: return 0.0
    dp = [0]*(len(b)+1)
    for x in a:
        prev = 0
        for j, y in enumerate(b, 1):
            cur = dp[j]; dp[j] = prev+1 if x == y else max(dp[j], dp[j-1]); prev = cur
    lcs = dp[-1]
    if lcs == 0: return 0.0
    p, rc = lcs/len(a), lcs/len(b)
    return 100*2*p*rc/(p+rc)

def degen(t):                      # trigram kata muncul >= 3 kali
    w = _tok(t)
    if len(w) < 3: return False
    from collections import Counter
    g = Counter(tuple(w[i:i+3]) for i in range(len(w)-2))
    return g.most_common(1)[0][1] >= 3

import csv
ref = {}
with open(BENCH, encoding="utf-8") as f:
    for row in csv.DictReader(f): ref[row["id"]] = row["jawab_teg"]

KONDISI = {
    "A_baseline":   dict(num_beams=4),
    "B_norepeat3":  dict(num_beams=4, no_repeat_ngram_size=3),
    "C_penalty12":  dict(num_beams=4, repetition_penalty=1.2),
    "D_gabungan":   dict(num_beams=4, no_repeat_ngram_size=3, repetition_penalty=1.1),
}
torch.set_num_threads(os.cpu_count() or 4)
print("memuat model... threads =", torch.get_num_threads(), flush=True)
tok = AutoTokenizer.from_pretrained(MODEL)
model = AutoModelForSeq2SeqLM.from_pretrained(MODEL); model.eval()
BOS = tok.convert_tokens_to_ids("jav_Latn")
cache = {}
if os.path.exists(CACHE):
    cache = {tuple(k.split("\u0000", 1)): v for k, v in json.load(open(CACHE, encoding="utf-8")).items()}
    print("cache dimuat:", len(cache), "kalimat", flush=True)
_simpan_n = [0]
def simpan_cache():
    json.dump({"\u0000".join(k): v for k, v in cache.items()}, open(CACHE, "w", encoding="utf-8"), ensure_ascii=False)

def terjemah(teks, kond, kwargs):
    kal = [k for k in _SPLIT.split(teks.strip()) if k.strip()] or [teks.strip()]
    baru = [k for k in kal if (kond, k) not in cache]
    if baru:                                   # satu panggilan generate untuk semua kalimat baru
        tok.src_lang = "ind_Latn"
        enc = tok(baru, return_tensors="pt", padding=True, truncation=True, max_length=256)
        with torch.no_grad():
            g = model.generate(**enc, forced_bos_token_id=BOS, max_length=256, **kwargs)
        for k, h in zip(baru, tok.batch_decode(g, skip_special_tokens=True)):
            cache[(kond, k)] = h.strip()
        _simpan_n[0] += len(baru)
        if _simpan_n[0] >= 20:                 # titik aman setiap 20 kalimat baru
            simpan_cache(); _simpan_n[0] = 0
    return " ".join(cache[(kond, k)] for k in kal)

baris = []
files = sorted(glob.glob(os.path.join(GEN, "S*.jsonl")))
t0 = time.time()
for fp in files:
    recs = [json.loads(l) for l in open(fp, encoding="utf-8") if l.strip()]
    if not recs or recs[0].get("input") != "teg": continue
    no = recs[0]["no"]
    print("S%02d (%s, %s) %d kasus  [%.0f dtk]" % (no, recs[0]["llm"], recs[0]["strategi"], len(recs), time.time()-t0), flush=True)
    for rec in recs:
        for kond, kwargs in KONDISI.items():
            hyp = terjemah(rec["a_ind"], kond, kwargs)
            baris.append(dict(no=no, llm=recs[0]["llm"], strategi=recs[0]["strategi"], id=rec["id"], kondisi=kond,
                              kata=len(_tok(hyp)), degen=degen(hyp), rougeL=round(rouge_l(hyp, ref[rec["id"]]), 2),
                              teks=hyp))
        # pembanding: keluaran tersimpan dari run asli
        a = rec.get("a_teg", "")
        baris.append(dict(no=no, llm=recs[0]["llm"], strategi=recs[0]["strategi"], id=rec["id"], kondisi="Z_tersimpan",
                          kata=len(_tok(a)), degen=degen(a), rougeL=round(rouge_l(a, ref[rec["id"]]), 2), teks=a))
    json.dump(baris, open(OUT, "w", encoding="utf-8"), ensure_ascii=False)
simpan_cache()
json.dump(baris, open(OUT, "w", encoding="utf-8"), ensure_ascii=False)
print("selesai:", len(baris), "baris,", int(time.time()-t0), "detik ->", OUT)
