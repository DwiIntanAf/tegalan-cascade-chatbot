# Uji: apakah versi transformers menjelaskan degenerasi pada run asli?
# Memakai jalur yang setia pada kode asli: kalimat diurutkan menurut panjang, batch 16, padding.
import json, re, collections, torch, transformers
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
print("transformers", transformers.__version__, "| torch", torch.__version__, flush=True)
CACHE = "."
M = "mt_model/korpus_v2/models/korpus_v2_nllb_Mix_bidi_s42"
_tok = lambda s: re.findall(r"\w+", s.lower())
def degen(t):
    w = _tok(t)
    if len(w) < 3: return False
    g = collections.Counter(tuple(w[i:i+3]) for i in range(len(w)-2))
    return g.most_common(1)[0][1] >= 3

c = json.load(open(CACHE, encoding="utf-8"))
ind2teg = {k[8:]: v for k, v in c.items() if k.startswith("ind2teg|")}
rusak = [k for k, v in ind2teg.items() if degen(v)]
print("masukan yang dulu rusak:", len(rusak), "dari", len(ind2teg), flush=True)

tok = AutoTokenizer.from_pretrained(M); tok.src_lang = "ind_Latn"
model = AutoModelForSeq2SeqLM.from_pretrained(M, torch_dtype=torch.float32).eval()
torch.set_num_threads(4)
BOS = tok.convert_tokens_to_ids("jav_Latn")

hasil = {}
urut = sorted(rusak, key=len)                      # seperti kode asli
for b in range(0, len(urut), 16):
    kal = urut[b:b+16]
    enc = tok(kal, return_tensors="pt", padding=True, truncation=True, max_length=256)
    with torch.no_grad():
        g = model.generate(**enc, forced_bos_token_id=BOS, num_beams=4, max_length=256)
    for k, h in zip(kal, tok.batch_decode(g, skip_special_tokens=True)):
        hasil[k] = h.strip()
    print("  batch", b//16 + 1, "selesai", flush=True)

masih = [k for k in hasil if degen(hasil[k])]
print()
print("HASIL: dari %d masukan yang dulu terdegenerasi, sekarang terdegenerasi %d (%.0f%%)"
      % (len(hasil), len(masih), 100*len(masih)/len(hasil)))
json.dump({"versi": transformers.__version__, "hasil": hasil, "masih_rusak": masih},
          open("uji_versi_hasil.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
for k in urut[:3]:
    print(); print("IN   :", k[:110]); print("DULU :", ind2teg[k][:110]); print("SEKRG:", hasil[k][:110])
