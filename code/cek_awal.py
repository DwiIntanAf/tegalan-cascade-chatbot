"""Pemeriksaan sebelum run panjang (dipanggil jalankan.sh). Gagal cepat jika ada yang kurang."""
import os, sys, csv

BASE = os.environ.get("CASCADE_BASE", os.path.dirname(os.path.abspath(__file__)))
gagal = []

def ok(msg): print("  OK  ", msg)
def salah(msg): print("  GAGAL", msg); gagal.append(msg)

# 1. GPU
import torch
if not torch.cuda.is_available():
    salah("GPU CUDA tidak terdeteksi")
else:
    p = torch.cuda.get_device_properties(0); gb = p.total_memory / 1024 ** 3
    (ok if gb >= 20 else salah)(f"GPU {p.name} {gb:.0f} GB (butuh >= 20 GB)")
    if torch.cuda.device_count() > 1:
        print("  info  ada", torch.cuda.device_count(), "GPU; hanya GPU 0 yang dipakai")

# 2. Model MT dan data
for v in ["Mix", "MixT1"]:
    d = f"{BASE}/model_mt/korpus_v2/models/korpus_v2_nllb_{v}_bidi_s42"
    f = f"{d}/model.safetensors"
    if os.path.isfile(f) and os.path.getsize(f) > 2_000_000_000 and os.path.isfile(f"{d}/tokenizer.json"):
        ok(f"model MT {v}: {os.path.getsize(f) / 1e9:.2f} GB")
    else:
        salah(f"model MT {v} tidak lengkap di {d}")
for nama, n_min in [("benchmark_chatbot.csv", 25), ("fewshot_chatbot.csv", 8), ("adaptasi_chatbot.csv", 10)]:
    with open(f"{BASE}/data/{nama}", encoding="utf-8") as fh:
        n = sum(1 for _ in csv.DictReader(fh))
    (ok if n >= n_min else salah)(f"data/{nama}: {n} baris")
    if nama == "adaptasi_chatbot.csv" and n < 100:
        print(f"  info  data adaptasi baru {n} baris (target >= 200). Skenario Adapted tetap jalan, tetapi lemah.")
(ok if os.path.isfile(f"{BASE}/data/templat_Tabel2.xlsx") else salah)("data/templat_Tabel2.xlsx")
(ok if os.path.isfile(f"{BASE}/tabel2_excel.py") else salah)("tabel2_excel.py")

# 3. Hugging Face (model gated)
tok = os.environ.get("HF_TOKEN", "").strip()
if not tok:
    salah("HF_TOKEN kosong di rahasia.env")
else:
    from huggingface_hub import hf_hub_download
    for repo in ["meta-llama/Meta-Llama-3-8B-Instruct", "google/gemma-2-9b-it"]:
        try:
            hf_hub_download(repo, "config.json", token=tok); ok(f"akses Hugging Face {repo}")
        except Exception as e:
            salah(f"akses Hugging Face {repo}: {type(e).__name__} (setujui lisensi model di halaman Hugging Face-nya)")

# 4. OpenAI (GPT-4o + juri faithfulness)
key = os.environ.get("OPENAI_API_KEY", "").strip()
if not key:
    salah("OPENAI_API_KEY kosong di rahasia.env (dibutuhkan GPT-4o dan RAGAS Faithfulness)")
else:
    from openai import OpenAI
    cl = OpenAI(api_key=key)
    for m in ["gpt-4o-2024-08-06", "gpt-4o-mini"]:
        try:
            cl.models.retrieve(m); ok(f"akses OpenAI {m}")
        except Exception as e:
            salah(f"akses OpenAI {m}: {type(e).__name__}: {str(e)[:100]}")
print("  info  skenario 13 dan 15 (GPT-4o fine-tuned) tidak dijalankan: layanan fine-tuning OpenAI ditutup 15 Des 2026")

# 5. Ruang disk untuk cache model LLM (+- 35 GB)
import shutil
hf_home = os.environ.get("HF_HOME", os.path.expanduser("~/.cache/huggingface"))
os.makedirs(hf_home, exist_ok=True)
free = shutil.disk_usage(hf_home).free / 1e9
(ok if free >= 45 else salah)(f"ruang kosong {free:.0f} GB di {hf_home} (butuh >= 45 GB)")

if gagal:
    print(f"\n{len(gagal)} pemeriksaan GAGAL. Perbaiki dulu, lalu jalankan lagi: bash jalankan.sh")
    sys.exit(1)
print("\nSemua pemeriksaan lolos.")
