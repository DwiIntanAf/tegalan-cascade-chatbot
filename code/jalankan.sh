#!/usr/bin/env bash
# Menjalankan chatbot Cascaded MT-LLM Tegalan (15 skenario Tabel 2) di vast.ai.
#   bash jalankan.sh            persiapan (paket, model MT, cek token) lalu jalan di latar belakang
#   bash jalankan.sh --status   ringkasan progres
# Aman diulang: skenario/kasus yang sudah selesai dilewati, yang terputus dilanjutkan.
set -euo pipefail
cd "$(dirname "$0")"
DIR="$(pwd)"
LOG="$DIR/log_run.txt"
PIDF="$DIR/.jalan.pid"
VARIAN_LIST="${VARIAN_LIST:-Mix MixT1}"   # Mix = modul utama (15 skenario); MixT1 = ablasi ekspansi (9 skenario input Tegalan)

muat_rahasia() {
  if [ ! -f rahasia.env ]; then
    echo "GAGAL: rahasia.env belum ada. Salin dulu:  cp rahasia.env.contoh rahasia.env  lalu isi tokennya."; exit 1
  fi
  set -a; source <(sed 's/\r$//' rahasia.env); set +a
}

status() {
  for V in $VARIAN_LIST; do
    echo "== MT_VARIAN=$V"
    if [ -d "hasil/$V/gen" ]; then
      for f in hasil/$V/gen/S*.jsonl; do [ -e "$f" ] && printf "  %-28s %3s / 25\n" "$(basename "$f")" "$(grep -c . "$f")"; done
    else
      echo "  belum mulai"
    fi
    [ -f "hasil/$V/tabel/Tabel_2_Desain_Metrik_Evaluasi_15_Skenario.xlsx" ] && echo "  Tabel 2 Excel: hasil/$V/tabel/Tabel_2_Desain_Metrik_Evaluasi_15_Skenario.xlsx"
  done
  if [ -f "$PIDF" ] && kill -0 "$(cat "$PIDF")" 2>/dev/null; then echo "Proses masih berjalan (PID $(cat "$PIDF"))."; else echo "Tidak ada proses yang berjalan."; fi
}

latar() {
  muat_rahasia
  export CASCADE_BASE="$DIR" CASCADE_WORKER=all HF_HOME="${HF_HOME:-/workspace/.hf_cache}" TOKENIZERS_PARALLELISM=false
  mkdir -p hasil/_notebook
  echo "[$(date '+%F %T')] Mulai. Varian: $VARIAN_LIST"
  for V in $VARIAN_LIST; do
    echo "=================== [$(date '+%F %T')] MT_VARIAN=$V ==================="
    if ! MT_VARIAN="$V" jupyter nbconvert --to notebook --execute Cascade_MT_LLM_Tegalan.ipynb \
         --output-dir hasil/_notebook --output "run_$V" \
         --ExecutePreprocessor.timeout=-1 --ExecutePreprocessor.kernel_name=python3; then
      echo "[$(date '+%F %T')] GAGAL pada MT_VARIAN=$V. Lihat pesan error di atas dan hasil/_notebook/run_$V.ipynb."
      echo "Perbaiki penyebabnya lalu jalankan lagi: bash jalankan.sh"
      rm -f "$PIDF"; exit 1
    fi
    echo "[$(date '+%F %T')] MT_VARIAN=$V selesai."
  done
  rm -f "$PIDF"
  echo "[$(date '+%F %T')] Selesai. Ringkasan:"
  status
  echo "Kemas hasil dengan: bash kemas_hasil.sh"
}

if [ "${1:-}" = "--status" ]; then status; exit 0; fi
if [ "${1:-}" = "--latar" ]; then latar; exit 0; fi

if [ -f "$PIDF" ] && kill -0 "$(cat "$PIDF")" 2>/dev/null; then
  echo "Sudah berjalan (PID $(cat "$PIDF")). Pantau: tail -f log_run.txt   |   progres: bash jalankan.sh --status"; exit 0
fi

echo "=== [1/4] Rahasia (rahasia.env) ==="
muat_rahasia
echo "JALANKAN_GPT_FT=${JALANKAN_GPT_FT:-0}"

echo "=== [2/4] Memasang paket Python ==="
python -m pip install -q -r requirements.txt

echo "=== [3/4] Model MT NLLB (dari NMT_V2_VASTAI) ==="
if [ ! -f model_mt/korpus_v2/models/korpus_v2_nllb_Mix_bidi_s42/model.safetensors ] || \
   [ ! -f model_mt/korpus_v2/models/korpus_v2_nllb_MixT1_bidi_s42/model.safetensors ]; then
  TAR="$(ls -1 model_v2_*.tar ../NMT_V2_VASTAI/model_v2_*.tar 2>/dev/null | head -1 || true)"
  if [ -z "$TAR" ]; then
    echo "GAGAL: file model_v2_*.tar tidak ditemukan di folder ini maupun di ../NMT_V2_VASTAI/."
    echo "Unggah folder NMT_Cascade lengkap (termasuk NMT_V2_VASTAI/model_v2_20261215_2142.tar)."; exit 1
  fi
  echo "Mengekstrak $TAR -> model_mt/ (sekitar 5 GB, beberapa menit)"
  mkdir -p model_mt && tar -xf "$TAR" -C model_mt
fi
ls -1 model_mt/korpus_v2/models/

echo "=== [4/4] Pemeriksaan awal (GPU, model MT, akses Hugging Face & OpenAI) ==="
export CASCADE_BASE="$DIR" HF_HOME="${HF_HOME:-/workspace/.hf_cache}"
python cek_awal.py

nohup bash "$0" --latar > "$LOG" 2>&1 &
echo $! > "$PIDF"
echo
echo "Berjalan di latar belakang (PID $(cat "$PIDF")). Terminal dan browser boleh ditutup."
echo "Pantau log : tail -f log_run.txt"
echo "Progres    : bash jalankan.sh --status"
