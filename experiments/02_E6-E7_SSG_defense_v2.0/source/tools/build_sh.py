"""Build the single autonomous installer/runner `run_tdsc_n1.sh` with the package embedded
(base64 tar.gz) and its SHA-256 checked at launch.

python3 tools/build_sh.py <out.sh>
"""
import base64
import hashlib
import io
import os
import sys
import tarfile

PKG = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EXCLUDE_DIRS = {"results", "__pycache__", ".pylib", "tests"}

TEMPLATE = r'''#!/usr/bin/env bash
# =============================================================================
# TDSC N1 — v2.0 runner for E6 (SSG defence) and E7 (seeded-sampler emulation)
# Usage (one line, from the server's Downloads directory):
#   cd /data/home/202614080113/Downloads && bash tdsc/run_tdsc_n1_e6.sh e6
# Separate package folder (TDSC_N1_E6), logs and archives: the frozen v1.3 run (TDSC_N1) is untouched.
# The script verifies its embedded payload, refuses to start if another run is active,
# relaunches itself with nohup, and prints the log head and the tail -f command.
# Nothing is ever deleted: an existing different TDSC_N1_E6 folder is renamed _old_<date>.
# =============================================================================
set -u
MODE="${1:-e6}"
BASE="$(pwd)"
SELF="$(readlink -f "$0")"
SCRIPT_SHA="@@SCRIPT_SHA@@"
PAYLOAD_SHA="@@PAYLOAD_SHA@@"
PKG="$BASE/TDSC_N1_E6"
LOG="$BASE/tdsc_n1e6_${MODE}.log"

payload() { sed -n '/^__PAYLOAD_BELOW__$/,$p' "$SELF" | tail -n +2 | base64 -d; }

if [ "${TDSC_N1_BG:-0}" != "1" ]; then
  case "$MODE" in e6|e6test) ;; *) echo "Usage: bash run_tdsc_n1_e6.sh e6"; exit 1;; esac
  if [ ! -d "$BASE/B3_run/models" ]; then echo "ERREUR: $BASE/B3_run/models introuvable. Lancer depuis Downloads/."; exit 1; fi
  if pgrep -f "python[0-9.]* .*TDSC_N1(_E6)?/run_all.py" >/dev/null 2>&1; then echo "ERREUR: une exécution TDSC N1 (v1.3 ou v2.0) tourne déjà (pgrep)."; exit 1; fi
  if pgrep -f "python[0-9.]* .*(B3_run|diag_eager)" >/dev/null 2>&1 || pgrep -f "bash .*run_all3\.sh" >/dev/null 2>&1; then echo "ERREUR: une exécution B3 tourne encore (pgrep)."; exit 1; fi
  GOTS="$(grep -v '^SCRIPT_SHA=' "$SELF" | sha256sum | cut -d' ' -f1)"
  if [ "$GOTS" != "$SCRIPT_SHA" ]; then echo "ERREUR: empreinte du fichier invalide ($GOTS != $SCRIPT_SHA). Fichier modifié ou corrompu au dépôt ?"; exit 1; fi
  GOT="$(payload | sha256sum | cut -d' ' -f1)"
  if [ "$GOT" != "$PAYLOAD_SHA" ]; then echo "ERREUR: empreinte du contenu invalide ($GOT != $PAYLOAD_SHA). Fichier corrompu au dépôt ?"; exit 1; fi
  echo "Contenu vérifié (SHA-256 $PAYLOAD_SHA). Lancement en arrière-plan..."
  [ -f "$LOG" ] && mv "$LOG" "${LOG%.log}_old_$(date +%Y%m%d_%H%M%S).log"
  TDSC_N1_BG=1 nohup bash "$SELF" "$MODE" >> "$LOG" 2>&1 &
  sleep 8
  head -n 40 "$LOG"
  echo "------------------------------------------------------------------"
  echo "Suivre l'exécution :  tail -f $LOG"
  exit 0
fi

# ----------------------------------------------------------------------------- background part
echo "===== TDSC N1 v2.0 (E6/E7) $MODE — start $(date '+%F %T') ====="
export USE_TF=0 USE_TORCH=1 USE_FLAX=0 USE_JAX=0
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=4 PYTHONUNBUFFERED=1
unset PYTHONNOUSERSITE   # torch lives in ~/.local: never hide the user site
PY="${TDSC_PYTHON:-python3}"

# 1. extract the package (resume if the same payload is already there)
if [ -d "$PKG" ] && [ "$(cat "$PKG/.payload_sha" 2>/dev/null)" = "$PAYLOAD_SHA" ]; then
  echo "[pkg] TDSC_N1 already extracted from this payload: resume"
else
  if [ -d "$PKG" ]; then mv "$PKG" "${PKG}_old_$(date +%Y%m%d_%H%M%S)"; echo "[pkg] previous TDSC_N1 renamed"; fi
  mkdir -p "$PKG" && payload | tar xzf - -C "$PKG" && echo "$PAYLOAD_SHA" > "$PKG/.payload_sha"
  echo "[pkg] extracted to $PKG"
fi
cd "$PKG" || exit 1

# 2. python environment: frozen transformers 4.57.6 stack (copied, B3 folders are only read)
check_env() { PYTHONPATH="$1:$PKG" $PY -c "import transformers,tokenizers,torch,safetensors; assert transformers.__version__=='4.57.6', transformers.__version__; print('env ok', torch.__version__, transformers.__version__, tokenizers.__version__)" 2>&1; }
LIB=""
if [ -d "$PKG/.pylib/cp310" ] && check_env "$PKG/.pylib/cp310" | grep -q "env ok"; then LIB="$PKG/.pylib/cp310"; fi
if [ -z "$LIB" ]; then
  for cand in "$BASE/B3_run3/.pylib/cp310" "$BASE/B3_run2/.pylib/cp310" "$BASE/B3_run/.pylib/cp310"; do
    if [ -d "$cand" ] && check_env "$cand" | grep -q "env ok"; then
      mkdir -p "$PKG/.pylib" && cp -r "$cand" "$PKG/.pylib/cp310" && LIB="$PKG/.pylib/cp310" && echo "[env] copied $cand"; break
    fi
  done
fi
if [ -z "$LIB" ] && [ -d "$BASE/B3_run/wheels" ]; then
  echo "[env] installing the frozen stack from B3_run/wheels (offline)"
  $PY -m pip install --no-index --find-links "$BASE/B3_run/wheels" --target "$PKG/.pylib/cp310" \
      transformers==4.57.6 tokenizers==0.22.2 huggingface_hub==0.36.2 safetensors==0.8.0 && LIB="$PKG/.pylib/cp310"
fi
if [ -z "$LIB" ] && check_env "" | grep -q "env ok"; then LIB="$PKG/.pylib/none"; echo "[env] system site-packages already provide the frozen stack"; fi
if [ -z "$LIB" ]; then echo "ERREUR: environnement Python introuvable (transformers 4.57.6)."; exit 1; fi
export PYTHONPATH="$LIB:$PKG"
check_env "$LIB"

# 3. integrity of the model weights (run1 manifest), when available.
#    Robust to the manifest's path convention (relative to B3_run/ or to Downloads/, or absolute);
#    aborts only on a real checksum mismatch; checks run in 4 parallel processes.
if [ -f "$BASE/B3_run/MANIFEST.sha256" ] && [ "$MODE" != "e6test" ]; then
  SUB="$PKG/.manifest_subset"
  grep -E "Qwen2\.5-(0\.5B|1\.5B|7B)-Instruct|OLMo-2-1124-7B-Instruct" "$BASE/B3_run/MANIFEST.sha256" > "$SUB" || true
  if [ ! -s "$SUB" ]; then
    echo "[integrity] WARNING: no matching lines in MANIFEST.sha256 — check skipped"
  else
    INTEG_DONE=0
    for ROOT in "$BASE/B3_run" "$BASE" "/"; do
      ( cd "$ROOT" && split -n l/4 -d "$SUB" "$PKG/.msub_" && \
        for f in "$PKG"/.msub_*; do sha256sum -c "$f" > "$f.out" 2>&1 & done; wait )
      cat "$PKG"/.msub_*.out > "$PKG/.manifest_check.out" 2>/dev/null
      for f in "$PKG"/.msub_*; do mv "$f" "$PKG/.integ_old_$(basename "$f")_$(date +%s%N)" 2>/dev/null; done
      if grep -q ": FAILED$" "$PKG/.manifest_check.out"; then
        echo "ERREUR: empreintes des poids invalides :"; grep ": FAILED$" "$PKG/.manifest_check.out"; exit 3
      fi
      if ! grep -q "FAILED open or read\|No such file" "$PKG/.manifest_check.out"; then
        echo "[integrity] $(grep -c ': OK$' "$PKG/.manifest_check.out") weight files OK (root $ROOT)"; INTEG_DONE=1; break
      fi
    done
    [ "$INTEG_DONE" = "1" ] || echo "[integrity] WARNING: manifest paths not resolvable from B3_run/, Downloads/ or / — check skipped"
  fi
fi

# 4. hardware snapshot (and process limits, for diagnosis)
command -v nvidia-smi >/dev/null && nvidia-smi --query-gpu=index,name,memory.used,memory.total --format=csv
df -h "$BASE" | tail -1
echo "[limits] nproc=$(nproc 2>/dev/null) ulimit: $(ulimit -a 2>/dev/null | tr -s ' ' | tr '\n' ';')"
command -v free >/dev/null && free -g | head -2

# 5. run. The GPU workers are launched HERE, by bash (one process per GPU, staggered start),
#    never by a Python process that already holds CUDA/MKL state (cause of the 2026-12-17 16:51 crash).
start_worker() {  # $1 gpu (-1 = CPU) $2 tasks $3 out $4 --smoke|""
  local G="$1" T="$2" O="$3" S="$4" W="$1"; [ "$G" = "-1" ] && W=0
  if [ "$G" = "-1" ]; then
    $PY "$PKG/run_all.py" --mode "$MODE" --base "$BASE" --out "$O" --worker "$W" --tasks "$T" $S &
  else
    CUDA_VISIBLE_DEVICES="$G" $PY "$PKG/run_all.py" --mode "$MODE" --base "$BASE" --out "$O" --worker "$W" --tasks "$T" $S &
  fi
  LASTPID=$!
  echo "[workers] start worker $W (GPU $G, pid $LASTPID): $T $S"
}
wait_ready() {  # wait until the worker has imported torch and loaded its data (max 180 s), or died
  local W="$1" O="$2" P="$3" i=0; [ "$W" = "-1" ] && W=0
  while [ $i -lt 90 ]; do
    grep -q "worker $W on" "$O/logs/worker$W.log" 2>/dev/null && return 0
    kill -0 "$P" 2>/dev/null || return 0
    sleep 2; i=$((i+1))
  done
}
run_workers() {  # $1 out dir, $2 --smoke|""
  local O="$1" S="$2" fail=0 k rc
  local -a GS TS PS
  while read -r G T; do GS+=("$G"); TS+=("$T"); done < "$PKG/results/$MODE/worker_plan.txt"
  for k in "${!GS[@]}"; do
    start_worker "${GS[$k]}" "${TS[$k]}" "$O" "$S"; PS[$k]=$LASTPID
    wait_ready "${GS[$k]}" "$O" "${PS[$k]}"
  done
  for k in "${!GS[@]}"; do
    wait "${PS[$k]}"; rc=$?
    if [ $rc -ne 0 ]; then
      echo "[workers] worker on GPU ${GS[$k]} exited with code $rc; relaunched alone in 30 s (finished tasks are skipped)"
      sleep 30
      start_worker "${GS[$k]}" "${TS[$k]}" "$O" "$S"; wait "$LASTPID"; rc=$?
      if [ $rc -ne 0 ]; then echo "[workers] worker on GPU ${GS[$k]} failed twice (code $rc)"; fail=1; fi
    fi
  done
  return $fail
}

RC=0
$PY "$PKG/run_all.py" --mode "$MODE" --base "$BASE" --phase prep || RC=$?
if [ $RC -eq 0 ] && [ "$MODE" != "e6test" ]; then
  run_workers "$PKG/results/$MODE/smoke" "--smoke" || { RC=1; echo "[run] ABORT: smoke workers failed"; }
  if [ $RC -eq 0 ]; then $PY "$PKG/run_all.py" --mode "$MODE" --base "$BASE" --phase smoke_check || RC=$?; fi
fi
if [ $RC -eq 0 ]; then
  run_workers "$PKG/results/$MODE" "" || echo "[run] WARNING: some workers failed twice; the analysis reports missing tasks"
  $PY "$PKG/run_all.py" --mode "$MODE" --base "$BASE" --phase final || RC=$?
fi
echo "[run] exit code $RC"

# 6. archive of the results (always, even on failure, for diagnosis)
ARCH="$BASE/results_tdsc_n1e6_${MODE}.tar.gz"
[ -f "$ARCH" ] && mv "$ARCH" "${ARCH%.tar.gz}_old_$(date +%Y%m%d_%H%M%S).tar.gz"
tar czf "$ARCH" -C "$PKG" "results/$MODE" PREREGISTRATION_E6.md configs .payload_sha && sha256sum "$ARCH" | tee "$ARCH.sha256"
cp "$LOG" "$BASE/tdsc_n1e6_${MODE}_final.log" 2>/dev/null || true
echo "===== TDSC N1 v2.0 (E6/E7) $MODE — end $(date '+%F %T') (rc=$RC) ====="
echo "À rapatrier : $ARCH , $ARCH.sha256 et $LOG"
exit $RC
__PAYLOAD_BELOW__
'''


def main(out):
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz", format=tarfile.PAX_FORMAT) as tar:
        for d, dirs, files in os.walk(PKG):
            dirs[:] = sorted(x for x in dirs if x not in EXCLUDE_DIRS and not x.startswith("."))
            for fn in sorted(files):
                if fn.endswith((".pyc", ".sh")) or fn.startswith("."):
                    continue
                p = os.path.join(d, fn)
                arc = os.path.relpath(p, PKG)
                ti = tar.gettarinfo(p, arcname=arc)
                ti.mtime, ti.uid, ti.gid, ti.uname, ti.gname = 0, 0, 0, "", ""
                with open(p, "rb") as f:
                    tar.addfile(ti, f)
    data = buf.getvalue()
    sha = hashlib.sha256(data).hexdigest()
    b64 = base64.encodebytes(data).decode("ascii")
    body = TEMPLATE.replace("@@PAYLOAD_SHA@@", sha) + b64
    lines = body.split("\n")
    no_script_line = "\n".join(l for l in lines if not l.startswith("SCRIPT_SHA="))
    script_sha = hashlib.sha256(no_script_line.encode("utf-8")).hexdigest()
    body = body.replace("@@SCRIPT_SHA@@", script_sha)
    with open(out, "w", newline="\n") as f:
        f.write(body)
    os.chmod(out, 0o755)
    full = hashlib.sha256(open(out, "rb").read()).hexdigest()
    open(out + ".sha256", "w").write(f"{full}  {os.path.basename(out)}\n")
    print(f"{out}: payload {len(data)} bytes, payload sha256 {sha}, script sha256 {script_sha}, file sha256 {full}")


if __name__ == "__main__":
    main(sys.argv[1])
