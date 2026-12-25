"""Build the single autonomous runner run_tdsc_n1_e9.sh (E9), payload embedded (base64 tar.gz), SHA-256 checked at launch.

python3 tools/build_sh_e9.py <out.sh>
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
# TDSC N1 — v4.0 runner for E9 (shared sampling randomness with real drafters; PREREGISTRATION_E9.md)
# Usage (one line, from the server's Downloads directory):
#   cd /data/home/202614080113/Downloads && bash tdsc/run_tdsc_n1_e9.sh e9
# Optional check before (no model weights, under one minute):  bash tdsc/run_tdsc_n1_e9.sh e9test
# Resume after an interruption: the same command again (finished tasks and saved batches are kept).
# Separate package folder (TDSC_N1_E9), logs and archives: earlier runs (TDSC_N1, _E6, _E8) are untouched.
# The script verifies its embedded payload, refuses to start if another run is active, relaunches itself
# with nohup, and prints the log head and the tail -f command. Nothing is ever deleted: an existing
# different TDSC_N1_E9 folder is renamed _old_<date>.
# =============================================================================
set -u
MODE="${1:-e9}"
BASE="$(pwd)"
SELF="$(readlink -f "$0")"
SCRIPT_SHA="@@SCRIPT_SHA@@"
PAYLOAD_SHA="@@PAYLOAD_SHA@@"
PKG="$BASE/TDSC_N1_E9"
LOG="$BASE/tdsc_n1e9_${MODE}.log"

payload() { sed -n '/^__PAYLOAD_BELOW__$/,$p' "$SELF" | tail -n +2 | base64 -d; }

if [ "${TDSC_N1_BG:-0}" != "1" ]; then
  case "$MODE" in e9|e9test|e9cpu) ;; *) echo "Usage: bash run_tdsc_n1_e9.sh e9   (ou e9test : contrôle sans modèle)"; exit 1;; esac
  if [ "$MODE" != "e9test" ] && [ ! -d "$BASE/B3_run/models" ]; then echo "ERREUR: $BASE/B3_run/models introuvable. Lancer depuis Downloads/."; exit 1; fi
  if pgrep -f "python[0-9.]* .*TDSC_N1(_E6|_E8|_E9)?/run_(all|e9)\.py" >/dev/null 2>&1 || pgrep -f "python[0-9.]* .*n1\.run_e8" >/dev/null 2>&1; then echo "ERREUR: une exécution TDSC N1 tourne déjà (pgrep). Attendre sa fin, ou suivre son journal."; exit 1; fi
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
  echo "Suivre l'exécution    :  tail -f $LOG"
  echo "Durée prévue (après le test rapide sur les vrais modèles) :  grep FORECAST $LOG"
  echo "Résultat              :  grep -E 'H11|RUN COMPLETE|RUN INCOMPLETE|ERREUR|ABORT' $LOG"
  exit 0
fi

# ----------------------------------------------------------------------------- background part
echo "===== TDSC N1 v4.0 (E9) $MODE — start $(date '+%F %T') ====="
export USE_TF=0 USE_TORCH=1 USE_FLAX=0 USE_JAX=0
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=4 PYTHONUNBUFFERED=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
unset PYTHONNOUSERSITE   # torch lives in ~/.local: never hide the user site
PY="${TDSC_PYTHON:-python3}"

# 1. extract the package (resume if the same payload is already there)
if [ -d "$PKG" ] && [ "$(cat "$PKG/.payload_sha" 2>/dev/null)" = "$PAYLOAD_SHA" ]; then
  echo "[pkg] TDSC_N1_E9 already extracted from this payload: resume"
else
  if [ -d "$PKG" ]; then mv "$PKG" "${PKG}_old_$(date +%Y%m%d_%H%M%S)"; echo "[pkg] previous TDSC_N1_E9 renamed"; fi
  mkdir -p "$PKG" && payload | tar xzf - -C "$PKG" && echo "$PAYLOAD_SHA" > "$PKG/.payload_sha"
  echo "[pkg] extracted to $PKG"
fi
cd "$PKG" || exit 1

# 2. python environment: frozen transformers 4.57.6 stack (copied, B3 folders are only read)
check_env() { PYTHONPATH="$1:$PKG" $PY -c "import transformers,tokenizers,torch,safetensors; assert transformers.__version__=='4.57.6', transformers.__version__; print('env ok', torch.__version__, transformers.__version__, tokenizers.__version__)" 2>&1; }
LIB=""
if [ -d "$PKG/.pylib/cp310" ] && check_env "$PKG/.pylib/cp310" | grep -q "env ok"; then LIB="$PKG/.pylib/cp310"; fi
if [ -z "$LIB" ]; then
  for cand in "$BASE/TDSC_N1_E6/.pylib/cp310" "$BASE/TDSC_N1_E8/.pylib/cp310" "$BASE/TDSC_N1/.pylib/cp310" "$BASE/B3_run3/.pylib/cp310" "$BASE/B3_run2/.pylib/cp310" "$BASE/B3_run/.pylib/cp310"; do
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

# 3. integrity of the model weights (run1 manifest), when available. Aborts only on a real checksum mismatch.
if [ -f "$BASE/B3_run/MANIFEST.sha256" ] && [ "$MODE" = "e9" ]; then
  SUB="$PKG/.manifest_subset"
  grep -E "Qwen2\.5-(0\.5B|1\.5B|7B)-Instruct" "$BASE/B3_run/MANIFEST.sha256" > "$SUB" || true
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

# 4. hardware snapshot
command -v nvidia-smi >/dev/null && nvidia-smi --query-gpu=index,name,memory.used,memory.total --format=csv
df -h "$BASE" | tail -1
echo "[limits] nproc=$(nproc 2>/dev/null)"
command -v free >/dev/null && free -g | head -2

# 5. run. The GPU workers are launched HERE, by bash (one process per GPU, staggered start).
start_worker() {  # $1 gpu (-1 = CPU) $2 tasks $3 out $4 --smoke|""
  local G="$1" T="$2" O="$3" S="$4" W="$1"; [ "$G" = "-1" ] && W=0
  if [ "$G" = "-1" ]; then
    $PY "$PKG/run_e9.py" --mode "$MODE" --base "$BASE" --out "$O" --worker "$W" --tasks "$T" $S &
  else
    CUDA_VISIBLE_DEVICES="$G" $PY "$PKG/run_e9.py" --mode "$MODE" --base "$BASE" --out "$O" --worker "$W" --tasks "$T" $S &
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
      echo "[workers] worker on GPU ${GS[$k]} exited with code $rc; relaunched alone in 30 s (finished tasks and saved batches are kept)"
      sleep "${TDSC_RETRY_WAIT:-30}"
      start_worker "${GS[$k]}" "${TS[$k]}" "$O" "$S"; wait "$LASTPID"; rc=$?
      if [ $rc -ne 0 ]; then echo "[workers] worker on GPU ${GS[$k]} failed twice (code $rc)"; fail=1; fi
    fi
  done
  return $fail
}

RC=0
$PY "$PKG/run_e9.py" --mode "$MODE" --base "$BASE" --phase prep || RC=$?
if [ $RC -ne 0 ]; then echo "ERREUR: la préparation a échoué (code $RC) : tests à vérité connue ou contrôle des modèles. Rien n'a été lancé sur les cartes."; fi
if [ $RC -eq 0 ] && [ "$MODE" != "e9test" ]; then
  run_workers "$PKG/results/$MODE/smoke" "--smoke" || { RC=1; echo "[run] ABORT: smoke workers failed"; }
  if [ $RC -eq 0 ]; then $PY "$PKG/run_e9.py" --mode "$MODE" --base "$BASE" --phase smoke_check || RC=$?; fi
  if [ $RC -eq 0 ]; then
    run_workers "$PKG/results/$MODE" "" || echo "[run] WARNING: a worker failed twice; the analysis reports what is missing"
    $PY "$PKG/run_e9.py" --mode "$MODE" --base "$BASE" --phase final || RC=$?
  fi
fi
echo "[run] exit code $RC"

# 6. archive of the results (always, even on failure, for diagnosis)
ARCH="$BASE/results_tdsc_n1e9_${MODE}.tar.gz"
[ -f "$ARCH" ] && mv "$ARCH" "${ARCH%.tar.gz}_old_$(date +%Y%m%d_%H%M%S).tar.gz"
tar czf "$ARCH" -C "$PKG" "results/$MODE" PREREGISTRATION_E9.md configs .payload_sha && sha256sum "$ARCH" | tee "$ARCH.sha256"
cp "$LOG" "$BASE/tdsc_n1e9_${MODE}_final.log" 2>/dev/null || true
echo "===== TDSC N1 v4.0 (E9) $MODE — end $(date '+%F %T') (rc=$RC) ====="
if [ $RC -eq 5 ]; then echo "INCOMPLET : relancer la même commande pour reprendre."; fi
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
