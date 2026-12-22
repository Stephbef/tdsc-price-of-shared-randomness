"""Build the single autonomous runner run_tdsc_n1_e8.sh (E8), payload embedded, SHA-checked.
Separate package folder TDSC_N1_E8; nothing deleted; nohup; one command for the PI.
python3 tools/build_sh_e8.py <out.sh>"""
import base64, hashlib, io, os, sys, tarfile
PKG = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EXCLUDE_DIRS = {"results", "__pycache__", ".pylib", "tests"}

TEMPLATE = r'''#!/usr/bin/env bash
# =============================================================================
# TDSC N1 — v3.0 runner for E8 (attack on vLLM's current hash-derived seeded Gumbel noise)
# Usage (one line, from the server's Downloads directory):
#   cd /data/home/202614080113/Downloads && bash tdsc/run_tdsc_n1_e8.sh e8
# Smoke (no models, a few minutes):  bash tdsc/run_tdsc_n1_e8.sh e8test
# Separate package folder (TDSC_N1_E8); v1.3 and v2.0 runs are untouched.
# Verifies its embedded payload, refuses to start if another TDSC/B3 run is active,
# relaunches with nohup. Nothing is deleted: an existing different folder is renamed _old_<date>.
# =============================================================================
set -u
MODE="${1:-e8}"
BASE="$(pwd)"
SELF="$(readlink -f "$0")"
SCRIPT_SHA="@@SCRIPT_SHA@@"
PAYLOAD_SHA="@@PAYLOAD_SHA@@"
PKG="$BASE/TDSC_N1_E8"
LOG="$BASE/tdsc_n1e8_${MODE}.log"
payload() { sed -n '/^__PAYLOAD_BELOW__$/,$p' "$SELF" | tail -n +2 | base64 -d; }

if [ "${TDSC_N1_BG:-0}" != "1" ]; then
  case "$MODE" in e8|e8test) ;; *) echo "Usage: bash run_tdsc_n1_e8.sh e8|e8test"; exit 1;; esac
  if [ "$MODE" = "e8" ] && [ ! -d "$BASE/B3_run/models" ]; then echo "ERREUR: $BASE/B3_run/models introuvable. Lancer depuis Downloads/."; exit 1; fi
  if pgrep -f "python[0-9.]* .*TDSC_N1(_E6|_E8)?/run_all\.py" >/dev/null 2>&1 || pgrep -f "python[0-9.]* .*-m n1\.run_e8" >/dev/null 2>&1 || pgrep -f "python[0-9.]* .*TDSC_N1_E8/.*run_e8" >/dev/null 2>&1; then echo "ERREUR: une exécution TDSC N1 (v1.3, v2.0 ou E8) tourne déjà (pgrep)."; exit 1; fi
  if pgrep -f "python[0-9.]* .*(B3_run|diag_eager)" >/dev/null 2>&1 || pgrep -f "bash .*run_all3\.sh" >/dev/null 2>&1; then echo "ERREUR: une exécution B3 tourne encore (pgrep)."; exit 1; fi
  GOTS="$(grep -v '^SCRIPT_SHA=' "$SELF" | sha256sum | cut -d' ' -f1)"
  if [ "$GOTS" != "$SCRIPT_SHA" ]; then echo "ERREUR: empreinte du fichier invalide ($GOTS != $SCRIPT_SHA)."; exit 1; fi
  GOT="$(payload | sha256sum | cut -d' ' -f1)"
  if [ "$GOT" != "$PAYLOAD_SHA" ]; then echo "ERREUR: empreinte du contenu invalide ($GOT != $PAYLOAD_SHA)."; exit 1; fi
  echo "Contenu vérifié (SHA-256 $PAYLOAD_SHA). Lancement en arrière-plan..."
  [ -f "$LOG" ] && mv "$LOG" "${LOG%.log}_old_$(date +%Y%m%d_%H%M%S).log"
  TDSC_N1_BG=1 nohup bash "$SELF" "$MODE" >> "$LOG" 2>&1 &
  sleep 8; head -n 40 "$LOG"
  echo "------------------------------------------------------------------"
  echo "Suivre l'exécution :  tail -f $LOG"
  exit 0
fi

echo "===== TDSC N1 v3.0 (E8) $MODE — start $(date '+%F %T') ====="
export USE_TF=0 USE_TORCH=1 USE_FLAX=0 USE_JAX=0
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=4 PYTHONUNBUFFERED=1
unset PYTHONNOUSERSITE
PY="${TDSC_PYTHON:-python3}"

if [ -d "$PKG" ] && [ "$(cat "$PKG/.payload_sha" 2>/dev/null)" = "$PAYLOAD_SHA" ]; then
  echo "[pkg] TDSC_N1_E8 already extracted from this payload: resume"
else
  if [ -d "$PKG" ]; then mv "$PKG" "${PKG}_old_$(date +%Y%m%d_%H%M%S)"; echo "[pkg] previous TDSC_N1_E8 renamed"; fi
  mkdir -p "$PKG" && payload | tar xzf - -C "$PKG" && echo "$PAYLOAD_SHA" > "$PKG/.payload_sha"
  echo "[pkg] extracted to $PKG"
fi
cd "$PKG" || exit 1

if [ "$MODE" = "e8test" ]; then
  echo "[e8test] self-contained synthetic smoke (no models)"
  $PY -m n1.run_e8 --mode e8test --out "$PKG/results/e8test" --synth; RC=$?
else
  # frozen transformers 4.57.6 stack (same as v1.3/v2.0; B3 folders only read)
  check_env() { PYTHONPATH="$1:$PKG" $PY -c "import transformers,tokenizers,torch,safetensors; assert transformers.__version__=='4.57.6', transformers.__version__; print('env ok')" 2>&1; }
  LIB=""
  if [ -d "$PKG/.pylib/cp310" ] && check_env "$PKG/.pylib/cp310" | grep -q "env ok"; then LIB="$PKG/.pylib/cp310"; fi
  if [ -z "$LIB" ]; then for cand in "$BASE/B3_run3/.pylib/cp310" "$BASE/B3_run2/.pylib/cp310" "$BASE/B3_run/.pylib/cp310"; do
    if [ -d "$cand" ] && check_env "$cand" | grep -q "env ok"; then mkdir -p "$PKG/.pylib" && cp -r "$cand" "$PKG/.pylib/cp310" && LIB="$PKG/.pylib/cp310" && echo "[env] copied $cand"; break; fi; done; fi
  if [ -z "$LIB" ] && check_env "" | grep -q "env ok"; then LIB=""; echo "[env] system site-packages provide the frozen stack"; fi
  if [ -n "$LIB" ]; then export PYTHONPATH="$LIB:$PKG"; else export PYTHONPATH="$PKG"; fi
  check_env "${LIB:-}" || { echo "ERREUR: environnement Python introuvable (transformers 4.57.6)."; exit 1; }
  command -v nvidia-smi >/dev/null && nvidia-smi --query-gpu=index,name,memory.used,memory.total --format=csv
  # 3b. PRE-FLIGHT: run the real code path with stub models (CPU, seconds, no weights).
  #     Catches missing names / wrong signatures BEFORE a GPU run is started.
  echo "[preflight] exercising the real code path with stub models"
  PRE_OUT="$($PY "$PKG/tools/test_e8_dryrun.py" 2>&1)"; PRE_RC=$?
  echo "$PRE_OUT" | tail -5
  if [ $PRE_RC -ne 0 ]; then
    echo "ERREUR: le pré-vol a échoué (code $PRE_RC) — le chemin réel est cassé, rien n'est lancé sur GPU."; RC=2
  else
    CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}" $PY -m n1.run_e8 --mode e8 --base "$BASE" --out "$PKG/results/e8"; RC=$?
  fi
fi
echo "[run] exit code $RC"

ARCH="$BASE/results_tdsc_n1e8_${MODE}.tar.gz"
[ -f "$ARCH" ] && mv "$ARCH" "${ARCH%.tar.gz}_old_$(date +%Y%m%d_%H%M%S).tar.gz"
tar czf "$ARCH" -C "$PKG" "results/$MODE" PREREGISTRATION_E8.md configs .payload_sha 2>/dev/null && sha256sum "$ARCH" | tee "$ARCH.sha256"
cp "$LOG" "$BASE/tdsc_n1e8_${MODE}_final.log" 2>/dev/null || true
echo "===== TDSC N1 v3.0 (E8) $MODE — end $(date '+%F %T') (rc=$RC) ====="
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
                p = os.path.join(d, fn); arc = os.path.relpath(p, PKG)
                ti = tar.gettarinfo(p, arcname=arc); ti.mtime, ti.uid, ti.gid, ti.uname, ti.gname = 0, 0, 0, "", ""
                with open(p, "rb") as f: tar.addfile(ti, f)
    data = buf.getvalue(); sha = hashlib.sha256(data).hexdigest()
    b64 = base64.encodebytes(data).decode("ascii")
    body = TEMPLATE.replace("@@PAYLOAD_SHA@@", sha) + b64
    no_script = "\n".join(l for l in body.split("\n") if not l.startswith("SCRIPT_SHA="))
    script_sha = hashlib.sha256(no_script.encode("utf-8")).hexdigest()
    body = body.replace("@@SCRIPT_SHA@@", script_sha)
    with open(out, "w", newline="\n") as f: f.write(body)
    os.chmod(out, 0o755)
    full = hashlib.sha256(open(out, "rb").read()).hexdigest()
    open(out + ".sha256", "w").write(f"{full}  {os.path.basename(out)}\n")
    print(f"{out}: payload {len(data)} bytes, payload sha256 {sha}, script sha256 {script_sha}, file sha256 {full}")

if __name__ == "__main__":
    main(sys.argv[1])
