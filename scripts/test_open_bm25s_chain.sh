#!/usr/bin/env bash
# test_open_bm25s chain (user-approved 2026-11-30): run the driver in mode test_seeds; if it exits 0, the sanity check vs test_open7 passed
# exactly (all 4 configurations 1400/1400, no sanity_mismatch.json) and every md5 re-check in its section of the log passed (no
# WARNING / refusing lines), launch the driver in mode test_rest the same way (setsid nohup). Otherwise stop and write the reason to the
# report. Never edits or signals a driver. Run detached:
#   setsid nohup bash scripts/test_open_bm25s_chain.sh >> /media/gsk/disk4t/amber/projects/KG2RAG/output/logs/test_open_bm25s.log 2>&1 < /dev/null &
set -uo pipefail
ts() { date '+%F %T'; }
M=/media/gsk/disk4t/amber/projects/KG2RAG
W=/media/gsk/disk4t/amber/projects/KG2RAG_wt_testopenbm25s
RD=$M/output/bioasq/test_open_bm25s
REP=$RD/test_open_bm25s.md
LOG=$M/output/logs/test_open_bm25s.log
PY=~/data/envs/vllm_test/bin/python
cd $W
fail() {
  echo "[$(ts)] [chain] STOPPED: $1"
  printf '\n## Run stopped (%s, chain script)\n\n%s Log: `output/logs/test_open_bm25s.log`.\n' "$(ts)" "$1" >> $REP
  exit 1
}
echo "[$(ts)] [chain] start ($(git rev-parse --abbrev-ref HEAD) $(git rev-parse --short HEAD), chain PID $$, session $(ps -o sid= -p $$))"
START=$(wc -l < $LOG)
setsid nohup bash scripts/test_open_bm25s_driver.sh test_seeds >> $LOG 2>&1 < /dev/null &
DP=$!
echo "[$(ts)] [chain] test_seeds driver PID $DP"
wait $DP
RC=$?
SEC=$(tail -n +$((START + 1)) $LOG | grep -v '\[chain\]')
echo "[$(ts)] [chain] test_seeds driver exited rc $RC"
[ $RC -eq 0 ] || fail "test_seeds exited with rc $RC (see the log; a failed sanity check is also written above by the seeds stage)."
[ -e $RD/sanity_mismatch.json ] && fail "sanity_mismatch.json exists."
echo "$SEC" | grep -q "=== test_seeds done: sanity check passed" || fail "test_seeds did not log its completion line."
echo "$SEC" | grep -qE "WARNING|refusing|does not match" && fail "an md5 re-check or a guard failed during test_seeds: $(echo "$SEC" | grep -E 'WARNING|refusing|does not match' | head -3 | tr '\n' ' ')"
OK=$($PY -c "import json,sys; s=json.load(open(sys.argv[1]))['meta']['sanity_vs_test_open7']; print(int(sorted(s)==sorted(['mxbai_dense','medcpt_dense','minilm_dense','minilm_bm25s']) and all(v==1400 for v in s.values())), s)" $RD/seeds.json)
[ "${OK%% *}" = 1 ] || fail "seeds.json sanity counts are not 1400/1400 for all 4 configurations: ${OK#* }"
echo "[$(ts)] [chain] sanity check passed exactly (${OK#* }) and md5 re-checks unchanged; launching test_rest"
setsid nohup bash scripts/test_open_bm25s_driver.sh test_rest >> $LOG 2>&1 < /dev/null &
echo "[$(ts)] [chain] test_rest driver PID $!"
echo "[$(ts)] [chain] done"
