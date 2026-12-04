#!/usr/bin/env bash
# Re-download the "must-read" related PDFs (ignored by git). Usage: bash papers/fetch_related.sh
set -u; cd "$(dirname "$0")/related" || exit 1
while read -r id name; do
  [ -z "$id" ] && continue; f="${id}_${name}.pdf"
  [ -s "$f" ] && continue
  curl -sSL -A "Mozilla/5.0" -o "$f" "https://arxiv.org/pdf/${id}" && sleep 2
  sz=$(stat -c %s "$f" 2>/dev/null || echo 0); [ "$sz" -lt 10240 ] && { echo "FAIL $f"; rm -f "$f"; } || echo "ok $f $sz"
done <<'EOF'
2612.01154 AdaInfoSelector
2606.02161 InfoMerge
2612.03269 TimeTD
2603.27650 V-CAST
2603.28696 AdaptToken
2611.09092 AdaAlloc
2604.12035 ConfidenceUnderPruning
2610.33688 RescuingYourPruning
2611.26933 ESSENCE
2611.25537 QueryAware-vs-Agnostic
2503.08221 EgoBlind
2602.08024 FlashVID
2505.14454 VidCom2
2503.02175 DivPrune
2504.17343 TimeChat-Online
2511.02650 UniPruneBench
2610.24740 PAA-Bench
2608.01979 ET-Prune
EOF
