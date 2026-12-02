#!/bin/bash
# run.sh LABEL REPO REV UTIL "EXTRA SERVE ARGS"
grep -qxs "$1" /workspace/bench/SKIP && exit 0
IMG=vllm/vllm-openai@sha256:3f80650e404965216b36042caca709598d4163342366d86c4247a06541eca81d
L=$1; R=$2; V=$3; U=$4; A=$5
W=/workspace/bench; D=$W/models/${R//\//_}; mkdir -p $W/out $W/models $W/cache
exec > >(tee -a $W/out/$L.log) 2>&1
echo "### $(date -u +%FT%TZ) $L $R@$V"
nvidia-smi --query-gpu=name,driver_version --format=csv,noheader
cat /sys/class/dmi/id/product_name
if [ ! -f $D/.done ]; then
  docker run --rm --network host -v $W:$W --entrypoint hf $IMG download $R --revision $V --local-dir $D --exclude 'metal/*' --exclude 'original/*' > $W/out/$L.dl 2>&1 && touch $D/.done || { echo DOWNLOAD FAILED; tail -5 $W/out/$L.dl; exit 1; }
fi
docker rm -f vbench >/dev/null 2>&1; sync
set -x
docker run -d --name vbench --gpus all --network host --ipc host --oom-score-adj 1000 -e MAX_JOBS=4 -e HF_HUB_OFFLINE=1 \
  -v $W:$W -v $W/cache:/root/.cache $IMG --model $D --served-model-name m --host 127.0.0.1 --port 8000 \
  --max-model-len 32768 --max-num-seqs 16 --gpu-memory-utilization $U --no-enable-prefix-caching $A
set +x
for i in $(seq 1 180); do
  curl -sf http://127.0.0.1:8000/health >/dev/null && break
  docker inspect -f '{{.State.Running}}' vbench 2>/dev/null | grep -q true || break
  sleep 10
done
if ! curl -sf http://127.0.0.1:8000/health >/dev/null; then
  echo "SERVE FAILED"; docker logs --tail 60 vbench; docker rm -f vbench; exit 1
fi
curl -s http://127.0.0.1:8000/version; echo; free -m | sed -n 2p
nvidia-smi --query-gpu=timestamp,power.draw,clocks.gr,temperature.gpu --format=csv -l 2 > $W/out/$L.gpu.csv &
G=$!
python3 $W/bench.py m $L $W/out/$L.jsonl
kill $G
docker logs vbench 2>&1 | grep -iE 'kv cache|acceptance|model loading|memory' | tail -12
docker rm -f vbench >/dev/null
echo "### done $(date -u +%FT%TZ)"
