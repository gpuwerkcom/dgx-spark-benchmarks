#!/bin/bash
# vLLM on one DGX Spark: concurrency sweep 1-64 users with the same 12-prompt benchmark (bench.py).
# Same image and model flags as the 1 Dec 2026 runs; only --max-num-seqs is 64 (was 16) so 32 and 64 users fit.
W=/var/tmp/gwbench; cd $W; mkdir -p out models cache
IMG=vllm/vllm-openai@sha256:3f80650e404965216b36042caca709598d4163342366d86c4247a06541eca81d
exec > >(tee -a out/queue.log) 2>&1
echo "### $(date -u +%FT%TZ) start vLLM sweep"; nvidia-smi --query-gpu=name,driver_version --format=csv,noheader; cat /sys/class/dmi/id/product_name
docker pull -q $IMG
run() {
  L=$1 R=$2 V=$3 U=$4 A=$5; D=$W/models/${R//\//_}
  echo "### $(date -u +%FT%TZ) $L $R@$V util=$U args=$A"
  if [ ! -f $D/.done ]; then
    docker run --rm --network host -v $W:$W --entrypoint hf $IMG download $R --revision $V --local-dir $D --exclude 'metal/*' --exclude 'original/*' > out/$L.dl 2>&1 && touch $D/.done || { echo "DOWNLOAD FAILED $L"; tail -5 out/$L.dl; return 1; }
  fi
  docker rm -f gwbench >/dev/null 2>&1; sync
  docker run -d --name gwbench --gpus all --network host --ipc host -e HF_HUB_OFFLINE=1 -v $W:$W -v $W/cache:/root/.cache $IMG \
    --model $D --served-model-name m --host 127.0.0.1 --port 8000 --max-model-len 32768 --max-num-seqs 64 \
    --gpu-memory-utilization $U --no-enable-prefix-caching $A >/dev/null
  for i in $(seq 1 180); do curl -sf http://127.0.0.1:8000/health >/dev/null && break
    docker inspect -f '{{.State.Running}}' gwbench 2>/dev/null | grep -q true || break; sleep 10; done
  if ! curl -sf http://127.0.0.1:8000/health >/dev/null; then echo "SERVE FAILED $L"; docker logs --tail 60 gwbench 2>&1; docker rm -f gwbench >/dev/null; return 1; fi
  curl -s http://127.0.0.1:8000/version; echo; free -m | sed -n 2p
  nvidia-smi --query-gpu=timestamp,power.draw,clocks.gr,temperature.gpu --format=csv -l 2 > out/$L.gpu.csv & G=$!
  CONCS="1 2 4 8 16 32 64" RUNS=2 python3 $W/bench.py m $L out/$L.jsonl | tee out/$L.log
  kill $G
  docker logs gwbench 2>&1 | grep -iE 'kv cache|acceptance|model loading|maximum concurrency' | tail -12 > out/$L.server.txt
  docker rm -f gwbench >/dev/null; echo "### $(date -u +%FT%TZ) done $L"
}
Q="--kv-cache-dtype fp8 --reasoning-parser qwen3"
run vllm-qwen36 nvidia/Qwen3.6-35B-A3B-NVFP4 1355db6a0524 0.6 "$Q"
run vllm-qwen36-mtp3 nvidia/Qwen3.6-35B-A3B-NVFP4 1355db6a0524 0.6 "$Q "'--trust-remote-code --speculative-config {"method":"mtp","num_speculative_tokens":3,"moe_backend":"triton"}'
run vllm-gptoss120b openai/gpt-oss-120b b5c939de8f75 0.72 ""
run vllm-gptoss20b openai/gpt-oss-20b 6cee5e81ee83 0.6 ""
run vllm-qwen38-mtp3 nvidia/Qwen3.8-27B-NVFP4 482ca0f38322 0.6 "$Q "'--speculative-config {"method":"mtp","num_speculative_tokens":3}'
run vllm-qwen38 nvidia/Qwen3.8-27B-NVFP4 482ca0f38322 0.6 "$Q"
echo "### $(date -u +%FT%TZ) ALLDONE"; touch out/ALLDONE
