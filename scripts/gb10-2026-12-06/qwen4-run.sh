#!/bin/bash
# Qwen4-35B-A3B on one DGX Spark (6 Dec 2026): vLLM GB10 recipe (FP8 weights, FP8 KV cache) with and
# without MTP, then llama.cpp v1.1.1 with ggml-org Q4_K_M, with and without the MTP sidecar.
# Same 12-prompt benchmark as our 3 Dec runs (bench.py): temperature 0, max_tokens 512.
W=/var/tmp/gwbench; cd $W; mkdir -p out models cache
exec > >(tee -a out/queue.log) 2>&1
echo "### $(date -u +%FT%TZ) start Qwen4"; nvidia-smi --query-gpu=name,driver_version --format=csv,noheader; cat /sys/class/dmi/id/product_name
VIMG=vllm/vllm-openai:qwen4
docker pull -q $VIMG; docker image inspect -f '{{index .RepoDigests 0}} {{.Architecture}}' $VIMG
FP8=Qwen/Qwen4-35B-A3B-FP8; FREV=4d35041fcd017a5608bd83bb65388757919d029c; D=$W/models/qwen4-fp8
GG=ggml-org/Qwen4-35B-A3B-GGUF; GREV=d41263c4956a3c8eaec6b6f3b7139b0f82fb7f2e
gpucsv() { nvidia-smi --query-gpu=timestamp,power.draw,clocks.sm,temperature.gpu --format=csv -l 2 > out/$1.gpu.csv & G=$!; }

# --- downloads
[ -f $D/.done ] || { docker run --rm --network host -v $W:$W --entrypoint hf $VIMG download $FP8 --revision $FREV --local-dir $D > out/dl-fp8.log 2>&1 && touch $D/.done; } || { echo "DOWNLOAD FAILED fp8"; tail -5 out/dl-fp8.log; }
du -sh $D
get() { [ -s models/$1 ] || { curl -sfL --retry 3 -o models/$1.part "https://huggingface.co/$GG/resolve/$GREV/$1" && mv -f models/$1.part models/$1; }; ls -l models/$1 2>/dev/null || echo "DOWNLOAD FAILED $1"; }
for i in 1 2 3; do get Qwen4-35B-A3B-Q4_K_M-0000$i-of-00003.gguf; done; get mtp-Qwen4-35B-A3B-Q8_0.gguf
sha256sum models/*.gguf

# --- vLLM
vrun() {
  L=$1; shift
  echo "### $(date -u +%FT%TZ) $L args=$*"
  docker rm -f gwbench >/dev/null 2>&1; sync; echo 1 > /proc/sys/vm/drop_caches
  docker run -d --name gwbench --gpus all --network host --ipc host -e HF_HUB_OFFLINE=1 -e VLLM_USE_RUST_FRONTEND=1 -e VLLM_ENGINE_READY_TIMEOUT_S=1800 \
    -v $W:$W -v $W/cache:/root/.cache $VIMG --model $D --served-model-name m --host 127.0.0.1 --port 8000 --trust-remote-code \
    --max-model-len 32768 --max-num-seqs 64 --gpu-memory-utilization 0.75 --kv-cache-dtype fp8 --attention-config.indexer_kv_dtype fp8 \
    --reasoning-parser qwen4 "$@" >/dev/null
  for i in $(seq 1 200); do curl -sf http://127.0.0.1:8000/health >/dev/null && break
    docker inspect -f '{{.State.Running}}' gwbench 2>/dev/null | grep -q true || break; sleep 10; done
  if ! curl -sf http://127.0.0.1:8000/health >/dev/null; then echo "SERVE FAILED $L"; docker logs --tail 60 gwbench 2>&1; docker rm -f gwbench >/dev/null; return 1; fi
  curl -s http://127.0.0.1:8000/version; echo; free -m | sed -n 2p; nvidia-smi --query-gpu=memory.used --format=csv,noheader
  gpucsv $L
  CONCS="${CONCS:-1 4 16 32}" RUNS=2 python3 $W/bench.py m $L out/$L.jsonl "$EXTRA" | tee out/$L.log
  kill $G
  docker logs gwbench 2>&1 | grep -iE 'kv cache|acceptance|accepted|model loading|maximum concurrency|weights|n-gram|ngram|ple' | tail -25 > out/$L.server.txt
  docker rm -f gwbench >/dev/null; echo "### $(date -u +%FT%TZ) done $L"
}
MTP3='{"method":"mtp","num_speculative_tokens":3,"index_share_for_mtp_iteration":true}'
EXTRA='' vrun vllm-qwen4-fp8-mtp3 --speculative-config "$MTP3"
EXTRA='' vrun vllm-qwen4-fp8
EXTRA='{"chat_template_kwargs":{"enable_thinking":false}}' CONCS="1 4 16" vrun vllm-qwen4-fp8-mtp3-nothink --speculative-config "$MTP3"

# --- llama.cpp
IMG=nvidia/cuda:13.0.3-devel-ubuntu24.04; TAG=v1.1.1
docker pull -q $IMG
if [ ! -x llama.cpp/build/bin/llama-server ] || ! grep -q $TAG llama.cpp/.tag 2>/dev/null; then
  docker run --rm -v $W:$W -w $W $IMG bash -c "set -e; apt-get update -qq; DEBIAN_FRONTEND=noninteractive apt-get install -y -qq git cmake ninja-build >/dev/null
    rm -rf llama.cpp; git clone -q --depth 1 -b $TAG https://github.com/ggml-org/llama.cpp.git; cd llama.cpp; echo $TAG > .tag; git log -1 --format='commit %H %cI'
    cmake -B build -G Ninja -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=121a -DCMAKE_BUILD_TYPE=Release -DLLAMA_CURL=OFF -DLLAMA_OPENSSL=OFF -DLLAMA_USE_PREBUILT_UI=OFF -DLLAMA_BUILD_UI=OFF -DLLAMA_BUILD_TESTS=OFF > $W/out/cmake.log 2>&1
    cmake --build build -j 16 --target llama-server > $W/out/build.log 2>&1; ./build/bin/llama-server --version" || { echo "BUILD FAILED"; tail -30 out/build.log; }
fi
LB=$W/llama.cpp/build/bin
lrun() {
  L=$1; shift
  echo "### $(date -u +%FT%TZ) $L args=$*"
  docker rm -f gwbench >/dev/null 2>&1
  docker run -d --name gwbench --gpus all --network host --ipc host -v $W:$W $IMG $LB/llama-server -m $W/models/Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf \
    --alias m --host 127.0.0.1 --port 8000 -ngl 99 -fa on -c 262144 -np 16 --cache-ram 0 --jinja "$@" >/dev/null
  for i in $(seq 1 120); do curl -sf http://127.0.0.1:8000/health >/dev/null && break
    docker inspect -f '{{.State.Running}}' gwbench 2>/dev/null | grep -q true || break; sleep 5; done
  if ! curl -sf http://127.0.0.1:8000/health >/dev/null; then echo "SERVE FAILED $L"; docker logs --tail 40 gwbench 2>&1; docker rm -f gwbench >/dev/null; return 1; fi
  free -m | sed -n 2p; nvidia-smi --query-gpu=memory.used --format=csv,noheader
  gpucsv $L
  CONCS="1 4 16" RUNS=2 python3 $W/bench.py m $L out/$L.jsonl "" | tee out/$L.log
  kill $G
  docker logs gwbench 2>&1 | grep -iE 'draft acceptance|lazy|ple|ngram' | tail -30 > out/$L.server.txt
  docker logs gwbench 2>&1 | head -80 >> out/$L.server.txt
  docker rm -f gwbench >/dev/null; echo "### $(date -u +%FT%TZ) done $L"
}
lrun lcpp-qwen4-q4
lrun lcpp-qwen4-q4-mtp -md $W/models/mtp-Qwen4-35B-A3B-Q8_0.gguf --spec-type draft-mtp --spec-draft-n-max 3
echo "### $(date -u +%FT%TZ) ALLDONE"; touch out/ALLDONE

# ---- qwen4-lcpp.sh (llama.cpp rerun with the GPU mounted during the build)
#!/bin/bash
# llama.cpp part of qwen4.sh, rerun with the GPU mounted for the build (link needs libcuda). Qwen4-35B-A3B on one DGX Spark (6 Dec 2026): vLLM GB10 recipe (FP8 weights, FP8 KV cache) with and
# without MTP, then llama.cpp v1.1.1 with ggml-org Q4_K_M, with and without the MTP sidecar.
# Same 12-prompt benchmark as our 3 Dec runs (bench.py): temperature 0, max_tokens 512.
W=/var/tmp/gwbench; cd $W; mkdir -p out models cache
exec > >(tee -a out/queue.log) 2>&1
echo "### $(date -u +%FT%TZ) start Qwen4 llama.cpp rerun"; nvidia-smi --query-gpu=name,driver_version --format=csv,noheader; cat /sys/class/dmi/id/product_name
VIMG=vllm/vllm-openai:qwen4
docker pull -q $VIMG; docker image inspect -f '{{index .RepoDigests 0}} {{.Architecture}}' $VIMG
FP8=Qwen/Qwen4-35B-A3B-FP8; FREV=4d35041fcd017a5608bd83bb65388757919d029c; D=$W/models/qwen4-fp8
GG=ggml-org/Qwen4-35B-A3B-GGUF; GREV=d41263c4956a3c8eaec6b6f3b7139b0f82fb7f2e
gpucsv() { nvidia-smi --query-gpu=timestamp,power.draw,clocks.sm,temperature.gpu --format=csv -l 2 > out/$1.gpu.csv & G=$!; }

# --- llama.cpp
IMG=nvidia/cuda:13.0.3-devel-ubuntu24.04; TAG=v1.1.1
docker pull -q $IMG
if [ ! -x llama.cpp/build/bin/llama-server ] || ! grep -q $TAG llama.cpp/.tag 2>/dev/null; then
  docker run --rm --gpus all -v $W:$W -w $W $IMG bash -c "set -e; apt-get update -qq; DEBIAN_FRONTEND=noninteractive apt-get install -y -qq git cmake ninja-build >/dev/null
    rm -rf llama.cpp; git clone -q --depth 1 -b $TAG https://github.com/ggml-org/llama.cpp.git; cd llama.cpp; echo $TAG > .tag; git log -1 --format='commit %H %cI'
    cmake -B build -G Ninja -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=121a -DCMAKE_BUILD_TYPE=Release -DLLAMA_CURL=OFF -DLLAMA_OPENSSL=OFF -DLLAMA_USE_PREBUILT_UI=OFF -DLLAMA_BUILD_UI=OFF -DLLAMA_BUILD_TESTS=OFF > $W/out/cmake.log 2>&1
    cmake --build build -j 16 --target llama-server > $W/out/build.log 2>&1; ./build/bin/llama-server --version" || { echo "BUILD FAILED"; tail -30 out/build.log; }
fi
LB=$W/llama.cpp/build/bin
lrun() {
  L=$1; shift
  echo "### $(date -u +%FT%TZ) $L args=$*"
  docker rm -f gwbench >/dev/null 2>&1
  docker run -d --name gwbench --gpus all --network host --ipc host -v $W:$W $IMG $LB/llama-server -m $W/models/Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf \
    --alias m --host 127.0.0.1 --port 8000 -ngl 99 -fa on -c 262144 -np 16 --cache-ram 0 --jinja "$@" >/dev/null
  for i in $(seq 1 120); do curl -sf http://127.0.0.1:8000/health >/dev/null && break
    docker inspect -f '{{.State.Running}}' gwbench 2>/dev/null | grep -q true || break; sleep 5; done
  if ! curl -sf http://127.0.0.1:8000/health >/dev/null; then echo "SERVE FAILED $L"; docker logs --tail 40 gwbench 2>&1; docker rm -f gwbench >/dev/null; return 1; fi
  free -m | sed -n 2p; nvidia-smi --query-gpu=memory.used --format=csv,noheader
  gpucsv $L
  CONCS="1 4 16" RUNS=2 python3 $W/bench.py m $L out/$L.jsonl "" | tee out/$L.log
  kill $G
  docker logs gwbench 2>&1 | grep -iE 'draft acceptance|lazy|ple|ngram' | tail -30 > out/$L.server.txt
  docker logs gwbench 2>&1 | head -80 >> out/$L.server.txt
  docker rm -f gwbench >/dev/null; echo "### $(date -u +%FT%TZ) done $L"
}
lrun lcpp-qwen4-q4
lrun lcpp-qwen4-q4-mtp -md $W/models/mtp-Qwen4-35B-A3B-Q8_0.gguf --spec-type draft-mtp --spec-draft-n-max 3
echo "### $(date -u +%FT%TZ) ALLDONE"; touch out/ALLDONE
