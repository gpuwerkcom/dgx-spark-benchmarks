#!/bin/bash
# llama.cpp (upstream ggml-org) on one DGX Spark: same 12-prompt benchmark as the vLLM runs (bench.py, 1/4/16).
W=/var/tmp/gwbench; cd $W; mkdir -p out models
IMG=nvidia/cuda:13.0.3-devel-ubuntu24.04; TAG=b12931
exec > >(tee -a out/queue.log) 2>&1
echo "### $(date -u +%FT%TZ) start llama.cpp $TAG"; nvidia-smi --query-gpu=name,driver_version --format=csv,noheader; cat /sys/class/dmi/id/product_name
docker pull -q $IMG; docker image inspect -f '{{index .RepoDigests 0}}' $IMG
if [ ! -x llama.cpp/build/bin/llama-server ]; then
  docker run --rm --gpus all -v $W:$W -w $W $IMG bash -c "set -e; apt-get update -qq; DEBIAN_FRONTEND=noninteractive apt-get install -y -qq git cmake ninja-build >/dev/null
    rm -rf llama.cpp; git clone -q --depth 1 -b $TAG https://github.com/ggml-org/llama.cpp.git; cd llama.cpp; git log -1 --format='commit %H %cI'
    cmake -B build -G Ninja -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=121a -DCMAKE_BUILD_TYPE=Release -DLLAMA_CURL=OFF -DLLAMA_OPENSSL=OFF -DLLAMA_USE_PREBUILT_UI=OFF -DLLAMA_BUILD_UI=OFF -DLLAMA_BUILD_TESTS=OFF > $W/out/cmake.log 2>&1
    cmake --build build -j 16 --target llama-server llama-bench > $W/out/build.log 2>&1; ./build/bin/llama-server --version" || { echo "BUILD FAILED"; tail -30 out/build.log; exit 1; }
fi
L=$W/llama.cpp/build/bin
get() { [ -s models/$3 ] || { curl -sfL --retry 3 -o models/$3.part "https://huggingface.co/$1/resolve/$2/$3" && mv -f models/$3.part models/$3; }; ls -l models/$3 2>/dev/null || echo "DOWNLOAD FAILED $3"; }
Q36=unsloth/Qwen3.6-35B-A3B-MTP-GGUF; R36=5bc3e238d916f48a861bac2f8a1990a0e9b7e98d
Q38=unsloth/Qwen3.8-27B-GGUF; R38=4af51b3542f775b0a8e4b310bfb3f17e01c306c9
OSS=ggml-org/gpt-oss-120b-GGUF; ROSS=f59990363fbbb67f01bce03e5e7bf0929e3e320b
get $Q36 $R36 Qwen3.6-35B-A3B-UD-Q4_K_M.gguf; get $Q36 $R36 Qwen3.6-35B-A3B-Q8_0.gguf
get $Q38 $R38 Qwen3.8-27B-UD-Q4_K_M.gguf
get $OSS $ROSS gpt-oss-120b-MXFP4.gguf; get $OSS $ROSS eagle3-gpt-oss-120b-Q8_0.gguf
sha256sum models/*.gguf
serve() {
  lab=$1 f=$2 np=$3 ctx=$4; shift 4
  echo "### $(date -u +%FT%TZ) $lab np=$np ctx=$ctx args=$*"
  docker rm -f gwbench >/dev/null 2>&1
  docker run -d --name gwbench --gpus all --network host --ipc host -v $W:$W $IMG $L/llama-server -m $W/models/$f \
    --alias m --host 127.0.0.1 --port 8000 -ngl 99 -fa on -c $ctx -np $np --cache-ram 0 --jinja "$@" >/dev/null
  for i in $(seq 1 120); do curl -sf http://127.0.0.1:8000/health >/dev/null && break
    docker inspect -f '{{.State.Running}}' gwbench 2>/dev/null | grep -q true || break; sleep 5; done
  if ! curl -sf http://127.0.0.1:8000/health >/dev/null; then echo "SERVE FAILED $lab"; docker logs --tail 40 gwbench 2>&1; docker rm -f gwbench >/dev/null; return 1; fi
  free -m | sed -n 2p
  nvidia-smi --query-gpu=timestamp,power.draw,clocks.gr,temperature.gpu --format=csv -l 2 > out/$lab.gpu.csv & G=$!
  python3 $W/bench.py m $lab out/$lab.jsonl | tee out/$lab.log
  kill $G
  docker logs gwbench 2>&1 | grep -iE 'draft acceptance' | tail -40 > out/$lab.server.txt
  docker logs gwbench 2>&1 | head -120 >> out/$lab.server.txt
  docker rm -f gwbench >/dev/null; echo "### $(date -u +%FT%TZ) done $lab"
}
MTP="--spec-type draft-mtp --spec-draft-n-min 0 --spec-draft-n-max 3 --spec-draft-p-min 0.1"
serve lcpp-qwen36-q4 Qwen3.6-35B-A3B-UD-Q4_K_M.gguf 16 262144
serve lcpp-qwen36-q4-mtp Qwen3.6-35B-A3B-UD-Q4_K_M.gguf 16 262144 $MTP
serve lcpp-gptoss120b gpt-oss-120b-MXFP4.gguf 16 262144
serve lcpp-gptoss120b-eagle3 gpt-oss-120b-MXFP4.gguf 16 262144 -md $W/models/eagle3-gpt-oss-120b-Q8_0.gguf --spec-type draft-eagle3 -ngld 99
serve lcpp-qwen38-q4 Qwen3.8-27B-UD-Q4_K_M.gguf 16 262144
serve lcpp-qwen36-q8 Qwen3.6-35B-A3B-Q8_0.gguf 16 262144
echo "### $(date -u +%FT%TZ) ALLDONE"; touch out/ALLDONE
