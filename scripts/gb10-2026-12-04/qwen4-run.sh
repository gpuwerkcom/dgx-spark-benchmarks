#!/bin/bash
# Qwen4-35B-A3B on GB10 (partner DGX Spark, 4 Dec 2026): build llama.cpp v1.1.1 (Qwen4 support, ggml-org PR #33626),
# fetch the Unsloth UD-Q4_K_XL GGUF pinned to a revision, run llama-bench and the same 12-prompt chat benchmark used on
# 3 Dec 2026 (bench.py), one server at a time.
W=/var/tmp/gwbench/qwen4; mkdir -p $W/out $W/models; cd $W
IMG=nvidia/cuda:13.0.3-devel-ubuntu24.04
TAG=v1.1.1
REPO=unsloth/Qwen4-35B-A3B-GGUF; REV=85a51187d937d87d799be9a10fa30732ee31432c
exec > >(tee -a out/queue.log) 2>&1
echo "### $(date -u +%FT%TZ) start"; nvidia-smi --query-gpu=name,driver_version --format=csv,noheader; cat /sys/class/dmi/id/product_name

# 0. (GPUwerk fleet housekeeping that keeps the node free for the run: not needed on your own machine)
free -g | sed -n 2p

docker pull -q $IMG; docker image inspect -f '{{index .RepoDigests 0}}' $IMG
D="docker run --rm --gpus all --network host --ipc host -v $W:$W -w $W $IMG"

# 1. build
if [ ! -x llama.cpp/build/bin/llama-server ]; then
  $D bash -c "set -e; apt-get update -qq; DEBIAN_FRONTEND=noninteractive apt-get install -y -qq git cmake ninja-build python3 >/dev/null
    rm -rf llama.cpp; git clone -q --depth 1 -b $TAG https://github.com/ggml-org/llama.cpp.git; cd llama.cpp; git log -1 --format='commit %H %cI'
    cmake -B build -G Ninja -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=121a -DCMAKE_BUILD_TYPE=Release -DLLAMA_CURL=OFF -DLLAMA_OPENSSL=OFF -DLLAMA_BUILD_TESTS=OFF > ../out/cmake.log 2>&1
    cmake --build build -j 16 --target llama-server llama-bench > ../out/build.log 2>&1; ./build/bin/llama-server --version" || { echo "BUILD FAILED"; tail -30 out/build.log; touch out/ALLDONE; exit 1; }
fi
L=$W/llama.cpp/build/bin

# 2. models, pinned to the repo revision
get() { mkdir -p models/$(dirname $1); [ -s models/$1 ] || { curl -sfL --retry 5 -C - -o models/$1.part "https://huggingface.co/$REPO/resolve/$REV/$1" && mv -f models/$1.part models/$1; }; ls -l models/$1 || echo "DOWNLOAD FAILED $1"; }
Q4=UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf; Q8=Q8_0/Qwen4-35B-A3B-Q8_0-00001-of-00002.gguf; MTPF=MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf
# The node's link is about 7 MB/s (4 Dec 2026), so only the UD-Q4_K_XL build is measured; the three files download in parallel.
for f in $Q4 ${Q4/00001/00002} $MTPF; do get $f & done; wait; sha256sum models/*/*.gguf

# 3. llama-bench, three repetitions
for f in $Q4; do echo "### llama-bench $f"; $D $L/llama-bench -m models/$f -ngl 99 -fa 1 -p 512,4096 -n 128 -r 3 2>&1 | grep -E '^\|| build|error'; done

# 4. server runs: label file np ctx concs extra-args
serve() {
  lab=$1 f=$2 np=$3 ctx=$4 concs=$5; shift 5
  echo "### $(date -u +%FT%TZ) $lab np=$np ctx=$ctx args=$*"
  docker rm -f lbench >/dev/null 2>&1
  docker run -d --name lbench --gpus all --network host --ipc host -v $W:$W $IMG $L/llama-server -m $W/models/$f \
    --alias m --host 127.0.0.1 --port 8000 -ngl 99 -fa on -c $ctx -np $np --cache-ram 0 --jinja "$@" >/dev/null
  for i in $(seq 1 120); do curl -sf http://127.0.0.1:8000/health >/dev/null && break
    docker inspect -f '{{.State.Running}}' lbench 2>/dev/null | grep -q true || break; sleep 5; done
  if ! curl -sf http://127.0.0.1:8000/health >/dev/null; then echo "SERVE FAILED $lab"; docker logs --tail 40 lbench 2>&1; docker rm -f lbench >/dev/null; return 1; fi
  free -g | sed -n 2p
  nvidia-smi --query-gpu=timestamp,power.draw,clocks.gr,temperature.gpu --format=csv -l 2 > out/$lab.gpu.csv & G=$!
  CONCS="$concs" python3 $W/bench.py m $lab out/$lab.jsonl | tee out/$lab.log
  kill $G
  docker logs lbench 2>&1 | grep -iE 'draft|accept|spec' | tail -40 > out/$lab.server.txt
  docker logs lbench 2>&1 | head -80 >> out/$lab.server.txt
  docker rm -f lbench >/dev/null; echo "### $(date -u +%FT%TZ) done $lab"
}
MTP="--spec-type draft-mtp --spec-draft-n-min 0 --spec-draft-n-max 3 --spec-draft-p-min 0.1"
serve qwen4-q4-mtp $Q4 16 262144 "1 4 16" $MTP || serve qwen4-q4-mtp-file $Q4 16 262144 "1 4 16" $MTP --model-draft $W/models/$MTPF
serve qwen4-q4 $Q4 16 262144 "1 4 16"
echo "### $(date -u +%FT%TZ) ALLDONE"; touch out/ALLDONE
