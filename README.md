# vLLM quickstart for Alpha and Beta

Run a [vLLM](https://github.com/vllm-project/vllm) server (OpenAI-compatible API)
on one or more GPU nodes of Alpha or Beta. The scripts detect which cluster you
are on and set the partition, GPU count and network options for it.

## Quickstart

Clone this repository into your directory under `/projects`, not your home
directory: the image is about 10 GB and models can be hundreds of GB. Then, on
the login node:

```bash
cp config.local.env.example config.local.env   # set ACCOUNT in this file
bash 01_pull_container.sh                      # once per cluster: image + default model
./submit.sh serve                              # 2 nodes, 1 hour
```

`submit.sh` prints the job ID. When `logs/vllm-serve-<jobid>.out` says
`Application startup complete`, send a test request:

```bash
bash 04_query.sh <jobid>
```

Stop the server with `scancel <jobid>` when you're done. It holds whole nodes
for as long as it runs.

To find your account, run
`sacctmgr -nP show assoc user=$USER format=account,partition,qos`.

## Use the server

The address is in `logs/vllm-endpoint-<jobid>.txt`, as `host:port`. From a login
node or another job:

```python
from openai import OpenAI
client = OpenAI(base_url="http://<host:port>/v1", api_key="none")  # or your VLLM_API_KEY
r = client.chat.completions.create(
    model="Qwen/Qwen2.5-7B-Instruct",
    messages=[{"role": "user", "content": "Hello"}])
print(r.choices[0].message.content)
```

From your own computer, open a tunnel and use `http://localhost:8000/v1`:

```bash
ssh -L 8000:<host:port> <user>@<login node>
```

## Tokens and keys

- **Anyone on the cluster who can reach the node can use your server** unless
  you set a key. Set the same key in the shell where you run `submit.sh`,
  `04_query.sh` and `05_benchmark.sh`:
  ```bash
  export VLLM_API_KEY=$(openssl rand -hex 24)
  ```
- **Gated models** (such as Llama) need a Hugging Face token. Run
  `read -rs HF_TOKEN && export HF_TOKEN`, paste the token, then run
  `01_pull_container.sh` in the same shell.
- Don't put either one in a script, in `config.local.env`, or in
  `EXTRA_VLLM_ARGS` (command-line arguments are visible to other users).
- Don't commit or share `logs/`: it holds usernames, node names and addresses.
  Git ignores it, along with `config.local.env`, images, models and results.

## Cluster defaults

| | Beta | Alpha (default) | Alpha, `GPU_TYPE=b200` |
|---|---|---|---|
| Partition | `beta` | `alpha` | `b200` |
| GPUs per node | 4x B200 | 8x H100 or H200 | 8x B200 |
| CPU type | aarch64 | x86_64 | x86_64 |
| Between nodes | NVLink within a rack, else InfiniBand | InfiniBand | InfiniBand |
| Default model | Qwen2.5-7B-Instruct | Qwen3-8B | Qwen3-8B |

All use `--qos=standard`. On Alpha, the RTX PRO 6000 nodes in the `alpha`
partition are excluded (`EXCLUDE_NODES`).

**Tested so far:** serving with vLLM 0.35.0 on two Beta nodes, and the network
test on two Beta nodes and two Alpha B200 nodes, using the scripts this package
was made from. Serving on Alpha has not been tested yet. Run
`./submit.sh nccl` there first.

## Change the model, size or time

Options after `serve` go to `sbatch`. Settings go in front, or in
`config.local.env`. `config.env` lists them all.

```bash
./submit.sh serve -N 1                               # one node
./submit.sh serve -p beta_test --qos=test            # Beta test nodes (1 hour limit)
GPU_TYPE=b200 ./submit.sh serve                      # Alpha B200 nodes
DRY_RUN=1 ./submit.sh serve                          # show the sbatch command only

MODEL=<org/name> bash 01_pull_container.sh           # download another model first
MODEL=<org/name> ./submit.sh serve -t 04:00:00       # then serve it
EXTRA_VLLM_ARGS="--max-model-len 32768" ./submit.sh serve
```

**Splitting the model over GPUs.** `TP_SIZE` x `PP_SIZE` must equal the number
of GPUs in the job. The default is `TP_SIZE` = GPUs per node and `PP_SIZE` =
number of nodes.

- `TP_SIZE` must divide the model's `num_attention_heads` (in its `config.json`).
  Qwen2.5-7B has 28, so it can't use Alpha's default of 8.
- On two Beta nodes in the same rack, `TP_SIZE=8 PP_SIZE=1` also works well,
  because NVLink connects them.

**Large models** can take 30 minutes or more to start, so ask for more time with
`-t`. Later starts are faster because compiled GPU kernels are kept in `.cache/`.

## Test and benchmark

```bash
./submit.sh nccl                  # GPU network test, results in logs/nccl-test-<jobid>.out
bash 05_benchmark.sh <jobid>      # latency and throughput of a running server
```

The network test should end each pass with `correctness: OK`. Bus bandwidth
(`busbw_GBs`) at 1 GiB on two nodes, for comparison:

| | Pass A (default) | Pass B (InfiniBand) |
|---|---|---|
| Beta, same rack | 724 GB/s | 290 GB/s |
| Alpha B200 | 341 GB/s | 374 GB/s |

The benchmark writes to `bench_output/<jobid>-<time>/`. Set the load with
`BENCH_CONCURRENCY`, `BENCH_INPUT_LEN` and `BENCH_OUTPUT_LEN`.

## Troubleshooting

| Problem | What to do |
|---|---|
| `Invalid account` or `Invalid qos` | Set `ACCOUNT` and `QOS` in `config.local.env` to a pair from the `sacctmgr` command above |
| `04_query.sh` gets no answer | The server may still be loading. If its log says it has started, run the query inside the job: `srun --jobid=<jobid> --overlap -N1 -n1 bash 04_query.sh <jobid>` |
| `attention heads ... must be divisible by tensor parallel size` | Choose a `TP_SIZE` that divides the head count, and set `PP_SIZE` to match |
| Out of GPU memory at startup | Lower `--max-model-len` in `EXTRA_VLLM_ARGS`, or use more nodes |
| `Layer N shares the KV cache of layer M, outside its pipeline stage` | Use `PP_SIZE=1`, or set the layers per stage, e.g. `export VLLM_PP_LAYER_PARTITION=35,37` |
| Image pull fails with an `xattr` error | The unpack directory is on NFS. Use `01_pull_container.sh`, which unpacks in `/tmp` |
| A worker failed | See `logs/vllm-serve-<jobid>-worker-<node>.out` |
| `no usable multi-node backend` | Only with other images: run `bash 01b_install_ray.sh`, then submit with `BACKEND=ray` |

## Files

| File | Purpose |
|---|---|
| `submit.sh` | Submits the jobs with the right options for the cluster |
| `config.env` | Defaults for both clusters |
| `config.local.env.example` | Template for your own settings |
| `01_pull_container.sh` | Downloads the vLLM image and a model |
| `01b_install_ray.sh` | Adds Ray, only for images without vLLM's multi-node launcher |
| `02_nccl_test.sbatch`, `nccl_allreduce.py` | GPU network test |
| `03_vllm_serve.sbatch`, `vllm_node.sh`, `detect_backend.py` | The server job, its per-node launcher, and the launcher check |
| `04_query.sh` | Sends one test request |
| `05_benchmark.sh`, `bench_client.py` | Benchmark |
