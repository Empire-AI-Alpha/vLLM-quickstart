"""Minimal NCCL all-reduce benchmark using torch.distributed.

Launched by 02_nccl_test.sbatch with one Slurm task per GPU. It runs on the
same torch and NCCL stack that vLLM uses inside the container, so it tests
exactly what vLLM will see.
"""
import os
import socket
import time

import torch
import torch.distributed as dist

rank = int(os.environ["SLURM_PROCID"])
world = int(os.environ["SLURM_NTASKS"])
local_rank = int(os.environ["SLURM_LOCALID"])

torch.cuda.set_device(local_rank)
dist.init_process_group("nccl", rank=rank, world_size=world,
                        device_id=torch.device("cuda", local_rank))

if rank == 0:
    print(f"world={world} torch={torch.__version__} "
          f"nccl={'.'.join(map(str, torch.cuda.nccl.version()))}", flush=True)
print(f"rank {rank} on {socket.gethostname()} gpu {local_rank} "
      f"{torch.cuda.get_device_name(local_rank)}", flush=True)

# Largest size is 2**MAX_POW bytes (default 30 = 1 GiB). Set NCCL_TEST_MAX_POW=33
# for 8 GiB to find where bandwidth levels off.
max_pow = int(os.environ.get("NCCL_TEST_MAX_POW", "30"))
# 1 MiB .. 1 GiB in steps of 4x, then every 2x above 1 GiB
pows = list(range(20, min(max_pow, 30) + 1, 2)) + list(range(31, max_pow + 1))
sizes = [1 << p for p in pows]
iters, warmup = 20, 5


def check(nbytes):
    """All-reduce a known pattern and verify the result exactly on every rank.

    Element i on rank r holds (r + 1) + (i % 251), so the sum is
    world*(world+1)/2 + world*(i % 251). Every value is a small integer, so
    float32 is exact. The position term catches chunks that land in the wrong
    place, not just wrong sums. Returns how many ranks saw a mismatch.
    """
    n = nbytes // 4
    pattern = (torch.arange(n, device="cuda") % 251).to(torch.float32)
    x = pattern + float(rank + 1)
    dist.all_reduce(x)
    x -= pattern.mul_(world)
    ok = bool((x == world * (world + 1) / 2).all())
    bad = torch.tensor([0 if ok else 1], device="cuda")
    dist.all_reduce(bad)
    del x, pattern
    return int(bad.item())


failures = 0
if rank == 0:
    print(f"{'size':>12} {'time_us':>10} {'algbw_GBs':>10} {'busbw_GBs':>10}  check")
for nbytes in sizes:
    x = torch.ones(nbytes // 4, dtype=torch.float32, device="cuda")
    for _ in range(warmup):
        dist.all_reduce(x)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        dist.all_reduce(x)
    torch.cuda.synchronize()
    dt = (time.perf_counter() - t0) / iters
    del x
    algbw = nbytes / dt / 1e9
    busbw = algbw * 2 * (world - 1) / world
    nbad = check(nbytes)
    failures += nbad
    if rank == 0:
        status = "OK" if nbad == 0 else f"WRONG on {nbad} rank(s)"
        print(f"{nbytes:>12} {dt*1e6:>10.1f} {algbw:>10.2f} {busbw:>10.2f}  {status}",
              flush=True)

# Small-message check (LL protocol path)
nbad = check(4096)
failures += nbad
if rank == 0:
    print("correctness:", "OK (all sizes, all ranks)" if failures == 0
          else f"WRONG ({failures} rank-size failures)", flush=True)
dist.destroy_process_group()
