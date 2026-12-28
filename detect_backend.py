"""Report which multi-node backends this vLLM image supports.

Prints one line: "<backend> <details>", where backend is
  mp   - vLLM's own multi-node multiprocessing launcher (--nnodes/--node-rank/--master-addr)
  ray  - Ray is installed (image or $RAY_PYDIR from 01b_install_ray.sh)
  none - neither; run 01b_install_ray.sh or use a newer image
"""
import dataclasses
import shutil

details = []
try:
    import vllm
    details.append(f"vllm={vllm.__version__}")
    from vllm.engine.arg_utils import EngineArgs
    fields = {f.name for f in dataclasses.fields(EngineArgs)}
except Exception as e:  # noqa: BLE001
    details.append(f"vllm-import-error={e!r}")
    fields = set()

mp = {"nnodes", "node_rank", "master_addr"} <= fields
try:
    import ray
    ray_ok = shutil.which("ray") is not None
    details.append(f"ray={ray.__version__}" + ("" if ray_ok else "(no CLI)"))
except ImportError:
    ray_ok = False
    details.append("ray=missing")
details.append(f"mp_multinode={mp}")

print("mp" if mp else "ray" if ray_ok else "none", " ".join(details))
