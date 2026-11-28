import sys, importlib.util
sys.stdout.reconfigure(encoding="utf-8")
root = sys.argv[1]
spec = importlib.util.spec_from_file_location("cfgmod", root + "/src/model/config.py")
m = importlib.util.module_from_spec(spec)
sys.modules["cfgmod"] = m
spec.loader.exec_module(m)
MC = m.ModelConfig
for n in ["base512", "moe4", "longctx2048"]:
    c = MC.from_yaml(root + f"/configs/{n}.yaml")
    print(f"{n:12s} total={c.n_params()/1e6:6.2f}M active={c.n_params_active()/1e6:6.2f}M "
          f"moe={c.use_moe} max_seq={c.max_seq} ratio={c.moe_total_ratio:.2f}x "
          f"compute={c.compute_ratio_vs_dense():.2f}x")
