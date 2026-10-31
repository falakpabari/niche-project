import hashlib, json, os, time, fcntl, yaml, pandas as pd

def load_config(path=None):
    path = path or os.environ.get("NT_CONFIG", os.path.join(os.path.dirname(__file__), "..", "config.yaml"))
    with open(path) as f:
        return yaml.safe_load(f)

def chash(cfg, *blocks):
    """Short hash of the named top-level config blocks (and nothing else)."""
    sub = {b: cfg[b] for b in blocks}
    return hashlib.sha1(json.dumps(sub, sort_keys=True, default=str).encode()).hexdigest()[:8]

def P(cfg, key, *parts):
    d = os.path.join(cfg["paths"]["root"], cfg["paths"][key], *parts)
    os.makedirs(os.path.dirname(d) if os.path.splitext(d)[1] else d, exist_ok=True)
    return d

def log_runs(cfg, rows):
    """Append rows (dicts with step, config_hash, section, setting, metric, value, [extra]) to results/runs.csv."""
    path = os.path.join(cfg["paths"]["root"], cfg["paths"]["results"], "runs.csv")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    t = time.strftime("%Y-%m-%d %H:%M:%S")
    df = pd.DataFrame([{**r, "time": t} for r in rows])
    with open(path, "a") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        df.to_csv(f, header=(f.tell() == 0), index=False)
        fcntl.flock(f, fcntl.LOCK_UN)

def setting_names(cfg):
    g = cfg["graph"]
    names = [f"radius_{r}" for r in g["radius_um"]] + [f"knn_{k}" for k in g["knn_k"]]
    names += [f"delaunay_{'none' if d is None else d}" for d in g["delaunay_max_edge_um"]]
    return names

def parse_setting(name):
    kind, val = name.split("_")
    return kind, (None if val == "none" else float(val))

def save_fig(fig, cfg, name):
    base = P(cfg, "figures", name)
    fig.savefig(base + ".png", dpi=130, bbox_inches="tight")
    fig.savefig(base + ".pdf", bbox_inches="tight")
