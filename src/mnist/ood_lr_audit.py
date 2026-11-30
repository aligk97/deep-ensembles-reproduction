"""Read-only audit of the existing Figure 2/3, OAT and other project results."""
from hashlib import file_digest
import json
from pathlib import Path
import subprocess
from importlib.metadata import version

import numpy as np
import pandas as pd
from scipy.stats import norm
import torch

from .lr_density import OUT, OLD, FINAL, ROOT, GRID, LIMIT, densities
from .run_figure2a import checked_state
from .run_figure3a import checkpoint_audit


def sha(p):
    with p.open("rb") as f:
        return file_digest(f,"sha256").hexdigest()


def audit():
    repo=ROOT.parents[1]
    folder=OUT/"audit"
    folder.mkdir(exist_ok=True,parents=True)
    (OUT/"figures").mkdir(exist_ok=True)
    before=folder/"git_before.txt"
    if not before.exists():
        before.write_bytes(subprocess.check_output(["git","status","--short","--branch"],cwd=repo))
    path=folder/"existing_sha256.json"
    if not path.exists():
        hashes={str(p.relative_to(repo)):sha(p) for p in sorted(ROOT.parent.rglob("*"))
                if p.is_file() and OUT not in p.parents and p not in (OUT.with_suffix(".zip"),OUT.with_suffix(".tmp"))}
        path.write_text(json.dumps(hashes,indent=2))
    settings,manifest=checkpoint_audit(FINAL)
    assert manifest==json.loads((OLD/"checkpoints.json").read_text())
    records=[]
    for p in sorted(FINAL.rglob("*.origin.json")):
        origin=json.loads(p.read_text())
        old=ROOT/"raw/mnist/phase3_standard/checkpoints"/p.parent.name/p.with_suffix("").with_suffix(".pth").name
        assert sha(old)==origin["sha256"] and origin["imported_epochs"]==10
        state=torch.load(old,map_location="cpu",weights_only=True)
        final=checked_state(p.with_suffix("").with_suffix(".pth"),dict(state["config"],**settings["ensemble"]),complete=True)
        assert final["history"][:10]==state["history"] and state["initial_weights_sha256"]==final["initial_weights_sha256"]
        assert all(state[k].numel() for k in ["shuffle_rng","torch_rng","mps_rng"])
        assert all(v["step"].item()==6000 for v in state["optimizer_state_dict"]["state"].values())
        records.append(origin)
    assert len(records)==15
    (folder/"baseline_checkpoint_audit.json").write_text(json.dumps(dict(final_checkpoints=manifest,continued_members=records),indent=2))
    sources = [*sorted((repo/"src/mnist").glob("*.py")), repo/"src/toy_regression/experiment_io.py",
               repo/"src/toy_regression/train_v1_v2_models.py"]
    (folder/"software.json").write_text(json.dumps(dict(
        git_head=subprocess.check_output(["git","rev-parse","HEAD"],cwd=repo,text=True).strip(),
        versions={pkg:version(pkg) for pkg in ["numpy","pandas","scipy","matplotlib","scikit-learn","torch","torchvision","Pillow"]},
        source_sha256={str(p.relative_to(repo)):sha(p) for p in sources}),indent=2))
    oldconfig=json.loads((OLD/"config.json").read_text())
    oat=[]
    for p in sorted((ROOT/"metrics/mnist/phase3_oat").glob("*/runs/*/config.json")):
        entry=json.loads(p.read_text())
        oat.append(dict(file=str(p.relative_to(repo)),sha256=sha(p),protocol=entry))
    assert oldconfig["figure2a_training"]==settings and len(oat)>0
    (folder/"protocols.json").write_text(json.dumps(dict(final_configuration=settings,ood_configuration=oldconfig,oat=oat),indent=2))
    # Compare a discretized KDE to direct, unbinned Gaussian kernels at 65 nodes on the actual data.
    rows=[]
    for dataset in ("MNIST","NotMNIST"):
        with np.load(OLD/"scores"/f"ensemble_42_{dataset}.npz") as f:
            for m,h in zip((1,3,5),f["entropy"]):
                x=GRID[::32,None]
                for setting,_,d,bw in densities(h):
                    if not setting.startswith("reflected"): continue
                    ref=(norm.pdf((x-h)/bw)+norm.pdf((x+h)/bw)+norm.pdf((x-2*LIMIT+h)/bw)).mean(1)/bw
                    error=np.abs(d[::32]-ref).max()/d.max()
                    assert error < .005
                    rows.append(dict(dataset=dataset,M=m,setting=setting,relative_to_peak_max_error=error))
    for _,_,d,_ in densities(np.zeros(100)):
        assert np.isfinite(d).all()
    pd.DataFrame(rows).to_csv(folder/"kde_numerical_check.csv",index=False)


if __name__=="__main__":
    audit()

