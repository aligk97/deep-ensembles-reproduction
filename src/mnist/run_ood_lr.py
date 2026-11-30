"""Controlled Figure 3(a) learning-rate training, stability probes and evaluation."""
import argparse
import csv
from functools import partial
import hashlib
from itertools import islice
import json
from time import perf_counter

from filelock import FileLock
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader

from .check_architecture import print_environment
from .classification_metrics import mean_scores, score_totals
from .data import make_loader
from .experiment_config import Config, DEVICE_CHOICES, configure_device
from .lr_density import OUT, OLD, FINAL, METHODS, DATASETS, SIZES, SEEDS
from .notmnist import load_small
from .run_ensemble import fit_member, identity
from .run_figure2a import checked_state, data_digest, member_path, method_settings, paired_loss, sample_config, score
from .run_figure3a import evaluated_passes, prefixes
from .train_baseline import init_model


def stability(method, device):
    cfg = sample_config(method,42,0,Config.data_root)
    model, optimizer = init_model(cfg,device,.1)
    loader = make_loader(cfg,device,train=True)
    ce = nn.CrossEntropyLoss()
    rows = []
    with (OUT/f"stability_{method}.csv").open("w") as stream:
        writer = None
        for step,(x,y) in enumerate(islice(loader,100),1):
            x,y = x.to(device),y.to(device)
            optimizer.zero_grad(set_to_none=True)
            losses = []
            def observed_ce(logits,labels):
                loss = ce(logits,labels)
                losses.append(loss.item())
                return loss
            before = model.output.weight.detach().clone()
            loss = (paired_loss(model,x,y,observed_ce,method=method) if method=="fgsm"
                    else observed_ce(model(x),y))
            loss.backward()
            grad = torch.stack([p.grad.norm() for p in model.parameters()]).norm().item()
            optimizer.step()
            update = (model.output.weight.detach()-before).norm().item()
            row = dict(batch=step, clean=losses[0], perturbed=losses[1] if len(losses)>1 else None,
                       total=loss.item(), grad_norm=grad, output_weight_update_norm=update)
            if writer is None:
                writer = csv.DictWriter(stream,fieldnames=row.keys())
                writer.writeheader()
            writer.writerow(row)
            stream.flush()
            if not np.isfinite([*losses,row["total"],grad,update]).all() or min(update,grad)<=0:
                raise FloatingPointError(f"Unstable {method} probe at batch {step}")
            rows.append(row["total"])
    if np.mean(rows[-20:]) >= np.mean(rows[:20]):
        raise FloatingPointError(f"{method} probe failed to progress")
    print(method,"100-batch stability passed",np.mean(rows[:20]),np.mean(rows[-20:]),flush=True)


def train(device):
    if not (OUT/"phase_a.md").is_file():
        raise RuntimeError("Phase A is incomplete")
    env = print_environment(device)
    trainset = make_loader(Config(download=False),device,train=True).dataset
    digest = data_digest(trainset)
    previous = json.loads((FINAL/"config.json").read_text())
    settings = {}
    for method in METHODS:
        ref = previous[method]
        if method_settings(method,ref["environment"],digest)!=ref or len(trainset)!=60000:
            raise ValueError("Baseline training configuration mismatch")
        settings[method]=dict(ref,learning_rate=.1,run_id=OUT.name,environment=env)
    config = OUT/"config.json"
    if config.exists() and json.loads(config.read_text())!=settings:
        raise ValueError("Incompatible training environment or protocol")
    config.write_text(json.dumps(settings,indent=2))
    for method in METHODS:
        stability(method,device)
    for method in METHODS:
        print("Full training",method,flush=True)
        loss = partial(paired_loss,method="fgsm") if method=="fgsm" else None
        for seed in SEEDS:
            for i in range(5):
                cfg=sample_config(method,seed,i,Config.data_root)
                p=member_path(OUT,method,seed,i)
                p.parent.mkdir(exist_ok=True,parents=True)
                hist=OUT/"histories"/method/p.parent.name/p.with_suffix(".csv").name
                hist.parent.mkdir(exist_ok=True,parents=True)
                expected=identity(settings[method],cfg)
                if p.exists():
                    checked_state(p,expected)
                fit_member(settings[method],cfg,trainset,device,p,hist,env,batch_loss=loss)
                state=checked_state(p,expected,complete=True)
                baseline=checked_state(member_path(FINAL,method,seed,i),identity(previous[method],cfg),complete=True)
                if (state["initial_weights_sha256"]!=baseline["initial_weights_sha256"] or
                        not torch.equal(state["shuffle_rng"],baseline["shuffle_rng"])):
                    raise ValueError(f"Member pairing failed: {p}")
    print("30 complete paired checkpoints",flush=True)


def evaluate(device):
    settings=json.loads((OUT/"config.json").read_text())
    ref=json.loads((OLD/"config.json").read_text())
    id_loader=make_loader(Config(download=False),device,train=False)
    unknown,_,samples,meta=load_small(Config.data_root/"notMNIST_small.zip")
    if (meta!=ref["notmnist"] or len(unknown)!=18724 or len(meta["skipped"])!=2 or
        data_digest(id_loader.dataset)!=ref["mnist_test_sha256"] or len(id_loader.dataset)!=10000):
        raise ValueError("Dataset checksum or counts mismatch")
    pd.testing.assert_frame_equal(pd.DataFrame(samples),pd.read_csv(OLD/"notmnist_manifest.csv"))
    y=id_loader.dataset.targets
    pd.testing.assert_frame_equal(pd.DataFrame(dict(index=range(len(y)),sample_id=[f"MNIST/test/{i}" for i in range(len(y))],
                                                     digit=y.numpy())),pd.read_csv(OLD/"mnist_manifest.csv"))
    loaders=(id_loader,DataLoader(unknown,batch_size=100,shuffle=False))
    rows,timings,manifest=[],[],[]
    for method in METHODS:
        for seed in SEEDS:
            for i in range(5):
                cfg=sample_config(method,seed,i,Config.data_root)
                path=member_path(OUT,method,seed,i)
                state=checked_state(path,identity(settings[method],cfg),complete=True)
                manifest.append(dict(path=str(path.relative_to(OUT)),sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                                     epoch=state["epoch"],method=method,seed=seed,member_index=i,model_seed=cfg.seeds[0],
                                     shuffle_seed=cfg.seeds[1],initial_weights_sha256=state["initial_weights_sha256"],
                                     training_seconds=sum(r["seconds"] for r in state["history"])))
            rows.extend(score(settings[method],seed,id_loader,device,OUT,Config.data_root))
    pd.DataFrame(manifest).to_csv(OUT/"checkpoint_manifest.csv",index=False)
    classification=pd.DataFrame(rows).rename(columns=dict(ensemble_size="M",experiment_seed="seed"))
    classification.to_csv(OUT/"classification_new.csv",index=False)
    cmp=classification.set_index(["method","seed","M"])
    folder=OUT/"scores"/"lr_0.1"
    folder.mkdir(parents=True,exist_ok=True)
    for dataset,loader,labels in zip(DATASETS,loaders,(y,unknown.tensors[1]),strict=True):
        for method in METHODS:
            for seed in SEEDS:
                values=[]
                passes=evaluated_passes(OUT,settings[method],seed,loader,device,dataset,timings)
                for m,logp,data in prefixes(passes,labels):
                    if dataset=="MNIST":
                        expected=cmp.loc[(method,seed,m)]
                        for k,v in mean_scores(score_totals(logp,labels),len(labels)).items():
                            np.testing.assert_allclose(expected[k],v,atol=1e-10)
                    values.append(data)
                np.savez_compressed(folder/f"{method}_{seed}_{dataset}.npz",
                                    **{k:np.stack([v[k] for v in values]) for k in values[0]})
    pd.DataFrame(timings).to_csv(OUT/"inference_timing.csv",index=False)
    (OUT/"dataset_checks.json").write_text(json.dumps(dict(notmnist=meta,mnist_sha256=ref["mnist_test_sha256"],
            mnist_manifest_verified=True,notmnist_manifest_verified=True,classification_metrics_verified=True),indent=2))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase",choices=["train","evaluate"])
    parser.add_argument("--device",choices=DEVICE_CHOICES,default="auto")
    args=parser.parse_args()
    device=configure_device(args.device)
    start=perf_counter()
    with FileLock(str(OUT/"run.lock"),timeout=0):
        (train if args.phase=="train" else evaluate)(device)
        (OUT/f"{args.phase}_runtime.json").write_text(json.dumps(dict(seconds=perf_counter()-start,device=str(device))))

