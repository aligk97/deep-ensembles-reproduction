"""Inference-only MNIST/NotMNIST Figure 3(a); run with the final Figure 2(a) checkpoints."""

import argparse
from hashlib import sha256
import json
import math
from pathlib import Path
from time import perf_counter
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
import pandas as pd
import sklearn
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve
import torch
from torch.utils.data import DataLoader
from filelock import FileLock

from ..toy_regression.experiment_io import write_csv, write_json
from .check_architecture import print_environment
from .classification_metrics import mean_scores, score_totals
from .data import make_loader
from .ensemble import predict_log_probs
from .experiment_config import Config, DEVICE_CHOICES, configure_device, set_seed
from .model import MNISTMLP
from .notmnist import load_small
from .run_ensemble import identity
from .run_figure2a import RUN as FINAL, SEEDS, SIZES, checked_state, member_path, method_settings, sample_config, data_digest
from .run_oat import default_results_dir

RUN = "mnist_notmnist_figure3a"
METHODS = ("ensemble", "random", "fgsm", "mc_dropout")
DATASETS = ("MNIST", "NotMNIST")
BINS = np.linspace(0, math.log(10), 49)


def entropy(p):
    if not p.isfinite().all() or (p < 0).any() or p.shape[-1] != 10:
        raise ValueError("Invalid predictive distribution")
    torch.testing.assert_close(p.sum(-1), torch.ones_like(p[:, 0]), atol=1e-9, rtol=0)
    h = -torch.special.xlogy(p, p).sum(-1)
    if h.min() < -1e-10 or h.max() > math.log(10) + 1e-10:
        raise ValueError("Entropy outside theoretical support")
    return h.clamp(0, math.log(10))


def prefixes(predictions, labels):
    log_sum = member_h = None
    for m, (logp, y) in enumerate(predictions, 1):
        if not torch.equal(y, labels):
            raise ValueError("Inference ordering mismatch")
        h = entropy(logp.exp())
        log_sum = logp if m == 1 else torch.logaddexp(log_sum, logp)
        member_h = h if m == 1 else member_h + h
        if m in SIZES:
            mix = log_sum - math.log(m)
            p = mix.exp()
            h_mix = entropy(p)
            js = h_mix - member_h / m
            if js.min() < -1e-9 or (m == 1 and js.abs().max() > 1e-10):
                raise ValueError("Invalid member disagreement")
            confidence, digit = p.max(-1)
            yield m, mix, dict(entropy=h_mix.numpy(), msp=confidence.numpy(), digit=digit.numpy().astype("uint8"),
                               disagreement=js.clamp_min(0).numpy())


def detection(known, unknown):
    scores = np.concatenate((known, unknown))
    y = np.repeat([0, 1], [len(known), len(unknown)])
    fpr, tpr, _ = roc_curve(y, scores, drop_intermediate=False)
    return dict(auroc=float(roc_auc_score(y, scores)), aupr_out=float(average_precision_score(y, scores)),
                fpr95=float(fpr[np.flatnonzero(tpr >= .95)[0]]))


def checkpoint_audit(final):
    configs = json.loads((final / "config.json").read_text())
    records = []
    for method in METHODS:
        s = configs[method]
        if s != method_settings(method, s["environment"], s["train_sha256"]):
            raise ValueError(f"Incompatible Figure 2(a) configuration: {method}")
        for seed in SEEDS:
            for i in range(1 if method == "mc_dropout" else 5):
                path = member_path(final, method, seed, i)
                cfg = sample_config(method, seed, i, Config.data_root)
                state = checked_state(path, identity(s, cfg), complete=True)
                model = MNISTMLP(cfg.dropout_p)
                model.load_state_dict(state["model_state_dict"], strict=True)
                records.append(dict(path=str(path.relative_to(final)), sha256=sha256(path.read_bytes()).hexdigest(),
                                    method=method, outer_seed=seed, member_index=i, model_seed=cfg.seeds[0],
                                    epoch=state["epoch"], train_samples=s["train_samples"]))
    return configs, records


def evaluated_passes(final, settings, seed, loader, device, split, timings):
    method = settings["method"]
    mc = method == "mc_dropout"
    model = MNISTMLP(settings["dropout_p"]).to(device)
    previous = None
    for i in range(5):
        if not mc or i == 0:
            cfg = sample_config(method, seed, i, Config.data_root)
            state = checked_state(member_path(final, method, seed, i), identity(settings, cfg), complete=True)
            model.load_state_dict(state["model_state_dict"])
            del state
        if mc and i == 0:
            set_seed(2_000_000_000 + seed + (1_000_000 if split == "NotMNIST" else 0))
            before = {k: v.clone() for k, v in model.state_dict().items()}
        start = perf_counter()
        logp, y = predict_log_probs(model, loader, device, mc_dropout=mc)
        timings.append(dict(method=method, seed=seed, dataset=split, pass_index=i+1, seconds=perf_counter()-start))
        if mc:
            if previous is not None and torch.equal(previous, logp):
                raise ValueError("Identical consecutive MC predictions")
            previous = logp
            if any(not torch.equal(v, before[k]) for k, v in model.state_dict().items()):
                raise ValueError("MC inference changed parameters or BatchNorm buffers")
        yield logp, y


def aggregate(df, keys, metrics):
    result = df.groupby(keys, sort=False)[metrics].agg(["mean", "std"])
    if not (df.groupby(keys).seed.nunique() == 3).all() or not (df.groupby(keys).size() == 3).all():
        raise ValueError("Missing or duplicated outer seed")
    result.columns = ["_".join(pair) for pair in result.columns]
    return result.reset_index()


def summarize(out, counts):
    dataset_rows, comparisons, histograms, letters = [], [], [], []
    manifest = pd.read_csv(out / "notmnist_manifest.csv")
    for method in METHODS:
        for seed in SEEDS:
            buffers = {}
            for split in DATASETS:
                with np.load(out / "scores" / f"{method}_{seed}_{split}.npz") as f:
                    buffers[split] = {k: f[k] for k in f.files}
            for i, m in enumerate(SIZES):
                key = dict(method=method, seed=seed, M=m)
                for split in DATASETS:
                    a = buffers[split]
                    h, conf = a["entropy"][i], a["msp"][i]
                    assert len(h) == counts[split]
                    dataset_rows.append(dict(**key, dataset=split, n=len(h), entropy_mean=h.mean(),
                        entropy_median=np.median(h), entropy_sd_examples=h.std(ddof=1), msp_mean=conf.mean(),
                        disagreement_mean=a["disagreement"][i].mean(), fraction_entropy_below_0_1=(h < .1).mean()))
                    density, _ = np.histogram(h, bins=BINS, density=True)
                    if not np.isclose(np.dot(density, np.diff(BINS)), 1):
                        raise ValueError("Invalid histogram normalization")
                    histograms.extend(dict(**key,dataset=split, left=l,right=r,density=v)
                                      for l,r,v in zip(BINS[:-1],BINS[1:],density,strict=True))
                    if split == "NotMNIST":
                        for letter, idx in manifest.groupby("letter").indices.items():
                            digit = np.bincount(a["digit"][i,idx],minlength=10).argmax()
                            letters.append(dict(**key,letter=letter,n=len(idx),entropy_mean=h[idx].mean(),
                                msp_mean=conf[idx].mean(),fraction_entropy_below_0_1=(h[idx]<.1).mean(),
                                most_predicted_digit=digit))
                id_, ood = (buffers[s] for s in DATASETS)
                comparison = dict(**key, ood_prevalence=counts["NotMNIST"]/sum(counts.values()),
                                  entropy_gap=ood["entropy"][i].mean()-id_["entropy"][i].mean())
                for field in ("entropy","msp"):
                    a,b = id_[field][i],ood[field][i]
                    if field == "msp":
                        a,b = 1-a,1-b
                    comparison.update({field+"_"+k:v for k,v in detection(a,b).items()})
                comparisons.append(comparison)
    ds, det = pd.DataFrame(dataset_rows), pd.DataFrame(comparisons)
    assert len(ds)==72 and len(det)==36
    ds.to_csv(out/"dataset_per_seed.csv", index=False)
    det.to_csv(out/"detection_per_seed.csv", index=False)
    aggregate(ds,["method","dataset","M"],list(ds.columns[5:])).to_csv(out/"dataset_mean_std.csv",index=False)
    aggregate(det,["method","M"],list(det.columns[3:])).to_csv(out/"detection_mean_std.csv",index=False)
    pd.DataFrame(histograms).to_csv(out/"histograms.csv", index=False)
    pd.DataFrame(letters).to_csv(out/"letters.csv", index=False)


def evaluate(args, out):
    start = perf_counter()
    final = args.final
    settings, manifest = checkpoint_audit(final)
    device = configure_device(args.device)
    env = print_environment(device)
    cfg = Config(batch_size=args.batch_size, data_root=args.data_root, download=False)
    known = make_loader(cfg, device, train=False)
    if len(known.dataset) != 10_000:
        raise ValueError("Expected 10,000 official MNIST test images")
    unknown, ood_pixels, samples, meta = load_small(args.archive)
    pixels = {"MNIST":known.dataset.data, "NotMNIST":ood_pixels}
    for split, image_array in pixels.items():
        ds = known.dataset if split=="MNIST" else unknown
        for idx in (0,len(ds)//2,len(ds)-1):
            x, _ = ds[idx]
            assert x.dtype==torch.float32 and x.shape==(1,28,28)
            torch.testing.assert_close(x[0], image_array[idx].float()/255)
    write_csv(out/"notmnist_manifest.csv",samples)
    write_csv(out/"mnist_manifest.csv",[dict(index=i,sample_id=f"MNIST/test/{i}",digit=int(y))
                                       for i,y in enumerate(known.dataset.targets)])
    write_json(out/"checkpoints.json",manifest)
    write_json(out/"config.json",dict(figure2a_training=settings, backend=env, batch_size=args.batch_size,
                 prefixes=SIZES, outer_seeds=SEEDS, bins=BINS.tolist(), sklearn=sklearn.__version__,
                 mc_seed="ID: outer seed + 2000000000; OOD: outer seed + 2001000000",
                 notmnist=meta, mnist_test_sha256=data_digest(known.dataset), mnist_count=len(known.dataset),
                 polarity={k:dict(corner_mean=float(v[:,0,0].float().mean()/255),
                                  center_mean=float(v[:,12:16,12:16].float().mean()/255)) for k,v in pixels.items()}))
    (out/"scores").mkdir(exist_ok=True)
    timings, checks = [], []
    ref = pd.read_csv(final/"per_seed.csv").set_index(["method","experiment_seed","ensemble_size"])
    for split,loader in (("MNIST",known),("NotMNIST", DataLoader(unknown,batch_size=args.batch_size,shuffle=False))):
        labels = known.dataset.targets if split=="MNIST" else unknown.tensors[1]
        for method in METHODS:
            for seed in SEEDS:
                predictions = evaluated_passes(final,settings[method],seed,loader,device,split,timings)
                values = []
                for m, mixture, data in prefixes(predictions,labels):
                    values.append(data)
                    if split == "MNIST":
                        metrics = mean_scores(score_totals(mixture,labels),len(labels))
                        old = ref.loc[(method,seed,m)]
                        checks.append(dict(method=method,seed=seed,M=m,**{k: float(metrics[k]-old[k])
                                      for k in ("accuracy","classification_error","nll","brier_score")}))
                np.savez_compressed(out/"scores"/f"{method}_{seed}_{split}.npz",
                                    **{k:np.stack([v[k] for v in values]) for k in values[0]})
            print(f"{split} · {method} · 3 seeds complete",flush=True)
    write_csv(out/"figure2a_metric_deltas.csv", checks)
    write_csv(out/"inference_timing.csv", timings)
    counts = {k:len(v) for k,v in pixels.items()}
    summarize(out,counts)
    from .figure3a_report import save_example_pixels
    save_example_pixels(out,pixels,known.dataset.targets.numpy(),np.array([r["letter"] for r in samples]))
    if any(sha256((final/r["path"]).read_bytes()).hexdigest()!=r["sha256"] for r in manifest):
        raise RuntimeError("Checkpoint hash changed")
    write_json(out/"runtime.json",dict(checkpoints_verified=len(manifest),inference_seconds=sum(r["seconds"] for r in timings),
               evaluation_and_tables_seconds=perf_counter()-start,device=str(device),n_id=counts["MNIST"],n_ood=counts["NotMNIST"]))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device",choices=DEVICE_CHOICES,default="auto")
    p.add_argument("--batch-size",type=int,default=100)
    p.add_argument("--data-root",type=Path,default=Config.data_root)
    p.add_argument("--archive",type=Path,default=Config.data_root/"notMNIST_small.zip")
    p.add_argument("--final",type=Path,default=default_results_dir()/FINAL)
    p.add_argument("--output",type=Path,default=default_results_dir()/RUN)
    p.add_argument("--report-only",action="store_true")
    args=p.parse_args()
    out=args.output.resolve()
    if out == args.final.resolve() or args.final.resolve() in out.parents:
        p.error("Choose an output directory separate from Figure 2(a)")
    out.mkdir(parents=True,exist_ok=True)
    with FileLock(str(out.parent/(out.name+".lock")),timeout=0):
        if not args.report_only:
            evaluate(args,out)
        from .figure3a_report import render
        render(out)
        archive = out.parent/(out.name+".zip")
        temporary = archive.with_suffix(".tmp")
        with ZipFile(temporary,"w",ZIP_DEFLATED) as z:
            for f in sorted(out.rglob("*")):
                if f.is_file():
                    z.write(f,f.relative_to(out.parent))
        temporary.replace(archive)
        print(archive)


if __name__=="__main__":
    main()
