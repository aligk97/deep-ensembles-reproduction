"""Forward passes on the training device, and CPU double-precision evaluation."""
import torch


def combine(means, variances=None):
    mean = means.mean(dim=0)
    dispersion = (means - mean).square().mean(dim=0)
    aleatoric = variances.mean(dim=0) if variances is not None else None
    return dict(mean=mean, aleatoric=aleatoric,
                epistemic=dispersion if len(means) > 1 else None,
                total_variance=dispersion if aleatoric is None else dispersion + aleatoric)


@torch.inference_mode()
def predict(models, x, device):
    output = [model(x.to(device)) for model in models]
    if isinstance(output[0], tuple):
        means, variances = zip(*output)
        variances = torch.stack(variances).detach().cpu().double()
    else:
        means, variances = output, None
    means = torch.stack(means).detach().cpu().double()
    result = combine(means, variances)
    result.update(std=result["total_variance"].sqrt(), member_means=means, member_variances=variances)
    for key, value in result.items():
        if value is not None and not torch.isfinite(value).all():
            raise FloatingPointError(f"Non-finite predictions in {key}")
    return result
