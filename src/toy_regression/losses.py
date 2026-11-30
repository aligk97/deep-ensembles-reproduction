"""Gaussian scores include the normalization constant."""
from math import log, pi

import torch


def mse(mean, target):
    return (mean - target).square().mean()


def gaussian_log_prob(mean, variance, target):
    return -0.5 * (log(2 * pi) + variance.log() + (target - mean).square() / variance)


def gaussian_nll(mean, variance, target):
    return -gaussian_log_prob(mean, variance, target).mean()


def mixture_nll(member_means, member_variances, target):
    member_log_probs = gaussian_log_prob(member_means, member_variances, target)
    return -(torch.logsumexp(member_log_probs, dim=0) - log(len(member_means))).mean()
