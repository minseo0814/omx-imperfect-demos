"""Training-free, segment-level data-quality weights for behaviour cloning.

Each training sample (state, action chunk) is compared with its nearest states
taken from *other* demonstrations. If its chunk disagrees with what those
neighbours did, it is down-weighted. The evidence gate keeps the weight at 1
when no other demonstration visited a similar state: such samples are usually
recoveries from a mistake, which are rare but useful, not wrong.
"""

import numpy as np
import torch

from omx_il.policy import build_dataset


def sample_demo_ids(demos):
    return np.concatenate([np.full(len(demo[1]), i) for i, demo in enumerate(demos)])


def consistency_weights(demos, horizon, neighbours=16, gate=True, block=2048, support=0,
                        tau_scale=2.0):
    """Return (weights, disagreement, evidence_distance) aligned with build_dataset."""
    obs, act = build_dataset(demos, horizon)
    ids = torch.tensor(sample_demo_ids(demos))
    obs_n = torch.tensor((obs - obs.mean(0)) / (obs.std(0) + 1e-6))
    flat = act.reshape(-1, act.shape[-1])
    act_n = torch.tensor((act - flat.mean(0)) / (flat.std(0) + 1e-6)).reshape(len(act), -1)
    disagreement = torch.empty(len(obs))
    evidence = torch.empty(len(obs))
    for start in range(0, len(obs), block):
        stop = min(start + block, len(obs))
        dist = torch.cdist(obs_n[start:stop], obs_n)
        dist[ids[start:stop, None] == ids[None, :]] = float('inf')
        near_dist, near = dist.topk(neighbours, largest=False)
        if support > 0:
            # Distance to the support-th most similar neighbour chunk: a sample is trusted
            # when at least `support` other demos did nearly the same thing here.
            gaps = (act_n[start:stop, None, :] - act_n[near]).norm(dim=2)
            disagreement[start:stop] = gaps.sort(dim=1).values[:, support - 1] / np.sqrt(act_n.shape[1])
        else:
            consensus = act_n[near].median(dim=1).values
            disagreement[start:stop] = (act_n[start:stop] - consensus).norm(dim=1) / np.sqrt(act_n.shape[1])
        evidence[start:stop] = near_dist.mean(dim=1)
    disagreement = disagreement.numpy()
    evidence = evidence.numpy()
    tau = tau_scale * np.median(disagreement)
    consistency = np.exp(-(disagreement / tau) ** 2)
    if gate:
        rho = 2.0 * np.median(evidence)
        trust = np.exp(-(evidence / rho) ** 2)
        weights = 1.0 - trust * (1.0 - consistency)
    else:
        weights = consistency
    return weights.astype(np.float32), disagreement, evidence


def loss_filter_demos(demos, policy, horizon, drop_fraction):
    """Label-free baseline: drop the demos with the highest mean BC loss."""
    losses = []
    with torch.no_grad():
        for demo in demos:
            obs, act = build_dataset([demo], horizon)
            pred = policy(torch.tensor(obs))
            losses.append(float((((pred - torch.tensor(act)) / policy.act_std) ** 2).mean()))
    order = np.argsort(losses)
    keep = order[:len(demos) - int(round(drop_fraction * len(demos)))]
    return [demos[i] for i in sorted(keep)], np.array(losses)
