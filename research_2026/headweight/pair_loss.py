"""Pair loss for one date. Pass training labels only, never inference data."""
import torch
import torch.nn.functional as F

def pair_loss(scores, returns, percentile, mode='A'):
    """percentile is computed on the complete eligible date BEFORE sampling."""
    i, j = torch.triu_indices(len(scores), len(scores), 1, device=scores.device)
    direction = (returns[i] - returns[j]).sign()
    q = torch.maximum(percentile[i], percentile[j])
    if mode == 'A':
        weights = torch.ones_like(q)
    elif mode == 'B':
        weights = 1 + (q > 0.8).float()
    elif mode == 'C':
        weights = 1 + q.pow(4)
    elif mode == 'D':
        weights = 1 - 0.5 * (q > 0.8).float()
    else:
        raise ValueError(mode)
    weights = weights * (direction != 0)
    loss = F.softplus(-direction * (scores[i]-scores[j]))
    return (loss*weights).sum() / weights.sum().clamp_min(1)

if __name__ == '__main__':
    q = torch.arange(1,101).float()/100
    for mode in 'ABCD':
        assert pair_loss(q,q,q,mode) < pair_loss(-q,q,q,mode)
        assert pair_loss(q,q*0,q,mode) == 0
        pred = torch.zeros_like(q,requires_grad=True)
        pair_loss(pred,q,q,mode).backward()
        assert pred.grad[-1] < 0 < pred.grad[0]
    print('Pairwise loss checks passed.')
