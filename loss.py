"""
loss.py
───────
Supervised Contrastive Loss as described in:
    "Supervised Contrastive Learning" – Khosla et al., NeurIPS 2020
    https://arxiv.org/abs/2004.11362

Key idea
────────
In standard contrastive learning (SimCLR), only the two augmented views of the
*same* image are treated as positives.  Supervised Contrastive (SupCon) loss
additionally treats *all* samples from the **same class** as positives.

For each anchor i the loss is:

    L_i = -1/|P(i)|  ·  Σ_{p ∈ P(i)}  log [
               exp( z_i · z_p / τ )
             / Σ_{a ≠ i} exp( z_i · z_a / τ )
          ]

where
    z_*   = L2-normalised projection-head outputs
    τ     = temperature (TEMPERATURE in config.py)
    P(i)  = all samples in the batch with the same label as i, excluding i itself
    A(i)  = all samples except i  (denominator sums over negatives + other positives)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class SupConLoss(nn.Module):
    """Supervised Contrastive Loss.

    Args:
        temperature (float): Scaling factor τ.  Smaller τ makes the
                             distribution sharper (harder negatives).
    """

    def __init__(self, temperature: float = 0.07):
        super().__init__()
        self.temperature = temperature

    def forward(self, features: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        """
        Args:
            features : Tensor of shape (2N, proj_dim).
                       The two augmented views of a batch of N images are
                       concatenated along dim-0, so row 0 and row N are
                       both views of image 0, etc.
            labels   : Tensor of shape (N,) — one label per *original* image.

        Returns:
            Scalar loss value.
        """
        device = features.device
        N = labels.shape[0]          # number of original images in the batch
        n = 2 * N                    # total rows after stacking both views

        # ── 1. Duplicate labels so they align with the 2N feature rows ────────
        # After repeat: labels[i] == labels[i+N] (both views share the same class)
        labels = labels.repeat(2)    # shape: (2N,)

        # ── 2. L2-normalise features so dot-product equals cosine similarity ──
        features = F.normalize(features, dim=1)   # shape: (2N, proj_dim)

        # ── 3. Compute all-pairs cosine similarity, scaled by temperature ─────
        # sim[i, j] = z_i · z_j / τ
        sim = torch.matmul(features, features.T) / self.temperature  # (2N, 2N)

        # ── 4. Build masks ────────────────────────────────────────────────────
        # self_mask[i,i] = True  →  used to exclude the diagonal (anchor with itself)
        self_mask = torch.eye(n, dtype=torch.bool, device=device)

        # pos_mask[i,j] = True when j has the same label as i AND j ≠ i
        # These are the "positives" for anchor i in the SupCon sense.
        label_eq  = labels.unsqueeze(0) == labels.unsqueeze(1)   # (2N, 2N)
        pos_mask  = label_eq & ~self_mask                         # (2N, 2N)

        # ── 5. Numerical stability: subtract row-wise max before exp ──────────
        # This is the standard log-sum-exp trick; it doesn't change the result
        # because the constant cancels in log(exp(a-c)/exp(b-c)) = a - b.
        sim_max, _ = sim.max(dim=1, keepdim=True)
        sim        = sim - sim_max.detach()

        # ── 6. Denominator: Σ_{a ≠ i} exp(z_i · z_a / τ) ────────────────────
        exp_sim = torch.exp(sim)
        exp_sim = exp_sim.masked_fill(self_mask, 0.0)   # zero out self-similarity
        denom   = exp_sim.sum(dim=1, keepdim=True)      # (2N, 1)

        # ── 7. Log-probability for every pair ────────────────────────────────
        # log p(j | i) = sim[i,j] - log( Σ_{a≠i} exp(sim[i,a]) )
        log_prob = sim - torch.log(denom + 1e-8)        # (2N, 2N)

        # ── 8. Average log-prob over positive pairs for each anchor ──────────
        num_pos   = pos_mask.float().sum(dim=1)          # (2N,)  — might be 0
        # Multiply by pos_mask to keep only positive-pair terms, sum, then average
        loss_per_anchor = -(pos_mask.float() * log_prob).sum(dim=1)
        loss_per_anchor = loss_per_anchor / num_pos.clamp(min=1.0)  # avoid /0

        return loss_per_anchor.mean()
