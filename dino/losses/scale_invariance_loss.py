"""Cross-scale invariance penalty on the backbone representation.

For the views ``s`` of one jet with representations ``r_s`` the loss is the mean over
views of ``1 - cos(r_s, r_bar)``, where ``r_bar`` is the mean of the unit vectors
``r_s / |r_s|``. It is zero when all views of a jet have the same direction.

Config example
--------------
.. code-block:: yaml

    loss_params:
      scale_invariance:
        weight: 1.0
"""

import torch
import torch.nn.functional as F


def scale_invariance_loss(view_reps: list[torch.Tensor]) -> torch.Tensor:
    """Return the penalty averaged over views and jets (computed in float32).

    Args:
        view_reps: one ``(B, D)`` tensor per view; row ``i`` of every tensor is jet ``i``.
    """
    if len(view_reps) < 2:
        raise ValueError(f"Need at least 2 views, got {len(view_reps)}")
    reps = torch.stack([rep.float() for rep in view_reps], dim=1)  # (B, V, D)
    reps = F.normalize(reps, dim=-1)
    center = F.normalize(reps.mean(dim=1, keepdim=True), dim=-1)
    return (1.0 - (reps * center).sum(dim=-1)).mean()
