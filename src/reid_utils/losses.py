"""The identity and triplet losses of the generic baselines, written out.

The PersonViT runs of the study take their losses from pytorch-metric-learning
and apply them to a single feature, the one after the neck. The two generic
baselines of Phase 0 are trained instead with the objective of the recipes
they follow, TransReID for the ViT-Small and the strong baseline of Luo et al.
for the ResNet-50, and that objective uses the two sides of the neck for two
different purposes:

- the feature before the neck is trained by a batch-hard triplet loss, which
  works on Euclidean distances between unnormalised vectors;
- the feature after the neck goes through a linear classifier over the
  training identities, trained by a cross-entropy loss.

The batch normalisation between the two is what lets them coexist: the
classifier prefers features that are separable by hyperplanes through the
origin, the triplet loss features that are compact in Euclidean space, and
the neck gives each loss a feature of its own. Retrieval uses the feature
after the neck, normalised, as for every other model of the study.

The two recipes differ in two details, both kept here as options: TransReID
uses the soft-margin form of the triplet loss and no label smoothing, Luo et
al. a margin of 0.3 and a label smoothing of 0.1. The two terms are summed
with equal weights in both.

Everything below is written with tensor operations only, so that each step of
the objective can be read and checked against its definition.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


def pairwise_euclidean(features):
    """Return the matrix of Euclidean distances between the rows of features.

    The expansion |a - b|^2 = |a|^2 + |b|^2 - 2 a.b needs one matrix product
    instead of a loop over pairs. Rounding can make the result slightly
    negative on the diagonal, so it is clamped before the square root, whose
    gradient would otherwise be infinite at zero. The computation runs in
    single precision even under mixed precision: the subtraction of two large
    squared norms loses most of its digits in half precision.
    """
    with torch.autocast(device_type=features.device.type, enabled=False):
        x = features.float()
        squared = x.pow(2).sum(dim=1, keepdim=True)
        dist = squared + squared.t() - 2.0 * (x @ x.t())
        return dist.clamp(min=1e-12).sqrt()


def hardest_pairs(dist, labels):
    """For every anchor, the farthest positive and the closest negative.

    The positives of an anchor are the crops of its identity, itself included,
    at distance zero: an anchor whose identity has no other crop in the batch
    therefore contributes only through its closest negative. An anchor with no
    negative in the batch gets an infinite distance, which the caller drops.
    """
    same = labels.unsqueeze(0) == labels.unsqueeze(1)
    farthest_positive = dist.masked_fill(~same, float('-inf')).max(dim=1).values
    closest_negative = dist.masked_fill(same, float('inf')).min(dim=1).values
    return farthest_positive, closest_negative


class BatchHardTriplet(nn.Module):
    """Batch-hard triplet loss of Hermans et al., with or without a margin.

    With a margin m the loss of an anchor is max(0, d_ap - d_an + m), zero once
    its closest negative is farther than its farthest positive by at least m.
    Without one it is the soft-margin form log(1 + exp(d_ap - d_an)), which
    never reaches zero and keeps pushing the two distances apart.
    """

    def __init__(self, margin=0.3):
        super().__init__()
        self.margin = margin

    def forward(self, features, labels):
        positive, negative = hardest_pairs(pairwise_euclidean(features), labels)
        valid = torch.isfinite(negative)
        if not valid.any():
            return features.sum() * 0.0
        gap = positive[valid] - negative[valid]
        if self.margin is None:
            return F.softplus(gap).mean()
        return F.relu(gap + self.margin).mean()


class LabelSmoothingCrossEntropy(nn.Module):
    """Cross-entropy against targets that keep epsilon of their mass uniform.

    The target of a crop is 1 - epsilon on its identity plus epsilon / K on
    every one of the K identities. Expanding the cross-entropy against that
    target gives (1 - epsilon) times the usual negative log-likelihood plus
    epsilon times the mean negative log-probability over all identities, which
    is what is computed. With epsilon zero it is the plain cross-entropy.
    """

    def __init__(self, epsilon=0.1):
        super().__init__()
        self.epsilon = epsilon

    def forward(self, logits, labels):
        log_probs = F.log_softmax(logits.float(), dim=1)
        nll = -log_probs.gather(1, labels.unsqueeze(1)).squeeze(1)
        uniform = -log_probs.mean(dim=1)
        return ((1.0 - self.epsilon) * nll + self.epsilon * uniform).mean()


class IdentityTripletLoss(nn.Module):
    """Cross-entropy over the training identities plus a batch-hard triplet.

    The loss owns the identity classifier, a linear layer without bias whose
    weights start from a normal distribution of standard deviation 0.001, as
    in both recipes. Its parameters are trained with the model, by the same
    optimiser and schedule, and the classifier is discarded after training:
    the identities it knows are never queried.

    takes_neck_pair tells the training loop to pass the features before and
    after the neck instead of the embedding alone.
    """

    takes_neck_pair = True

    def __init__(self, embedding_dim, num_classes, margin=0.3,
                 label_smoothing=0.1):
        super().__init__()
        self.classifier = nn.Linear(embedding_dim, num_classes, bias=False)
        nn.init.normal_(self.classifier.weight, std=0.001)
        self.identity = LabelSmoothingCrossEntropy(label_smoothing)
        self.triplet = BatchHardTriplet(margin)

    def forward(self, before_neck, after_neck, labels):
        identity = self.identity(self.classifier(after_neck), labels)
        triplet = self.triplet(before_neck, labels)
        return identity + triplet
