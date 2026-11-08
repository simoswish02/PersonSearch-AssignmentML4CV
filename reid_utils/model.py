"""Building, loading and freezing the PersonViT Re-ID model.

The upstream repository builds its models through a yacs configuration and a
factory, make_model.build_transformer, that carries five classifier variants,
four backbone families and a training branch this study never takes. What the
study actually needs is a transformer, a batch normalisation neck and an
embedding: with REDUCE_FEAT_DIM false there is no feature reduction layer, with
DROPOUT_RATE zero the training and evaluation forward paths are numerically
identical, and the classifier is replaced by an identity because the losses
come from pytorch-metric-learning rather than from a learnt class matrix.

PersonViT is therefore reimplemented here in a few lines on top of the single
vendored backbone file, instead of cloning the whole repository. The attribute
names base and bottleneck are the upstream ones, so every checkpoint published
by the authors and every checkpoint produced by this study loads key for key.

The one habit deliberately not inherited is upstream's loader, which wraps each
tensor copy in a bare except and continues. A checkpoint trained at another
input size would silently keep a randomly initialised position embedding and
nothing would say so. load_pretrained here resizes the position embedding when
the patch grid disagrees, counts what happened, and refuses a load that matched
almost nothing.
"""

import os
import re

import torch
import torch.nn as nn

from .personvit_backbone import (resize_pos_embed,
                                 vit_base_patch16_224_TransReID,
                                 vit_small_patch16_224_TransReID)


# --- Architectures ----------------------------------------------------------

# The factory plus the embedding width. The width cannot be read back from the
# built module in the general case: TransReID.__init__ hardcodes in_planes to
# 768 whatever the embedding dimension is, and only the small factory patches
# it afterwards.
ARCHITECTURES = {
    'vit_small': (vit_small_patch16_224_TransReID, 384),
    'vit_base':  (vit_base_patch16_224_TransReID,  768),
}

# The upstream defaults this study runs under, taken from config/defaults.py.
# SIE is off, so sie_xishu never reaches the forward pass; it is passed anyway
# so that the construction call reads like the configuration it replaces.
BACKBONE_KWARGS = dict(stride_size=16, drop_path_rate=0.1, drop_rate=0.0,
                       attn_drop_rate=0.0, camera=0, view=0, sie_xishu=3.0,
                       local_feature=False, pool_method=None, stem_conv=False)


class PersonViT(nn.Module):
    """PersonViT backbone with the BNNeck head, returning one embedding.

    num_classes is left at the backbone default of 1000. That dead ImageNet
    head is present in every published checkpoint, because the upstream
    factories never override the default either, so keeping it is what makes a
    checkpoint load complete rather than two keys short.
    """

    def __init__(self, arch, img_size=(256, 128), neck_feat='after'):
        super().__init__()
        if arch not in ARCHITECTURES:
            raise ValueError('unknown architecture ' + str(arch) +
                             ', expected one of ' + str(sorted(ARCHITECTURES)))
        factory, width = ARCHITECTURES[arch]
        self.arch = arch
        self.in_planes = width
        self.neck_feat = neck_feat
        self.base = factory(img_size=list(img_size), **BACKBONE_KWARGS)
        self.bottleneck = nn.BatchNorm1d(width)
        self.bottleneck.bias.requires_grad_(False)
        # Kept so the module reads like the one it replaces, and so a
        # checkpoint saved from either shape has the same key set.
        self.classifier = nn.Identity()

    def forward(self, x):
        """Return the embedding, unnormalised. The caller applies L2."""
        global_feat = self.base(x)
        feat = self.bottleneck(global_feat)
        return feat if self.neck_feat == 'after' else global_feat


# --- Loading ----------------------------------------------------------------

def _unwrap(state):
    """Peel the wrappers the published checkpoints are saved under."""
    for key in ('model_state_dict', 'model', 'state_dict', 'module'):
        if isinstance(state, dict) and isinstance(state.get(key), dict):
            state = state[key]
    return dict((k.replace('module.', ''), v) for k, v in state.items())


def load_pretrained(model, path, min_loaded=0.9, verbose=True):
    """Load a checkpoint into a PersonViT and report exactly what happened.

    The position embedding is resized when the checkpoint was trained on a
    different patch grid, which is the only mismatch worth repairing rather
    than reporting. Everything else that does not line up is counted and shown.

    Raises when the fraction of the model's own tensors that were filled falls
    below min_loaded, because a nearly empty load is a wrong-file mistake and
    silently continuing from random weights wastes a whole training run.
    """
    state = _unwrap(torch.load(path, map_location='cpu', weights_only=False))
    own = model.state_dict()

    if 'pos_embed' in state and state['pos_embed'].shape != own['pos_embed'].shape:
        state['pos_embed'] = resize_pos_embed(
            state['pos_embed'], own['pos_embed'],
            model.base.patch_embed.num_y, model.base.patch_embed.num_x, 1)

    mismatched = [k for k, v in state.items()
                  if k in own and v.shape != own[k].shape]
    for k in mismatched:
        del state[k]

    report = model.load_state_dict(state, strict=False)
    loaded = len(own) - len(report.missing_keys)
    stats = dict(loaded=loaded, total=len(own),
                 missing=len(report.missing_keys),
                 unexpected=len(report.unexpected_keys),
                 mismatched=len(mismatched))

    if verbose:
        print('  loaded ' + str(loaded) + '/' + str(len(own)) +
              ' tensors from ' + str(path))
        for label, keys in (('missing', report.missing_keys),
                            ('unexpected', report.unexpected_keys),
                            ('shape mismatch', mismatched)):
            if keys:
                shown = ', '.join(sorted(keys)[:4])
                more = ' and %d more' % (len(keys) - 4) if len(keys) > 4 else ''
                print('  ' + label + ': ' + shown + more)

    if loaded < min_loaded * len(own):
        raise RuntimeError(
            'only %d of %d tensors were filled from %s. This is almost '
            'certainly the wrong checkpoint for this architecture, so '
            'training is stopped rather than started from mostly random '
            'weights.' % (loaded, len(own), path))
    return stats


def discover_pretrained(directory):
    """Map every published checkpoint in a directory to its source and size.

    The released files are not named consistently: one says pretrain where the
    others say pretrained, and one carries the extension twice. Matching a
    pattern rather than listing paths absorbs all of that, and it means a
    differently packaged copy of the same weights still resolves.

    Returns {source domain: {architecture: path}}.
    """
    pattern = re.compile(
        r'^PersonViT_(base|small)_pretrain(?:ed)?_(.+?)(?:\.pth)+$')
    found = {}
    for name in sorted(os.listdir(directory)):
        match = pattern.match(name)
        if not match:
            continue
        size, domain = match.groups()
        found.setdefault(domain, {})['vit_' + size] = os.path.join(directory,
                                                                   name)
    return found


def build_model(arch, pretrain_path=None, device='cpu', img_size=(256, 128),
                verbose=True):
    """Build one PersonViT, optionally load a checkpoint, and move it."""
    model = PersonViT(arch, img_size=img_size)
    if pretrain_path:
        load_pretrained(model, pretrain_path, verbose=verbose)
    return model.to(device)


# --- Freezing strategies ----------------------------------------------------

def unfreeze_all(model):
    """Full fine-tuning: every parameter is trained."""
    for p in model.parameters():
        p.requires_grad = True


def freeze_backbone(model):
    """Head-only fine-tuning: the transformer is frozen, the neck is not."""
    for p in model.parameters():
        p.requires_grad = True
    for p in model.base.parameters():
        p.requires_grad = False


def unfreeze_last_k(model, k=6):
    """Partial-depth fine-tuning: the last k transformer blocks and the neck.

    The final layer normalisation of the backbone is released along with the
    blocks, because leaving it frozen would hold the released blocks to the
    normalisation statistics of the source domain.
    """
    freeze_backbone(model)
    for block in model.base.blocks[-k:]:
        for p in block.parameters():
            p.requires_grad = True
    for p in model.base.norm.parameters():
        p.requires_grad = True


FREEZE_STRATEGIES = {
    'full': unfreeze_all,
    'partial': freeze_backbone,
    'lastk': unfreeze_last_k,
}


def param_stats(model):
    """Return the total and the trainable parameter counts."""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable


# --- Checkpoints ------------------------------------------------------------

def save_checkpoint(path, model, epoch, results, loss_state=None):
    """Write a checkpoint carrying the metrics that selected it.

    The loss state is stored alongside the model because ArcFace owns a class
    weight matrix and its own optimiser: without it a resumed run would restart
    the classifier from scratch while keeping the backbone.
    """
    payload = {'epoch': epoch, 'model_state_dict': model.state_dict(),
               'results': results, 'arch': model.arch}
    if loss_state is not None:
        payload['loss_state_dict'] = loss_state
    torch.save(payload, path)


def load_checkpoint(path, model, device='cpu', verbose=True):
    """Restore a checkpoint written by save_checkpoint, return its payload."""
    payload = torch.load(path, map_location='cpu', weights_only=False)
    load_pretrained(model, path, verbose=verbose)
    model.to(device)
    return payload
