"""A content-addressed store for the expensive intermediate results.

Two things in this pipeline are slow and deterministic: running the detector
over 11,816 frames, and embedding every box it keeps. Both are pure functions
of a configuration, so both are worth computing once and reading back forever
after. That is what this module is.

The store is content addressed. Every artefact is described by a manifest, a
flat dictionary of every setting that can change its contents: which checkpoint
produced it, at which input size, with which thresholds, over which split. The
manifest is hashed, and the hash goes in the file name. Two consequences
follow, and they are the whole point:

- reading back an artefact whose manifest has changed is impossible, because
  the changed manifest addresses a different file that does not exist yet. The
  previous version of this pipeline keyed its cache on the file name alone, so
  swapping the checkpoint and re-running quietly reused the old features;
- the manifest travels with the artefact, so an unfamiliar file in the store
  can always be explained.

Artefacts live locally first and on the HuggingFace Hub second. The Hub copy is
what makes the second execution mode possible: once a session with a GPU has
published the detections and the embeddings, the whole notebook runs again on a
laptop with no accelerator, because nothing below the selection section needs a
model. Reading needs no token, since the repository is public; only writing
does.

The arrays are ragged, one variable-length block per frame. They are stored
flat, as one long value array plus the per-frame counts, rather than as an
object array, so that every file loads with allow_pickle false.
"""

import hashlib
import json
import os
from types import SimpleNamespace

import numpy as np

# Bumped by hand when the meaning of a stored artefact changes without any
# configuration changing with it, for instance if the crop geometry were
# reworked. It is part of every manifest, so bumping it invalidates everything.
CODE_VERSION = 'pipeline-1'

# Filled by configure().
STORE = SimpleNamespace(local_dir='pipeline_cache', repo_id=None,
                        folder='pipeline', token=None, can_write=False)

# key -> manifest, for the human-readable index published beside the artefacts.
MANIFESTS = {}


# --- Wiring -----------------------------------------------------------------

def configure(local_dir, repo_id=None, folder='pipeline', token=None):
    """Point the store at a working directory and, optionally, at the Hub.

    A repository identifier without a token still gives a read-only store,
    which is exactly what a local run needs. Returns the namespace so the
    notebook can report what it got.
    """
    global STORE
    os.makedirs(local_dir, exist_ok=True)
    STORE = SimpleNamespace(local_dir=local_dir, repo_id=repo_id,
                            folder=folder, token=token,
                            can_write=bool(repo_id and token))
    _load_manifests()
    return STORE


def _load_manifests():
    """Read the local manifest index, if a previous session wrote one."""
    path = os.path.join(STORE.local_dir, 'manifest.json')
    if not os.path.exists(path):
        remote = _download('manifest.json')
        path = remote if remote else path
    if os.path.exists(path):
        try:
            with open(path) as fh:
                MANIFESTS.update(json.load(fh))
        except ValueError:
            pass


def _save_manifests():
    """Write the manifest index and mirror it to the Hub."""
    path = os.path.join(STORE.local_dir, 'manifest.json')
    with open(path, 'w') as fh:
        json.dump(MANIFESTS, fh, indent=2, sort_keys=True)
    _upload(path, 'manifest.json')


# --- Addressing -------------------------------------------------------------

def key_of(manifest):
    """Hash a manifest into the twelve hexadecimal characters that name it.

    The dictionary is serialised with sorted keys so that the hash depends on
    the settings and not on the order they happened to be written in.
    """
    payload = dict(manifest)
    payload['code_version'] = CODE_VERSION
    text = json.dumps(payload, sort_keys=True, default=str)
    return hashlib.sha1(text.encode('utf-8')).hexdigest()[:12]


def artefact_name(stage, manifest):
    """The file name of one artefact: its stage, and the key of its manifest."""
    key = key_of(manifest)
    MANIFESTS[key] = dict(manifest, stage=stage, code_version=CODE_VERSION)
    return '%s_%s.npz' % (stage, key)


# --- Ragged arrays ----------------------------------------------------------

def pack_ragged(blocks, dtype=None, width=None):
    """Flatten a list of (n_i, d) arrays into counts and one value array."""
    counts = np.asarray([len(b) for b in blocks], dtype=np.int32)
    filled = [np.asarray(b) for b in blocks if len(b)]
    if width is None:
        width = int(filled[0].shape[1]) if filled else 0
    values = (np.concatenate([b.reshape(-1, width) for b in filled], axis=0)
              if filled else np.zeros((0, width), dtype=dtype or np.float32))
    return counts, (values.astype(dtype) if dtype is not None else values)


def unpack_ragged(counts, values):
    """Rebuild the list of per-frame blocks from counts and values."""
    counts = np.asarray(counts, dtype=np.int64)
    edges = block_offsets(counts)
    width = values.shape[1] if values.ndim == 2 else 0
    return [values[edges[i]:edges[i + 1]] if counts[i] else
            np.zeros((0, width), dtype=values.dtype)
            for i in range(len(counts))]


def block_offsets(counts):
    """The start index of each frame's block inside the flat value array."""
    return np.concatenate([[0], np.cumsum(np.asarray(counts, dtype=np.int64))])


# --- Reading and writing ----------------------------------------------------

def _upload(local_path, remote_name):
    """Send one file to the Hub, or say why it was not sent."""
    if not STORE.can_write:
        return None
    from huggingface_hub import upload_file
    remote = '%s/%s' % (STORE.folder, remote_name)
    try:
        upload_file(path_or_fileobj=local_path, path_in_repo=remote,
                    repo_id=STORE.repo_id, repo_type='model',
                    token=STORE.token)
        return remote
    except Exception as e:
        print('  upload of %s failed: %s' % (remote_name, e))
        return None


def _download(name):
    """Pull one artefact from the Hub into the local store, if it is there.

    No token is needed for a public repository, which is what lets a machine
    with no credentials read everything a previous session published.
    """
    if not STORE.repo_id:
        return None
    from huggingface_hub import hf_hub_download
    try:
        path = hf_hub_download(repo_id=STORE.repo_id, repo_type='model',
                               filename='%s/%s' % (STORE.folder, name),
                               token=STORE.token)
    except Exception:
        return None
    import shutil
    dest = os.path.join(STORE.local_dir, name)
    shutil.copyfile(path, dest)
    return dest


def locate(name):
    """Return the local path of an artefact, fetching it if it is only remote."""
    local = os.path.join(STORE.local_dir, name)
    if os.path.exists(local):
        return local
    return _download(name)


def load(name):
    """Read one artefact, or return None when neither copy exists."""
    path = locate(name)
    if path is None:
        return None
    with np.load(path, allow_pickle=False) as data:
        return dict((k, data[k]) for k in data.files)


def save(name, arrays):
    """Write one artefact locally and publish it, and return its local path."""
    path = os.path.join(STORE.local_dir, name)
    np.savez_compressed(path, **arrays)
    # savez appends the extension when the name does not already carry it.
    if not os.path.exists(path) and os.path.exists(path + '.npz'):
        os.rename(path + '.npz', path)
    _upload(path, name)
    _save_manifests()
    return path


def get_or_compute(stage, manifest, compute, verbose=True):
    """The one entry point: read the artefact, or build it and store it.

    compute is called only when neither the working directory nor the Hub has
    the artefact, and must return the dictionary of arrays to store. The
    manifest is what decides which artefact this is; changing any of it asks
    for a different file, never for a silent reuse of the old one.
    """
    name = artefact_name(stage, manifest)
    found = load(name)
    if found is not None:
        if verbose:
            print('  %-28s read from the cache' % (stage + ':'))
        return found
    if verbose:
        print('  %-28s not cached, computing' % (stage + ':'))
    arrays = compute()
    path = save(name, arrays)
    if verbose:
        print('  %-28s stored as %s, %.1f MB'
              % (stage + ':', name, os.path.getsize(path) / 1e6))
    return arrays


def is_cached(stage, manifest):
    """Whether an artefact can be had without running a model."""
    return locate(artefact_name(stage, manifest)) is not None


def inventory():
    """A table of everything in the local store, for the notebook to display."""
    import pandas as pd
    rows = []
    for name in sorted(os.listdir(STORE.local_dir)):
        if not name.endswith('.npz'):
            continue
        key = name[:-4].rsplit('_', 1)[-1]
        manifest = MANIFESTS.get(key, {})
        rows.append({
            'Artefact': name,
            'Stage': manifest.get('stage', '-'),
            'Split': manifest.get('split', '-'),
            'Model': manifest.get('detector') or manifest.get('reid') or '-',
            'MB': round(os.path.getsize(
                os.path.join(STORE.local_dir, name)) / 1e6, 2)})
    return pd.DataFrame(rows)
