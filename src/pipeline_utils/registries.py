"""The results registries of the detector and the Re-ID studies.

02_detector_study and 03_reid_study publish every evaluation they run to a
JSON registry in the HuggingFace repository, detector/results.json and
reid/all_results.json. The main notebook reads its stage-level figures from
there rather than copying them, so a re-run of a study changes them here too.
The repository is public, so no token is needed.
"""

import json
import os

FILES = {'detector': 'detector/results.json', 'reid': 'reid/all_results.json'}

# How each study names the entry of a run evaluated on the test split.
TEST_SUFFIX = {'detector': '__test', 'reid': '_test'}

# The figure of each study that describes a stage on its own.
STAGE_METRIC = {'detector': ('mAP50', 'detector mAP@0.5 (%)'),
                'reid': ('mAP', 'Re-ID crop mAP (%)')}


def load(cfg, stage):
    """The registry of one study, from the working directory or the Hub."""
    local = os.path.join(str(cfg.results_dir), os.path.basename(FILES[stage]))
    try:
        from huggingface_hub import hf_hub_download
        path = hf_hub_download(repo_id=cfg.hf_repo_id, repo_type='model',
                               filename=FILES[stage], token=False)
    except Exception as e:
        if not os.path.exists(local):
            print('  %s registry unavailable (%s)' % (stage, e))
            return {}
        path = local
    with open(path) as fh:
        registry = json.load(fh)
    print('  %-8s registry: %d entries, %s' % (stage, len(registry),
                                               FILES[stage]))
    return registry


def stage_score(registry, stage, run, split='test'):
    """The stage-level figure of one run, in per cent, or None if missing."""
    if not run:
        return None
    key = run + TEST_SUFFIX[stage] if split == 'test' else run
    entry = registry.get(key)
    if not entry:
        return None
    return 100 * float(entry[STAGE_METRIC[stage][0]])
