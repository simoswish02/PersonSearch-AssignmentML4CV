"""What a pipeline costs: parameters, operations and time per frame.

Operations are counted as floating-point operations, two for every
multiply-accumulate, which is the convention of the detector study. The counter
is thop, installed together with ultralytics.

Times are measured on whole frames, one at a time, the way the system would
receive them: the detector runs on the frame, its boxes are cut and prepared,
and all the crops of the frame go through the Re-ID model in one batch. Reading
the frame from disk is left out.
"""

import os
import time

import numpy as np
import pandas as pd
from PIL import Image
from tqdm.auto import tqdm

from . import detect
from . import embed


def _millions(model):
    return sum(p.numel() for p in model.parameters()) / 1e6


def _reid_gflops(model, height, width, device):
    """The operations of one crop. A copy is profiled, thop leaves traces."""
    from copy import deepcopy
    import thop
    import torch
    sample = torch.zeros(1, 3, height, width, device=device)
    macs, _ = thop.profile(deepcopy(model), inputs=(sample,), verbose=False)
    return 2 * macs / 1e9


def measure(cfg, prw_root, weights, imgsz, reid, frames, conf, padding,
            warmup=10):
    """Measure one pipeline over a list of frames, after a few to warm up."""
    import torch
    from ultralytics.utils.torch_utils import get_flops

    # The detector is profiled before it runs, since running it fuses some of
    # its layers and changes both figures.
    detector = detect.load_detector(weights)
    figures = {
        'detector_params': _millions(detector.model),
        'detector_gflops': get_flops(detector.model, imgsz),
        'reid_params': _millions(reid['model']),
        'reid_gflops': _reid_gflops(reid['model'], cfg.crop_height,
                                    cfg.crop_width, reid['device'])}

    on_gpu = torch.cuda.is_available()

    def clock():
        if on_gpu:
            torch.cuda.synchronize()
        return time.perf_counter()

    frames = list(frames)
    detection, identification = [], []
    with torch.no_grad():
        for name in tqdm(frames[:warmup] + frames, desc='benchmark'):
            with Image.open(os.path.join(prw_root, 'frames',
                                         name + '.jpg')) as im:
                image = im.convert('RGB')
            pixels = np.ascontiguousarray(np.asarray(image)[:, :, ::-1])

            start = clock()
            result = detector.predict(pixels, imgsz=imgsz, conf=conf,
                                      iou=cfg.iou_store, max_det=cfg.max_det,
                                      classes=[0], device=0 if on_gpu else 'cpu',
                                      verbose=False)[0]
            boxes = detect.drop_duplicates([detect.boxes_of(result)], conf,
                                           cfg.iou_store)[0]
            middle = clock()
            if len(boxes):
                crops = embed.crop_boxes(image, boxes, padding)
                batch = torch.stack([reid['transform'](image=crop)['image']
                                     for crop in crops])
                embed.forward(reid['model'], batch.to(reid['device']),
                              cfg.use_amp).cpu()
            stop = clock()
            detection.append(1000 * (middle - start))
            identification.append(1000 * (stop - middle))

    figures['detection_ms'] = float(np.mean(detection[warmup:]))
    figures['reid_ms'] = float(np.mean(identification[warmup:]))
    return figures


def comparison(runs):
    """Accuracy and cost of several pipelines side by side.

    runs maps the name of a pipeline to a pair: its test entry, with mAP, top1
    and boxes_per_frame, and its benchmark.
    """
    columns = {}
    for name, (entry, bench) in runs.items():
        reid_gflops = bench['reid_gflops'] * entry['boxes_per_frame']
        gflops = bench['detector_gflops'] + reid_gflops
        total_ms = bench['detection_ms'] + bench['reid_ms']
        columns[name] = {
            'mAP (%)': 100 * entry['mAP'],
            'Top-1 (%)': 100 * entry['top1'],
            'Parameters (M)': bench['detector_params'] + bench['reid_params'],
            'Boxes per frame': entry['boxes_per_frame'],
            'GFLOPs per frame, detection': bench['detector_gflops'],
            'GFLOPs per frame, re-identification': reid_gflops,
            'GFLOPs per frame, total': gflops,
            'ms per frame, detection': bench['detection_ms'],
            'ms per frame, re-identification': bench['reid_ms'],
            'ms per frame, total': total_ms,
            'Frames per second': 1000 / total_ms}
    return pd.DataFrame(columns)
