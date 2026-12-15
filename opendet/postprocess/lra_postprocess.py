"""Coefficient maps to polygons, with box NMS on the sparse candidates."""

import numpy as np
import torch
from torchvision.ops import nms

from opendet.losses.lra_loss import reconstruct


@torch.no_grad()
def decode(
    predictions,
    basis,
    stride=4,
    score_threshold=0.2,
    nms_threshold=0.5,
    max_candidates=2000,
    scale_xy=None,
    content_shape=None,
):
    if max_candidates < 1:
        raise ValueError("max_candidates must be positive")
    basis = torch.as_tensor(basis,
                            dtype=torch.float32,
                            device=predictions["sparse_coefficients"].device)
    points = reconstruct(predictions["sparse_coefficients"].float(), basis,
                         stride)
    scores = (predictions["dense_logits"].sigmoid() *
              predictions["sparse_logits"].sigmoid())[:, 0]
    if content_shape is not None:
        height, width = content_shape
        scores = scores.clone()
        scores[:, (height + stride - 1) // stride:] = 0
        scores[:, :, (width + stride - 1) // stride:] = 0
    results = []
    for polygons, confidence in zip(points, scores.flatten(1)):
        selected = (confidence > score_threshold).nonzero(as_tuple=True)[0]
        if selected.numel() > max_candidates:
            selected = selected[confidence[selected].topk(
                max_candidates).indices]
        polygons, confidence = polygons[selected], confidence[selected]
        if polygons.numel():
            xy = polygons.reshape(len(polygons), -1, 2)
            boxes = torch.cat((xy.amin(dim=1), xy.amax(dim=1)), dim=1)
            keep = nms(boxes, confidence, nms_threshold)
            polygons, confidence = polygons[keep], confidence[keep]
            if scale_xy is not None:
                polygons = polygons / polygons.new_tensor(scale_xy).repeat(
                    polygons.shape[-1] // 2)
        results.append(
            torch.cat((polygons, confidence[:, None]), dim=1).cpu().tolist())
    return results


class LRAPostProcess(object):
    """Post-process for LRA predictions.

    Predictions are coefficient maps. The polygons are reconstructed
    analytically, filtered by score, and thinned by box NMS. Coordinates are
    returned in the network input frame unless a shape list is supplied, in
    which case each sample is mapped back to its original image.
    """

    def __init__(self,
                 basis=None,
                 basis_path=None,
                 stride=4,
                 score_threshold=0.2,
                 nms_threshold=0.5,
                 max_candidates=2000,
                 **kwargs):
        if basis is None and basis_path is not None:
            from tools.utils.basis import load_basis
            basis = load_basis(basis_path)
        if basis is None:
            raise ValueError("LRAPostProcess requires basis or basis_path")
        self.basis = np.asarray(basis, dtype=np.float32)
        self.stride = stride
        self.score_threshold = score_threshold
        self.nms_threshold = nms_threshold
        self.max_candidates = max_candidates

    def __call__(self, outs_dict, batch=None, **kwargs):
        results = decode(
            outs_dict,
            self.basis,
            stride=self.stride,
            score_threshold=kwargs.get("score_threshold",
                                       self.score_threshold),
            nms_threshold=kwargs.get("nms_threshold", self.nms_threshold),
            max_candidates=kwargs.get("max_candidates", self.max_candidates),
        )
        shapes = batch[1] if batch is not None and len(batch) > 1 else None
        outputs = []
        for index, items in enumerate(results):
            array = np.asarray(items, dtype=np.float32)
            if array.size == 0:
                outputs.append(
                    {"points": np.zeros((0, 0, 2), dtype=np.float32)})
                continue
            polygons = array[:, :-1].reshape(len(array), -1, 2)
            if shapes is not None:
                src_h, src_w, ratio_h, ratio_w = shapes[index]
                polygons = polygons / np.array([ratio_w, ratio_h],
                                               dtype=np.float32)
            outputs.append({"points": polygons})
        return outputs
