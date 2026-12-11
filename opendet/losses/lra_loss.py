"""Dense OHEM + area-weighted regression; sparse Hungarian matching + focal loss."""

import torch
from torch import nn
from torch.nn import functional as F
from scipy.optimize import linear_sum_assignment


def locations(height, width, device):
    y, x = torch.meshgrid(torch.arange(height, device=device),
                          torch.arange(width, device=device),
                          indexing="ij")
    return torch.stack((x, y), dim=-1).reshape(-1, 2).float()


def reconstruct(coefficients, basis, stride):
    """[B,K,H,W] -> [B,H*W,2*P] coordinates in input-image pixels."""
    batch, _, height, width = coefficients.shape
    points = coefficients.permute(0, 2, 3, 1).reshape(batch, height * width,
                                                      -1) @ basis
    offsets = locations(height, width,
                        coefficients.device).repeat(1, basis.shape[1] // 2)
    return (points + offsets) * stride


def focal_loss(logits, labels, alpha=0.25, gamma=2):
    probability = logits.sigmoid()
    pt = probability * labels + (1 - probability) * (1 - labels)
    alpha_weight = alpha * labels + (1 - alpha) * (1 - labels)
    return (
        F.binary_cross_entropy_with_logits(logits, labels, reduction="none") *
        alpha_weight * (1 - pt).pow(gamma))


def ohem(logits, text_mask, valid_mask, ratio=3):
    losses = F.binary_cross_entropy_with_logits(logits,
                                                text_mask.float(),
                                                reduction="none")
    positives = text_mask & valid_mask
    negatives = ~text_mask & valid_mask
    positive_count = int(positives.sum())
    negative_count = min(int(negatives.sum()),
                         ratio * positive_count if positive_count else 100)
    negative_loss = losses[negatives].topk(negative_count).values.sum()
    return (losses[positives].sum() + negative_loss) / max(
        positive_count + negative_count, 1)


class LRALoss(nn.Module):

    def __init__(self, basis=None, basis_path=None, stride=4):
        super().__init__()
        if basis is None and basis_path is not None:
            from tools.utils.basis import load_basis
            basis = load_basis(basis_path)
        if basis is None:
            raise ValueError("LRALoss requires basis or basis_path")
        self.register_buffer("basis",
                             torch.as_tensor(basis, dtype=torch.float32))
        self.stride = stride

    @torch.no_grad()
    def match(self, logits, points, positive_mask, target_points, image_shape):
        """Only text-region locations participate in one-to-one matching."""
        candidates = positive_mask.nonzero(as_tuple=True)[0]
        if target_points.shape[0] == 0 or candidates.numel() == 0:
            empty = torch.empty(0, dtype=torch.long, device=logits.device)
            return empty, empty
        probability = logits[candidates].sigmoid()
        negative = 0.75 * probability.pow(2) * -(1 - probability + 1e-8).log()
        positive = 0.25 * (1 -
                           probability).pow(2) * -(probability + 1e-8).log()
        height, width = image_shape
        normalizer = points.new_tensor([width,
                                        height]).repeat(points.shape[-1] // 2)
        distance = torch.cdist(points[candidates] / normalizer,
                               target_points / normalizer,
                               p=1)
        cost = 0.5 * (positive - negative)[:, None] + distance
        # 异常步(如 AMP 溢出)会产生 inf/nan, 匈牙利匹配要求有限值;
        # 统一替换成大有限惩罚值, 训练循环的 nonfinite 检查会跳过该步
        cost = torch.nan_to_num(cost, nan=1e6, posinf=1e6, neginf=1e6)
        rows, columns = linear_sum_assignment(cost.cpu().numpy())
        return candidates[torch.as_tensor(
            rows, device=logits.device)], torch.as_tensor(columns,
                                                          device=logits.device)

    def forward(self, predictions, batch):
        # Do geometric matching in fp32 even when the network runs with AMP.
        predictions = {
            name: value.float()
            for name, value in predictions.items()
        }
        maps = batch["maps"].float()
        logits = predictions["dense_logits"][:, 0]
        if logits.shape != maps[:, 0].shape:
            raise ValueError(
                f"Prediction/target mismatch: {logits.shape} vs {maps[:, 0].shape}"
            )
        ids, center, valid = maps[:, 0].long(), maps[:, 1], maps[:, 2].bool()
        text = ids > 0
        positive = text & valid
        dense_ce = ohem(logits, text, valid)
        coefficients = predictions["dense_coefficients"].permute(0, 2, 3, 1)
        height, width = logits.shape[-2:]
        predicted_offsets = coefficients @ self.basis
        target_absolute = maps[:, 3:].permute(0, 2, 3, 1) @ self.basis
        offsets = locations(height, width,
                            logits.device).reshape(height, width, 2)
        offsets = offsets.repeat(1, 1, self.basis.shape[-1] // 2)
        point_errors = F.smooth_l1_loss(predicted_offsets,
                                        target_absolute - offsets,
                                        reduction="none").mean(dim=-1)
        weights = torch.zeros_like(logits)
        instance_count = sum(len(areas) for areas in batch["areas"])
        for index, areas in enumerate(batch["areas"]):
            mask = positive[index]
            if mask.any():
                area = torch.as_tensor(areas,
                                       device=logits.device,
                                       dtype=torch.float32)
                if int(ids[index][mask].max()) > len(area):
                    raise ValueError(
                        "Target instance IDs do not match the area array")
                selected_area = area[ids[index][mask] - 1] / self.stride**2
                # Small polygons have too little support for dense regression.
                inverse_area = torch.where(selected_area > 1,
                                           selected_area.reciprocal(), 0)
                weights[index][mask] = ((1 + center[index][mask]) / 2 *
                                        inverse_area / max(instance_count, 1))
        dense_points = (point_errors * weights).sum()

        sparse_logits = predictions["sparse_logits"][:, 0].flatten(1)
        sparse_points = reconstruct(predictions["sparse_coefficients"],
                                    self.basis, self.stride)
        labels = torch.zeros_like(sparse_logits)
        sparse_regression = sparse_points.sum() * 0
        targets_count = sum(len(points) for points in batch["polygons"])
        for index, polygon in enumerate(batch["polygons"]):
            target = torch.as_tensor(polygon,
                                     dtype=torch.float32,
                                     device=logits.device)
            rows, columns = self.match(
                sparse_logits[index],
                sparse_points[index],
                positive[index].flatten(),
                target,
                batch["images"].shape[-2:],
            )
            labels[index, rows] = 1
            if rows.numel():
                sparse_regression = (
                    sparse_regression +
                    F.smooth_l1_loss(sparse_points[index, rows],
                                     target[columns],
                                     reduction="none").mean(dim=-1).sum())
        count = logits.new_tensor(float(targets_count))
        if torch.distributed.is_available(
        ) and torch.distributed.is_initialized():
            torch.distributed.all_reduce(count)
            count /= torch.distributed.get_world_size()
        count = count.clamp(min=1)
        sparse_ce = (focal_loss(sparse_logits, labels) *
                     valid.flatten(1)).sum() / count
        return {
            "dense_ce": dense_ce,
            "dense_points": dense_points * 4,
            "sparse_ce": sparse_ce * 2,
            "sparse_points": sparse_regression / count * 0.1,
        }
