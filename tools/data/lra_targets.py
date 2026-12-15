"""Low-rank target maps extracted from LRATargets; no pipeline containers."""

import cv2
import numpy as np
from numpy.linalg import norm
from scipy.interpolate import splprep, splev
from tools.data.polygon_geometry import PolygonGeometry

PI = np.pi


class LRATargets(PolygonGeometry):

    def __init__(self, basis, stride=4):
        self.U_t = np.asarray(basis, dtype=np.float32)
        self.num_coefficients = self.U_t.shape[0]
        self.stride = stride
        self.resample_step = 4.0
        self.center_region_shrink_ratio = 0.3
        self.with_area = True

    def __call__(self, image_size, polygons, ignored=()):
        height, width = image_size
        if height % self.stride or width % self.stride:
            raise ValueError(
                "Image size must be divisible by prediction stride")
        shape = (height // self.stride, width // self.stride)
        text = [[np.asarray(p, dtype=np.float32).reshape(-1)]
                for p in polygons]
        scaled = [[p[0] / self.stride] for p in text]
        ids = list(range(1, len(text) + 1))
        region = self.generate_text_region_mask(shape, scaled, ids)
        center = self.generate_center_region_mask(shape, scaled)
        valid = np.ones(shape, dtype=np.float32)
        for polygon in ignored:
            cv2.fillPoly(
                valid,
                [np.rint(np.asarray(polygon) / self.stride).astype(np.int32)],
                0)
        coefficients = self.generate_lra_maps(shape, scaled, ids)
        maps = np.concatenate(
            [region[None], center[None], valid[None],
             coefficients]).astype(np.float32)
        areas = np.asarray(
            [abs(cv2.contourArea(p[0].reshape(-1, 2))) for p in text],
            dtype=np.float32)
        reconstructed = []
        for polygon in text:
            _, _, top, bottom = self.reorder_poly_edge(polygon[0].reshape(
                -1, 2))
            top, bottom = self.resample_polygon(top, bottom)
            contour = np.concatenate([top, bottom[::-1]]).reshape(-1)
            reconstructed.append(self.U_t.T @ (self.U_t @ contour))
        contours = np.asarray(reconstructed,
                              dtype=np.float32).reshape(-1, self.U_t.shape[1])
        return maps, areas, contours

    def generate_center_region_mask(self, img_size, text_polys):
        assert isinstance(img_size, tuple)
        h, w = img_size
        center_region_mask = np.zeros((h, w), np.uint8)
        center_region_boxes = []
        for poly in text_polys:
            assert len(poly) == 1
            polygon_points = poly[0].reshape(-1, 2)
            _, _, top_line, bot_line = self.reorder_poly_edge(polygon_points)
            resampled_top_line, resampled_bot_line = self.resample_sidelines(
                top_line, bot_line, self.resample_step)
            center_line = (resampled_top_line + resampled_bot_line) / 2
            line_head_shrink_len = norm(resampled_top_line[0] -
                                        resampled_bot_line[0]) / 4.0
            line_tail_shrink_len = norm(resampled_top_line[-1] -
                                        resampled_bot_line[-1]) / 4.0
            head_shrink_num = int(line_head_shrink_len // self.resample_step)
            tail_shrink_num = int(line_tail_shrink_len // self.resample_step)
            if len(center_line) > head_shrink_num + tail_shrink_num + 2:
                center_line = center_line[head_shrink_num:len(center_line) -
                                          tail_shrink_num]
                resampled_top_line = resampled_top_line[
                    head_shrink_num:len(resampled_top_line) - tail_shrink_num]
                resampled_bot_line = resampled_bot_line[
                    head_shrink_num:len(resampled_bot_line) - tail_shrink_num]
            for i in range(0, len(center_line) - 1):
                tl = (center_line[i] +
                      (resampled_top_line[i] - center_line[i]) *
                      self.center_region_shrink_ratio)
                tr = (center_line[i + 1] +
                      (resampled_top_line[i + 1] - center_line[i + 1]) *
                      self.center_region_shrink_ratio)
                br = (center_line[i + 1] +
                      (resampled_bot_line[i + 1] - center_line[i + 1]) *
                      self.center_region_shrink_ratio)
                bl = (center_line[i] +
                      (resampled_bot_line[i] - center_line[i]) *
                      self.center_region_shrink_ratio)
                current_center_box = np.vstack([tl, tr, br,
                                                bl]).astype(np.int32)
                center_region_boxes.append(current_center_box)
        cv2.fillPoly(center_region_mask, center_region_boxes, 1)
        return center_region_mask

    def resample_polygon(self, top_line, bot_line, n=None):
        if n is None:
            n = self.num_coefficients // 2
        resample_line = []
        for polygon in [top_line, bot_line]:
            if polygon.shape[0] >= 3:
                x, y = (polygon[:, 0], polygon[:, 1])
                tck, u = splprep([x, y],
                                 k=3 if polygon.shape[0] >= 5 else 2,
                                 s=0)
                u = np.linspace(0, 1, num=n, endpoint=True)
                out = splev(u, tck)
                new_polygon = np.stack(out, axis=1).astype("float32")
            else:
                new_polygon = self.resample_line(polygon, n - 1)
            resample_line.append(np.array(new_polygon))
        return resample_line

    def clockwise(self, head_edge, tail_edge, top_sideline, bot_sideline):
        hc = head_edge.mean(axis=0)
        tc = tail_edge.mean(axis=0)
        d = ((hc - tc)**2).sum()**0.5 + 0.1
        dx = np.abs(hc[0] - tc[0])
        angle = np.arccos(np.clip(dx / d, 0, 1))
        direction = 0 if angle <= PI / 4 else 1
        if top_sideline[0, direction] > top_sideline[-1, direction]:
            top_indx = np.arange(top_sideline.shape[0] - 1, -1, -1)
        else:
            top_indx = np.arange(0, top_sideline.shape[0])
        top_sideline = top_sideline[top_indx]
        if direction == 1 and top_sideline[0, direction] < top_sideline[
                -1, direction]:
            top_indx = np.arange(top_sideline.shape[0] - 1, -1, -1)
            top_sideline = top_sideline[top_indx]
        if bot_sideline[0, direction] > bot_sideline[-1, direction]:
            bot_indx = np.arange(bot_sideline.shape[0] - 1, -1, -1)
        else:
            bot_indx = np.arange(0, bot_sideline.shape[0])
        bot_sideline = bot_sideline[bot_indx]
        if direction == 1 and bot_sideline[0, direction] < bot_sideline[
                -1, direction]:
            bot_indx = np.arange(bot_sideline.shape[0] - 1, -1, -1)
            bot_sideline = bot_sideline[bot_indx]
        if top_sideline[:,
                        1 - direction].mean() > bot_sideline[:, 1 -
                                                             direction].mean():
            top_sideline, bot_sideline = (bot_sideline, top_sideline)
        return (top_sideline, bot_sideline, direction)

    def reorder_poly_edge(self, points):
        assert points.ndim == 2
        assert points.shape[0] >= 4
        assert points.shape[1] == 2
        head_edge, tail_edge, top_sideline, bot_sideline = super(
            LRATargets, self).reorder_poly_edge(points)
        top_sideline, bot_sideline, _ = self.clockwise(head_edge, tail_edge,
                                                       top_sideline,
                                                       bot_sideline)
        head_edge = np.stack((top_sideline[0], bot_sideline[0]), 0)
        tail_edge = np.stack((top_sideline[-1], bot_sideline[-1]), 0)
        return (head_edge, tail_edge, top_sideline, bot_sideline)

    def generate_lra_maps(self, img_size, text_polys, text_polys_idx):
        assert isinstance(img_size, tuple)
        h, w = img_size
        coeff_maps = np.zeros((self.num_coefficients, h, w), dtype=np.float32)
        for poly, poly_idx in zip(text_polys, text_polys_idx):
            assert len(poly) == 1
            text_instance = [[poly[0][i], poly[0][i + 1]]
                             for i in range(0, len(poly[0]), 2)]
            mask = np.zeros((h, w), dtype=np.uint8)
            polygon = np.array(text_instance).reshape((1, -1, 2))
            _, _, top_sideline, bot_sideline = self.reorder_poly_edge(
                polygon[0])
            cv2.fillPoly(mask, np.round(polygon).astype(np.int32), 1)
            resample_top_line, resample_bot_line = self.resample_polygon(
                top_sideline, bot_sideline)
            resample_line = np.concatenate(
                [resample_top_line, resample_bot_line[::-1]]).flatten()
            resample_line = np.expand_dims(resample_line, axis=1)
            lra_coeff = self.U_t @ resample_line
            yx = np.argwhere(mask > 0.5)
            y, x = (yx[:, 0], yx[:, 1])
            coeff_maps[:, y, x] = lra_coeff
        return coeff_maps

    def generate_text_region_mask(self, img_size, text_polys, text_polys_idx):
        assert isinstance(img_size, tuple)
        h, w = img_size
        text_region_mask = np.zeros((h, w), dtype=np.int32)
        for poly, poly_idx in zip(text_polys, text_polys_idx):
            assert len(poly) == 1
            text_instance = [[poly[0][i], poly[0][i + 1]]
                             for i in range(0, len(poly[0]), 2)]
            polygon = np.array(np.round(text_instance),
                               dtype=np.int32).reshape((1, -1, 2))
            if self.with_area:
                cv2.fillPoly(text_region_mask, polygon, poly_idx)
            else:
                cv2.fillPoly(text_region_mask, polygon, 1)
        return text_region_mask
