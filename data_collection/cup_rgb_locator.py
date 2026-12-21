"""Learn cup world XY from the fixed front RGB camera and recorded cup positions."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np


CUPS = ("blue", "pink")
ROI = (170, 265, 325, 330)


def cup_components(rgb):
    x0, y0, x1, y1 = ROI
    hsv = cv2.cvtColor(np.ascontiguousarray(rgb[y0:y1, x0:x1]), cv2.COLOR_RGB2HSV)
    masks = (cv2.inRange(hsv, (86, 55, 40), (125, 255, 255)),
             cv2.inRange(hsv, (132, 65, 35), (179, 255, 255)))
    components = {}
    for cup, mask in zip(CUPS, masks, strict=True):
        _, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
        if len(stats) <= 1:
            continue
        component = 1 + stats[1:, cv2.CC_STAT_AREA].argmax()
        area = int(stats[component, cv2.CC_STAT_AREA])
        if area < 25:
            continue
        y, x = np.where(labels == component)
        xlo, xmedian, xhi = np.percentile(x + x0, [2, 50, 98])
        ylo, ymedian, yhi = np.percentile(y + y0, [2, 50, 98])
        components[cup] = np.array([(xlo + xhi) / 2, yhi, ylo, xhi - xlo,
                                    xmedian, ymedian, np.sqrt(area)])
    return components


def wrist_pixels(rgb):
    hsv = cv2.cvtColor(np.ascontiguousarray(rgb[:380]), cv2.COLOR_RGB2HSV)
    output = {}
    for color, lo, hi in (("blue", 88, 125), ("pink", 132, 179)):
        mask = cv2.inRange(hsv, (lo, 65, 35), (hi, 255, 255))
        _, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
        if len(stats) <= 1:
            continue
        index = 1 + stats[1:, cv2.CC_STAT_AREA].argmax()
        _, _, _, _, area = stats[index]
        if area < 130:
            continue
        y, x = np.where(labels == index)
        if x.min() == 0 or x.max() == rgb.shape[1] - 1 or y.min() == 0 or y.max() >= 375:
            continue
        output[color] = np.array([np.mean(x), np.mean(y), area])
    return output


def held_blue_features(rgb, gap_m):
    x0, x1, y0, y1 = 90, 550, 120, 385
    hsv = cv2.cvtColor(np.ascontiguousarray(rgb[y0:y1, x0:x1]), cv2.COLOR_RGB2HSV)
    mask = cv2.inRange(hsv, (88, 65, 35), (125, 255, 255))
    _, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
    if len(stats) <= 1:
        return None
    index = 1 + stats[1:, cv2.CC_STAT_AREA].argmax()
    area = stats[index, cv2.CC_STAT_AREA]
    if area < 4500:
        return None
    y, x = np.where(labels == index)
    if x.min() == 0 or x.max() == x1 - x0 - 1 or y.min() == 0:
        return None
    center = x + x0
    top = y + y0
    near_top = center[top <= np.percentile(top, 22)]
    return np.array([np.mean(center), np.mean(near_top), np.percentile(top, 2), np.mean(top),
                     np.ptp(center), np.sqrt(area), gap_m])


def fit_regression(x, target, strength=.5):
    center = x.mean(axis=0)
    scale = x.std(axis=0).clip(.01)
    features = (x - center) / scale
    bias = target.mean(axis=0)
    weights = np.linalg.solve(features.T @ features + strength * np.eye(x.shape[1]),
                              features.T @ (target - bias))
    return center, scale, bias, weights


def predict(x, parameters):
    center, scale, bias, weights = parameters
    return ((x - center) / scale) @ weights + bias


class CupLocator:
    def __init__(self, records):
        self.parameters = {cup: [np.asarray(values) for values in parameters]
                           for cup, parameters in records["parameters"].items()}

    def locate(self, rgb):
        return {cup: predict(features, self.parameters[cup])
                for cup, features in cup_components(rgb).items()}

    def locate_pink_after_lift(self, rgb):
        features = cup_components(rgb).get("pink")
        if features is None or "pink_after_lift" not in self.parameters:
            return None
        return predict(features, self.parameters["pink_after_lift"])


def train(source, output, lift_features=None):
    archive = np.load(source)
    components = [cup_components(rgb) for rgb in archive["images"]]
    record = {"parameters": {}, "validation": {}}
    for color, cup in enumerate(CUPS):
        indices = [i for i, pixels in enumerate(components) if cup in pixels]
        pixels = np.stack([components[i][cup] for i in indices])
        truth = archive["positions"][indices, color, :2]
        errors = []
        for i in range(len(pixels)):
            mask = np.arange(len(pixels)) != i
            estimated = predict(pixels[i], fit_regression(pixels[mask], truth[mask]))
            errors.append(np.linalg.norm(estimated - truth[i]) * 100)
        record["validation"][cup] = {"detected": len(indices), "total": len(components),
                                     "xy_cm_p50_p90_max": np.round(np.quantile(errors, [.5,.9,1]), 3).tolist()}
        record["parameters"][cup] = [x.tolist() for x in fit_regression(pixels, truth)]
    if lift_features is not None:
        rows = np.load(lift_features)
        group, pixels, truth = rows[:, 0], rows[:, 2:-2], rows[:, -2:]
        errors = []
        for episode, pixels_i, truth_i in zip(group, pixels, truth, strict=True):
            train_mask = group != episode
            estimated = predict(pixels_i, fit_regression(pixels[train_mask], truth[train_mask], 2.))
            errors.append(np.linalg.norm(estimated - truth_i) * 100)
        record["validation"]["pink_after_lift"] = {"detected": len(rows), "episodes": int(len(np.unique(group))),
                                                   "xy_cm_p50_p90_max": np.round(np.quantile(errors, [.5,.9,1]), 3).tolist()}
        record["parameters"]["pink_after_lift"] = [x.tolist() for x in fit_regression(pixels, truth, 2.)]
    output.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(record["validation"], indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("samples", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--pink-lift-features", type=Path)
    args = parser.parse_args()
    train(args.samples, args.output, args.pink_lift_features)
