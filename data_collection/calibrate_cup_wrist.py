"""Calibrate wrist RGB rays using measured cup positions in the demonstrations."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from compare_v6_grasps import URDF, franka_kinematics
from cup_rgb_locator import CUPS


OPTICAL = np.array([640 * 24 / 38.11, 640 * 24 / 38.11, 320, 240])
SURFACES = (0.9666, 0.9640)


def wrist_estimate(pixels, palm, palm_rotation, model):
    camera_rotation = Rotation.from_rotvec(model[:3]).as_matrix()
    origin = palm - palm_rotation @ camera_rotation.T @ model[3:6]
    pixel_ray = np.r_[(pixels[:2] - OPTICAL[2:]) / OPTICAL[:2], 1.]
    ray = palm_rotation @ camera_rotation.T @ pixel_ray
    if ray[2] >= -.15:
        return None
    return (origin + ray * ((model[6] - origin[2]) / ray[2]))[:2]


def fit_wrist(points, pixels, palms, rotations, surface):
    transposes = rotations.transpose(0, 2, 1)
    camera_matrix = np.array([[OPTICAL[0], 0, OPTICAL[2]], [0, OPTICAL[1], OPTICAL[3]], [0, 0, 1]])
    landmarks = points.copy()
    landmarks[:, 2] = surface + .035
    local = (transposes @ (landmarks - palms)[..., None]).squeeze(-1)
    ok, rotation, translation, _ = cv2.solvePnPRansac(
        local, np.ascontiguousarray(pixels[:, :2]), camera_matrix, None,
        iterationsCount=256, reprojectionError=18., flags=cv2.SOLVEPNP_EPNP)
    if not ok:
        raise ValueError("Wrist camera initialization failed.")

    def errors(params):
        refs = landmarks.copy()
        refs[:, 2] = params[-1]
        parent = (transposes @ (refs - palms)[..., None]).squeeze(-1)
        camera = Rotation.from_rotvec(params[:3]).apply(parent) + params[3:6]
        prediction = camera[:, :2] / camera[:, 2:3].clip(.02) * OPTICAL[:2] + OPTICAL[2:]
        return (prediction - pixels[:, :2]).ravel()

    lower = np.r_[np.full(6, -np.inf), surface + .008]
    upper = np.r_[np.full(6, np.inf), surface + .075]
    result = least_squares(errors, np.r_[rotation.ravel(), translation.ravel(), surface + .035],
                           bounds=(lower, upper), loss="soft_l1", f_scale=5.)
    return result.x


def calibrate(source, locator, output):
    feature_rows = np.load(source)
    poses = franka_kinematics(URDF, with_jacobian=True)
    record = json.loads(locator.read_text(encoding="utf-8"))
    record["wrist"] = {}
    for index, cup in enumerate(CUPS):
        rows = feature_rows[feature_rows[:, 1] == index]
        palms, _, rotations, _ = poses(rows[:, 6:13])
        points, pixels = rows[:, -3:], rows[:, 3:6]
        surface = SURFACES[index]
        cv_errors = []
        for group in range(5):
            test = rows[:, 0] % 5 == group
            fit = fit_wrist(points[~test], pixels[~test], palms[~test], rotations[~test], surface)
            for picture, palm, rotation, truth in zip(pixels[test], palms[test], rotations[test], points[test], strict=True):
                result = wrist_estimate(picture, palm, rotation, fit)
                if result is not None:
                    cv_errors.append(np.linalg.norm(result - truth[:2]) * 100)
        model = fit_wrist(points, pixels, palms, rotations, surface)
        record["wrist"][cup] = model.tolist()
        record["validation"][f"wrist_{cup}"] = {"frames": len(rows), "cv_valid": len(cv_errors),
                                               "xy_cm_p50_p90_max": np.round(np.quantile(cv_errors, [.5,.9,1]), 3).tolist()}
        print(cup, record["validation"][f"wrist_{cup}"], "model", model.round(4))
    output.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("samples", type=Path)
    parser.add_argument("locator", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    calibrate(args.samples, args.locator, args.output)
