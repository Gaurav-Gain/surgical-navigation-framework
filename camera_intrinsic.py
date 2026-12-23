#!/usr/bin/env python3
"""
Standalone OpenCV Checkerboard Camera Calibration Script.
Reads all images in a folder, computes intrinsics + distortion coefficients,
and outputs a ready-to-paste config.py CAMERA_PROFILES entry.
"""

import os
import glob
import argparse
import cv2
import numpy as np


def calibrate_from_folder(image_dir, cols, rows, square_size_m, save_debug=False):
    # Inner corners (columns x rows)
    pattern_size = (cols, rows)

    # 3D object points in checkerboard frame: (0,0,0), (1,0,0), ... scaled by square_size_m
    objp = np.zeros((rows * cols, 3), np.float32)
    objp[:, :2] = np.mgrid[0:cols, 0:rows].T.reshape(-1, 2)
    objp *= square_size_m

    objpoints = []  # 3D points in real-world space
    imgpoints = []  # 2D points in image plane

    # Collect supported image files
    extensions = ("*.jpg", "*.jpeg", "*.png", "*.bmp", "*.JPG", "*.PNG")
    image_paths = []
    for ext in extensions:
        image_paths.extend(glob.glob(os.path.join(image_dir, ext)))
    image_paths = sorted(image_paths)

    if not image_paths:
        raise FileNotFoundError(f"No images found in folder: {image_dir}")

    print(f"Found {len(image_paths)} images in '{image_dir}'.")
    print(f"Searching for {cols}x{rows} inner corners (square size: {square_size_m * 1000:.1f} mm)...\n")

    if save_debug:
        debug_dir = os.path.join(image_dir, "debug_corners")
        os.makedirs(debug_dir, exist_ok=True)

    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)
    img_size = None
    valid_count = 0

    for path in image_paths:
        img = cv2.imread(path)
        if img is None:
            print(f"[SKIP] Could not read: {os.path.basename(path)}")
            continue

        h, w = img.shape[:2]
        if img_size is None:
            img_size = (w, h)
        elif img_size != (w, h):
            print(f"[SKIP] Resolution mismatch ({w}x{h} != {img_size[0]}x{img_size[1]}): {os.path.basename(path)}")
            continue

        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

        # Try standard detector first; fall back to sector-based detector if needed
        ret, corners = cv2.findChessboardCorners(
            gray,
            pattern_size,
            cv2.CALIB_CB_ADAPTIVE_THRESH + cv2.CALIB_CB_FAST_CHECK + cv2.CALIB_CB_NORMALIZE_IMAGE
        )
        if not ret and hasattr(cv2, "findChessboardCornersSB"):
            ret, corners = cv2.findChessboardCornersSB(gray, pattern_size, None)

        if ret:
            corners_refined = cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), criteria)
            objpoints.append(objp)
            imgpoints.append(corners_refined)
            valid_count += 1
            print(f"[ OK ] {os.path.basename(path)}")

            if save_debug:
                vis = img.copy()
                cv2.drawChessboardCorners(vis, pattern_size, corners_refined, ret)
                cv2.imwrite(os.path.join(debug_dir, os.path.basename(path)), vis)
        else:
            print(f"[MISS] Checkerboard not found: {os.path.basename(path)}")

    if valid_count < 3:
        raise RuntimeError(
            f"Only {valid_count} valid images found. Need at least 3 (15-25 recommended). "
            f"Double-check --cols and --rows (count INNER corners, not squares)."
        )

    print(f"\nCalibrating using {valid_count}/{len(image_paths)} valid images at {img_size[0]}x{img_size[1]}...")

    rms, camera_matrix, dist_coeffs, rvecs, tvecs = cv2.calibrateCamera(
        objpoints, imgpoints, img_size, None, None, flags=cv2.CALIB_FIX_K3
    )

    # Compute mean per-pixel reprojection error
    total_error = 0.0
    for i in range(len(objpoints)):
        projected, _ = cv2.projectPoints(objpoints[i], rvecs[i], tvecs[i], camera_matrix, dist_coeffs)
        err = cv2.norm(imgpoints[i], projected, cv2.NORM_L2) / len(projected)
        total_error += err
    mean_reproj_error = total_error / len(objpoints)

    fx = float(camera_matrix[0, 0])
    fy = float(camera_matrix[1, 1])
    cx = float(camera_matrix[0, 2])
    cy = float(camera_matrix[1, 2])
    dist = [round(float(d), 8) for d in dist_coeffs.ravel()[:5]]

    print("\n================ CALIBRATION RESULTS ================")
    print(f"Image Resolution        : {img_size[0]} x {img_size[1]}")
    print(f"RMS Error               : {rms:.4f} px")
    print(f"Mean Reprojection Error : {mean_reproj_error:.4f} px  (aim for < 0.5 px)")
    print("=====================================================\n")

    print("Paste this into config.py -> CAMERA_PROFILES:\n")
    print(f'''    "standing_webcam": {{
        "fx": {fx:.2f},
        "fy": {fy:.2f},
        "cx": {cx:.2f},
        "cy": {cy:.2f},
        "width": {img_size[0]},
        "height": {img_size[1]},
        "dist_coeffs": {dist},
        "calib_factor": 0.26
    }},''')


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Calibrate camera intrinsics from a folder of checkerboard images.")
    parser.add_argument("folder", type=str, help="Path to folder containing checkerboard images")
    parser.add_argument("--cols", type=int, default=9, help="Number of INNER corners horizontally (default: 9)")
    parser.add_argument("--rows", type=int, default=6, help="Number of INNER corners vertically (default: 6)")
    parser.add_argument("--square-size", type=float, default=0.025, help="Checkerboard square size in meters (default: 0.025 = 25mm)")
    parser.add_argument("--save-debug", action="store_true", help="Save images with drawn corners into folder/debug_corners")
    args = parser.parse_args()

    calibrate_from_folder(args.folder, args.cols, args.rows, args.square_size, args.save_debug)