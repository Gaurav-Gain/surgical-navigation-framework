import math
from config import *

def get_velocity_for_tip(tip_x, tip_y):
    dx = tip_x - FRAME_CENTER_X
    dy = tip_y - FRAME_CENTER_Y
    normalized = (dx**2 + dy**2)**0.5 / HALF_DIAGONAL
    if normalized < ZONE_1_RADIUS:
        return ZONE_1_VEL, ZONE_1_ACC, 1
    elif normalized < ZONE_2_RADIUS:
        return ZONE_2_VEL, ZONE_2_ACC, 2
    else:
        return ZONE_3_VEL, ZONE_3_ACC, 3

def area_to_depth_proxy(area):
    return 1.0 / math.sqrt(max(float(area), 1.0))

def map_pixels_to_3d(px, py, area, area_min, area_max):
    target_y = ROBOT_Y_MIN + (px / IMG_WIDTH)  * (ROBOT_Y_MAX - ROBOT_Y_MIN)
    target_z = ROBOT_Z_MAX - (py / IMG_HEIGHT) * (ROBOT_Z_MAX - ROBOT_Z_MIN)

    depth_proxy_min = area_to_depth_proxy(area_max)
    depth_proxy_max = area_to_depth_proxy(area_min)
    depth_proxy_cur = area_to_depth_proxy(area)

    if depth_proxy_max > depth_proxy_min:
        pct = (depth_proxy_cur - depth_proxy_min) / (depth_proxy_max - depth_proxy_min)
    else:
        pct = 0.5

    pct = max(0.0, min(pct, 1.0))
    target_x = ROBOT_X_MIN + pct * (ROBOT_X_MAX - ROBOT_X_MIN)

    target_x = max(ROBOT_X_MIN, min(target_x, ROBOT_X_MAX))
    target_y = max(min(ROBOT_Y_MIN, ROBOT_Y_MAX), min(target_y, max(ROBOT_Y_MIN, ROBOT_Y_MAX)))
    target_z = max(ROBOT_Z_MIN, min(target_z, ROBOT_Z_MAX))
    return target_x, target_y, target_z

def compute_hybrid_vs_target(tip_x, tip_y, area, current_x, current_y, current_z, pbvs_target_x, pbvs_target_y, pbvs_target_z, target_area):
    ex = tip_x - TARGET_PX_X
    ey = tip_y - TARGET_PX_Y
    pixel_error   = (ex**2 + ey**2) ** 0.5
    lateral_error = pixel_error

    ibvs_dy = -ex * IBVS_GAIN_LATERAL
    ibvs_dz = -ey * IBVS_GAIN_VERTICAL

    if target_area is not None and target_area > 0:
        depth_proxy_cur    = area_to_depth_proxy(area)
        depth_proxy_target = area_to_depth_proxy(target_area)
        depth_error        = depth_proxy_cur - depth_proxy_target
        depth_weight       = max(0.0, 1.0 - (lateral_error / PBVS_THRESHOLD))
        ibvs_dx = depth_error * IBVS_GAIN_DEPTH_PROXY * depth_weight
    else:
        ibvs_dx = 0.0

    ibvs_x = max(ROBOT_X_MIN, min(current_x + ibvs_dx, ROBOT_X_MAX))
    ibvs_y = max(min(ROBOT_Y_MIN, ROBOT_Y_MAX), min(current_y + ibvs_dy, max(ROBOT_Y_MIN, ROBOT_Y_MAX)))
    ibvs_z = max(ROBOT_Z_MIN, min(current_z + ibvs_dz, ROBOT_Z_MAX))

    if pixel_error >= PBVS_THRESHOLD:
        alpha = 1.0; mode  = "PBVS"
    elif pixel_error <= IBVS_THRESHOLD:
        alpha = 0.15; mode  = "IBVS"
    else:
        alpha = 0.15 + 0.85 * (pixel_error - IBVS_THRESHOLD) / (PBVS_THRESHOLD - IBVS_THRESHOLD)
        mode  = f"BLEND({alpha:.2f})"

    tx = max(ROBOT_X_MIN, min(alpha * pbvs_target_x + (1 - alpha) * ibvs_x, ROBOT_X_MAX))
    ty = max(min(ROBOT_Y_MIN, ROBOT_Y_MAX), min(alpha * pbvs_target_y + (1 - alpha) * ibvs_y, max(ROBOT_Y_MIN, ROBOT_Y_MAX)))
    tz = max(ROBOT_Z_MIN, min(alpha * pbvs_target_z + (1 - alpha) * ibvs_z, ROBOT_Z_MAX))

    return tx, ty, tz, mode, alpha, pixel_error