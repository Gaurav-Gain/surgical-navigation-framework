import os

# ==========================================
# DYNAMIC SEARCH UTILITY
# ==========================================
def find_path(target_name, search_path=".", default=None):
    """
    Recursively searches for a file or directory starting from search_path.
    Ignores hidden directories (like .conda, .git) to prevent false positives.
    """
    for root, dirs, files in os.walk(search_path):
        # Prevent scanning hidden environment folders
        dirs[:] = [d for d in dirs if not d.startswith('.')]
        
        if target_name in files:
            return os.path.abspath(os.path.join(root, target_name))
        if target_name in dirs:
            return os.path.abspath(os.path.join(root, target_name))
            
    if default is not None:
        return default
    raise FileNotFoundError(f"[Config Error] Could not find '{target_name}' in '{os.path.abspath(search_path)}'")

# ==========================================
# CAMERA PROFILES (Intrinsic Calibration)
# ==========================================
CAMERA_PROFILES = {
    "gazebo": {
        "fx": 381.4,
        "fy": 381.4,
        "cx": 320.0,
        "cy": 240.0,
        "width": 640,
        "height": 480,
        "dist_coeffs": [0.0, 0.0, 0.0, 0.0, 0.0],
        "calib_factor": 0.1018  
    },
    "webcam": {
        "fx": 443.12,
        "fy": 530.69,
        "cx": 243.57,
        "cy": 187.43,
        "width": 480,
        "height": 320,
        "dist_coeffs": [-0.48728622, 0.13719854, -0.00363656, 0.00316729, 0.1743076],
        "calib_factor": 0.26  
    },
    "standing_webcam": {
        "fx": 1479.60,
        "fy": 1478.35,
        "cx": 384.81,
        "cy": 194.62,
        "width": 640,
        "height": 480,
        "dist_coeffs": [-0.01238503, 0.94507265, -0.00990668, -0.00190238, 0.0],
        "calib_factor": 0.26
    },
    "laparoscope": {
        "fx": 1337.21,
        "fy": 1334.77,
        "cx": 1018.53,
        "cy": 542.86,
        "width": 1920,
        "height": 1080,
        "dist_coeffs": [0.139437, -0.512542, -0.000145, 0.001119, 0.429512],
        "calib_factor": 1.0
    }
}

# ==========================================
# DYNAMIC PATH RESOLUTION
# ==========================================
# Dynamically locate the SAM 2 weights and config
_REPO_DIR = os.path.dirname(os.path.abspath(__file__))
_DEFAULT_SAM2_CANDIDATES = [
    os.environ.get("SURGICAL_NAV_SAM2_CKPT", ""),
    os.path.join(_REPO_DIR, "models", "checkpoints", "sam2.1_hiera_tiny.pt"),
    "/home/gaurav/sam2_latest/checkpoints/sam2.1_hiera_tiny.pt",
]
try:
    SAM2_CKPT = find_path("sam2.1_hiera_tiny.pt")
except FileNotFoundError:
    SAM2_CKPT = next((p for p in _DEFAULT_SAM2_CANDIDATES if os.path.isfile(p)), None)
    if SAM2_CKPT is None:
        try:
            SAM2_CKPT = find_path("sam2_hiera_tiny.pt")
        except FileNotFoundError:
            SAM2_CKPT = None

# Locate the config YAML or default to relative config string
# SAM 2 uses Hydra, which requires exactly this string format (no absolute paths)
SAM2_CFG = "sam2.1_hiera_t.yaml"

# Dynamically locate or create the trajectory output directory
CSV_DIR = os.path.join(os.getcwd(), "tip coordinates")
os.makedirs(CSV_DIR, exist_ok=True)
CSV_PATH = os.path.join(CSV_DIR, "tip_trajectory.csv")

# ==========================================
# UI & CV PARAMETERS
# ==========================================
ALPHA_OVERLAY = 0.55
MIN_MASK_AREA = 150
WIDTH_WINDOW = 15
SAFE_RADIUS_PX = 30

# ==========================================
# CALIBRATION
# ==========================================
GAZEBO_CALIBRATION_FACTOR = 0.1018
WEBCAM_CALIBRATION_FACTOR = 0.26

# ==========================================
# SYSTEM SETTINGS
# ==========================================
PROPAGATE_EVERY = 1

# ==========================================
# NETWORK / UDP
# ==========================================
UDP_HOST = "127.0.0.1"
UDP_PORT_DATA = 5005
UDP_PORT_CTRL = 5006          # legacy/unused
UDP_PORT_IMITATION = 5006     # target port for START_IMITATION
UDP_PORT_IBVS = 5007          # target port for START_IBVS
UDP_DASHBOARD_PORT = 5008
UDP_DESTINATIONS = [UDP_PORT_DATA, 5010]  # pub/sub targets for tip telemetry