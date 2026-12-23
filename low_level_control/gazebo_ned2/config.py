import math
from tf.transformations import quaternion_from_euler


# ==========================================
# NETWORK CONFIGURATION
# ==========================================
UDP_HOST = "127.0.0.1"
UDP_LISTEN_PORT = 5005
UDP_DASHBOARD_PORT = 5008
UDP_PORT_IBVS = 5007
UDP_PORT_IMITATION = 5006
UDP_TIMEOUT     = 2.0

# ==========================================
# ROBOT WORKSPACE LIMITS
# ==========================================
ROBOT_X_MIN = 0.20;  ROBOT_X_MAX = 0.32
ROBOT_Y_MIN = 0.06;  ROBOT_Y_MAX = -0.06
ROBOT_Z_MIN = 0.22;  ROBOT_Z_MAX = 0.28

HORIZONTAL_QUAT = quaternion_from_euler(0, 0, 0)

# ==========================================
# VISION & FILTERING
# ==========================================
PIXEL_DEADBAND      = 3
CARTESIAN_DEADBAND  = 0.0005
MAX_SINGLE_MOVE_M   = 0.050
EMA_ALPHA           = 0.60    
MAX_STATIONARY_TIME = 1.5
REJECT_TIMEOUT      = 1.5    
MAX_PIXEL_JUMP      = 180
MAX_AREA_RATIO      = 3.0
IMG_MARGIN          = 5
MIN_VALID_AREA      = 200
CALIBRATION_FREEZE_AFTER = 30.0

# Dashboard Specific
PROPAGATE_EVERY = 2
ALPHA_OVERLAY = 0.5
SAFE_RADIUS_PX = 40

# ==========================================
# HYBRID VS ZONES
# ==========================================
ZONE_A_RADIUS  = 40
ZONE_C_RADIUS  = 120
PBVS_THRESHOLD = 120
IBVS_THRESHOLD = 40

IBVS_GAIN_LATERAL     = 0.0003
IBVS_GAIN_VERTICAL    = 0.0003
IBVS_GAIN_DEPTH_PROXY = 0.5

# ==========================================
# VELOCITY ZONES
# ==========================================
ZONE_1_RADIUS = 0.25; ZONE_2_RADIUS = 0.55
ZONE_1_VEL = 0.15;  ZONE_1_ACC = 0.15
ZONE_2_VEL = 0.40;  ZONE_2_ACC = 0.35
ZONE_3_VEL = 0.80;  ZONE_3_ACC = 0.70

# ==========================================
# IBVS CONTINUOUS STREAMING GAINS
# ==========================================
# Tuning knobs: Start extremely low for safety!
K_LATERAL = 0.0000   
K_DEPTH   = 0.000000