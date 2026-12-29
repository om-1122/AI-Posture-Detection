import math
import numpy as np
import mediapipe as mp

P = mp.solutions.pose.PoseLandmark

# ==========================================
# MATHEMATICAL ANGLE CALCULATION
# ==========================================
def calculate_angle(a, b, c):
    """
    Calculate the angle at point B.
    Uses normalized 2D image coordinates.
    Returns degrees between 0 and 180.
    """
    a = np.array(a[:2], dtype=float)
    b = np.array(b[:2], dtype=float)
    c = np.array(c[:2], dtype=float)

    ba = a - b
    bc = c - b

    mag_ba = np.linalg.norm(ba)
    mag_bc = np.linalg.norm(bc)

    if mag_ba < 1e-8 or mag_bc < 1e-8:
        return None

    cosine = np.dot(ba, bc) / (mag_ba * mag_bc)
    cosine = np.clip(cosine, -1.0, 1.0)

    angle = np.degrees(np.arccos(cosine))
    return round(float(angle), 2)

# ==========================================
# LANDMARK HELPERS
# ==========================================
def get_point(landmarks, landmark_id):
    landmark = landmarks[landmark_id.value]
    return np.array([
        landmark.x,
        landmark.y,
        landmark.z
    ], dtype=float)

def get_visibility(landmarks, landmark_id):
    return float(landmarks[landmark_id.value].visibility)

def midpoint(a, b):
    return (a + b) / 2

def points_visible(landmarks, landmark_ids, threshold=0.5):
    return all(
        get_visibility(landmarks, landmark_id) >= threshold
        for landmark_id in landmark_ids
    )

# ==========================================
# JOINT ANGLES
# ==========================================
def get_joint_angles(landmarks):
    joints = {
        "left_elbow": (
            P.LEFT_SHOULDER,
            P.LEFT_ELBOW,
            P.LEFT_WRIST
        ),
        "right_elbow": (
            P.RIGHT_SHOULDER,
            P.RIGHT_ELBOW,
            P.RIGHT_WRIST
        ),
        "left_shoulder": (
            P.LEFT_ELBOW,
            P.LEFT_SHOULDER,
            P.LEFT_HIP
        ),
        "right_shoulder": (
            P.RIGHT_ELBOW,
            P.RIGHT_SHOULDER,
            P.RIGHT_HIP
        ),
        "left_hip": (
            P.LEFT_SHOULDER,
            P.LEFT_HIP,
            P.LEFT_KNEE
        ),
        "right_hip": (
            P.RIGHT_SHOULDER,
            P.RIGHT_HIP,
            P.RIGHT_KNEE
        ),
        "left_knee": (
            P.LEFT_HIP,
            P.LEFT_KNEE,
            P.LEFT_ANKLE
        ),
        "right_knee": (
            P.RIGHT_HIP,
            P.RIGHT_KNEE,
            P.RIGHT_ANKLE
        ),
        "left_ankle": (
            P.LEFT_KNEE,
            P.LEFT_ANKLE,
            P.LEFT_FOOT_INDEX
        ),
        "right_ankle": (
            P.RIGHT_KNEE,
            P.RIGHT_ANKLE,
            P.RIGHT_FOOT_INDEX
        )
    }

    results = {}

    for name, ids in joints.items():
        if not points_visible(landmarks, ids):
            results[name] = None
            continue

        a = get_point(landmarks, ids[0])
        b = get_point(landmarks, ids[1])
        c = get_point(landmarks, ids[2])

        results[name] = calculate_angle(a, b, c)

    return results

# ==========================================
# SHOULDER AND HIP ALIGNMENT
# ==========================================
def calculate_alignment(landmarks):
    pairs = {
        "shoulders": (
            P.LEFT_SHOULDER,
            P.RIGHT_SHOULDER
        ),
        "hips": (
            P.LEFT_HIP,
            P.RIGHT_HIP
        )
    }

    results = {}

    for name, (left_id, right_id) in pairs.items():
        if not points_visible(landmarks, (left_id, right_id)):
            results[name] = None
            continue

        left = get_point(landmarks, left_id)
        right = get_point(landmarks, right_id)

        dx = right[0] - left[0]
        dy = right[1] - left[1]

        angle = math.degrees(math.atan2(dy, dx))

        results[name] = {
            "left_right_height_difference": round(float(abs(dy)), 4),
            "line_inclination_degrees": round(float(angle), 2)
        }

    return results

# ==========================================
# BODY SYMMETRY
# ==========================================
def calculate_symmetry(landmarks):
    measurements = {
        "shoulder_height_difference": (
            P.LEFT_SHOULDER,
            P.RIGHT_SHOULDER
        ),
        "hip_height_difference": (
            P.LEFT_HIP,
            P.RIGHT_HIP
        ),
        "knee_height_difference": (
            P.LEFT_KNEE,
            P.RIGHT_KNEE
        ),
        "ankle_height_difference": (
            P.LEFT_ANKLE,
            P.RIGHT_ANKLE
        )
    }

    results = {}

    for name, (left_id, right_id) in measurements.items():
        if not points_visible(landmarks, (left_id, right_id)):
            results[name] = None
            continue

        left = get_point(landmarks, left_id)
        right = get_point(landmarks, right_id)

        results[name] = round(
            float(abs(left[1] - right[1])), 4
        )

    return results

# ==========================================
# HEAD POSITION
# ==========================================
def calculate_head_position(landmarks):
    required = [
        P.LEFT_EAR,
        P.RIGHT_EAR,
        P.LEFT_SHOULDER,
        P.RIGHT_SHOULDER,
        P.LEFT_HIP,
        P.RIGHT_HIP
    ]

    if not points_visible(landmarks, required):
        return None

    left_ear = get_point(landmarks, P.LEFT_EAR)
    right_ear = get_point(landmarks, P.RIGHT_EAR)
    left_shoulder = get_point(landmarks, P.LEFT_SHOULDER)
    right_shoulder = get_point(landmarks, P.RIGHT_SHOULDER)
    left_hip = get_point(landmarks, P.LEFT_HIP)
    right_hip = get_point(landmarks, P.RIGHT_HIP)

    ear_mid = midpoint(left_ear, right_ear)
    shoulder_mid = midpoint(left_shoulder, right_shoulder)
    hip_mid = midpoint(left_hip, right_hip)

    torso_length = np.linalg.norm(
        shoulder_mid[:2] - hip_mid[:2]
    )

    if torso_length < 1e-8:
        return None

    return {
        "head_horizontal_offset": round(
            float(ear_mid[0] - shoulder_mid[0]), 4
        ),
        "head_vertical_offset": round(
            float(ear_mid[1] - shoulder_mid[1]), 4
        ),
        "normalized_head_offset": round(
            float(
                np.linalg.norm(
                    ear_mid[:2] - shoulder_mid[:2]
                ) / torso_length
            ), 4
        )
    }

# ==========================================
# TRUNK INCLINATION
# ==========================================
def calculate_trunk_inclination(landmarks):
    required = [
        P.LEFT_SHOULDER,
        P.RIGHT_SHOULDER,
        P.LEFT_HIP,
        P.RIGHT_HIP
    ]

    if not points_visible(landmarks, required):
        return None

    shoulder_mid = midpoint(
        get_point(landmarks, P.LEFT_SHOULDER),
        get_point(landmarks, P.RIGHT_SHOULDER)
    )
    hip_mid = midpoint(
        get_point(landmarks, P.LEFT_HIP),
        get_point(landmarks, P.RIGHT_HIP)
    )

    vector = shoulder_mid[:2] - hip_mid[:2]

    angle = math.degrees(
        math.atan2(vector[0], -vector[1])
    )

    return round(float(angle), 2)

# ==========================================
# BODY POSITION CLASSIFICATION (NEW)
# ==========================================
def classify_body_position(landmarks, joint_angles):
    """
    Improved classification with better handling of crossed legs and sitting.
    """
    if landmarks is None:
        return "unknown"

    left_knee = joint_angles.get("left_knee")
    right_knee = joint_angles.get("right_knee")
    left_hip = joint_angles.get("left_hip")
    right_hip = joint_angles.get("right_hip")

    knee_angles = [a for a in (left_knee, right_knee) if a is not None]
    hip_angles = [a for a in (left_hip, right_hip) if a is not None]

    avg_knee = np.mean(knee_angles) if knee_angles else None
    avg_hip = np.mean(hip_angles) if hip_angles else None

    # Detect possible crossed legs (one knee very bent, other more open)
    crossed_legs_possible = False
    if left_knee is not None and right_knee is not None:
        if (left_knee < 50 and right_knee > 90) or (right_knee < 50 and left_knee > 90):
            crossed_legs_possible = True

    try:
        left_hip_pt = get_point(landmarks, P.LEFT_HIP)
        right_hip_pt = get_point(landmarks, P.RIGHT_HIP)
        left_knee_pt = get_point(landmarks, P.LEFT_KNEE)
        right_knee_pt = get_point(landmarks, P.RIGHT_KNEE)
        left_ankle_pt = get_point(landmarks, P.LEFT_ANKLE)
        right_ankle_pt = get_point(landmarks, P.RIGHT_ANKLE)

        hip_y = (left_hip_pt[1] + right_hip_pt[1]) / 2
        knee_y = (left_knee_pt[1] + right_knee_pt[1]) / 2
        ankle_y = (left_ankle_pt[1] + right_ankle_pt[1]) / 2
    except Exception:
        hip_y = knee_y = ankle_y = None

    # === Improved Decision Logic ===

    # Strong sitting indicators
    if crossed_legs_possible:
        return "sitting"   # Crossed legs almost always mean sitting

    if avg_hip is not None and avg_hip < 130:
        return "sitting"

    if avg_knee is not None:
        if avg_knee > 165:
            return "standing"
        if 70 <= avg_knee <= 145:
            return "sitting"
        if avg_knee < 60:
            # Very low knee angle could be deep squat OR crossed leg
            # Prefer sitting if hips are not very low
            if avg_hip is not None and avg_hip > 90:
                return "sitting"
            return "squatting"

    # Fallback using relative heights
    if hip_y is not None and knee_y is not None:
        if abs(hip_y - knee_y) < 0.10:
            return "sitting"
        if knee_y > hip_y + 0.15:
            return "standing"

    return "unknown"

# ==========================================
# MAIN ANALYSIS
# ==========================================
def analyze_posture(landmarks):
    if landmarks is None:
        return None

    joint_angles = get_joint_angles(landmarks)
    body_position = classify_body_position(landmarks, joint_angles)

    return {
        "body_position": body_position,          # NEW: sitting / standing / etc.
        "joint_angles_degrees": joint_angles,
        "body_alignment": calculate_alignment(landmarks),
        "body_symmetry": calculate_symmetry(landmarks),
        "head_position": calculate_head_position(landmarks),
        "trunk_inclination_degrees": calculate_trunk_inclination(landmarks),
        "landmark_visibility": {
            "average_visibility": round(
                float(np.mean([
                    landmark.visibility
                    for landmark in landmarks
                ])), 4
            ),
            "visible_landmarks": sum(
                landmark.visibility >= 0.5
                for landmark in landmarks
            ),
            "total_landmarks": len(landmarks)
        },
        "measurement_information": {
            "coordinate_system": "2D image plane",
            "camera_view": "Unknown",
            "medical_diagnosis": False,
            "limitations": [
                "Camera perspective may affect measurements.",
                "A single photograph cannot show movement over time.",
                "Front and side views provide different information.",
                "Some landmarks may be hidden or incorrectly detected.",
                "Body position classification is approximate and based on static angles."
            ]
        }
    }
