import math

# ===== Single-hand Heart (Half-Heart) detection =====
WRIST = 0
THUMB_TIP = 4
INDEX_TIP = 8
MIDDLE_TIP = 12
RING_TIP = 16
PINKY_TIP = 20
INDEX_MCP = 5
PINKY_MCP = 17

def _p(lm):
    return (lm.x, lm.y)

def _dist(a, b):
    return math.hypot(a[0]-b[0], a[1]-b[1])

def _hand_scale(hand_landmarks):
    lms = hand_landmarks.landmark
    # 用手掌宽度做尺度（远近变化鲁棒）
    return _dist(_p(lms[INDEX_MCP]), _p(lms[PINKY_MCP])) + 1e-6

def is_single_hand_heart(hand_landmarks, open_mask=None,
                         tip_close_thr=0.55,
                         require_thumb_index_open=True,
                         other_fingers_fold_min=2):
    """
    单手比心/半心：
    - thumb_tip 和 index_tip 距离近（归一化）
    -（可选）要求 thumb/index 是伸直态
    -（可选）要求其他三指至少有2根是“收拢态”（减少误判）
    """
    lms = hand_landmarks.landmark
    scale = _hand_scale(hand_landmarks)

    thumb_tip = _p(lms[THUMB_TIP])
    index_tip = _p(lms[INDEX_TIP])

    # 1) 核心：拇指尖与食指尖接近
    d_ti = _dist(thumb_tip, index_tip) / scale
    if d_ti > tip_close_thr:
        return False

    # 2) 可选：要求 thumb/index 是 open（你已经算了 open_mask 就直接用）
    if require_thumb_index_open and open_mask is not None:
        if not (open_mask.get("thumb", False) and open_mask.get("index", False)):
            return False

    # 3) 可选：其他三指至少有两根不要完全伸直（用 open_mask 最省事）
    if open_mask is not None:
        folded_cnt = sum([
            not open_mask.get("middle", False),
            not open_mask.get("ring", False),
            not open_mask.get("pinky", False),
        ])
        if folded_cnt < other_fingers_fold_min:
            return False

    return True
