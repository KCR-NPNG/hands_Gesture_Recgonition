
import math
import numpy as np
from heartGest import is_single_hand_heart

def vector2d_angle(v1, v2):
    """
    求解二维向量夹角（单位：度）
    v1, v2: (x, y)
    返回:
        0~180 之间的角度；如果向量长度为 0，则返回 65535 作为无效值。
    """
    v1_x, v1_y = v1
    v2_x, v2_y = v2

    v1_norm = (v1_x ** 2 + v1_y ** 2) ** 0.5
    v2_norm = (v2_x ** 2 + v2_y ** 2) ** 0.5

    # 任意一个向量长度为 0，认为角度无效
    if v1_norm == 0 or v2_norm == 0:
        return 65535.0

    # 点积 / 模长
    _cos = (v1_x * v2_x + v1_y * v2_y) / (v1_norm * v2_norm)

    # ⭐ 关键：做截断，避免浮点误差导致 acos 域错误
    _cos = max(min(_cos, 1.0), -1.0)

    angle = math.degrees(math.acos(_cos))
    return angle  # 正常情况下在 [0, 180]


def get_finger_angles(hand_landmarks, img_w, img_h):
    """
    计算五个手指的弯曲角度。

    hand_landmarks: mediapipe 的 HandLandmark 对象 (21 点)
    img_w, img_h: 图像宽高，用于将归一化坐标转换为像素坐标

    返回:
        angle_list: [thumb_angle, index_angle, middle_angle, ring_angle, pinky_angle]
        index_tip: 食指指尖像素坐标 (x, y)，方便你做动态用
    """
    pts = []
    for lm in hand_landmarks.landmark:
        # 归一化坐标 -> 像素坐标
        pts.append((int(lm.x * img_w), int(lm.y * img_h)))

    angle_list = []

    # 1. Thumb (大拇指)
    # 向量: 0->2 vs 3->4
    angle_list.append(
        vector2d_angle(
            (pts[0][0] - pts[2][0], pts[0][1] - pts[2][1]),
            (pts[3][0] - pts[4][0], pts[3][1] - pts[4][1]),
        )
    )
    # print(111111, angle_list)
    # 2. Index (食指)
    # 向量: 0->6 vs 7->8
    angle_list.append(
        vector2d_angle(
            (pts[0][0] - pts[6][0], pts[0][1] - pts[6][1]),
            (pts[7][0] - pts[8][0], pts[7][1] - pts[8][1]),
        )
    )
    # print(222222, angle_list)
    # 3. Middle (中指)
    # 向量: 0->10 vs 11->12
    angle_list.append(
        vector2d_angle(
            (pts[0][0] - pts[10][0], pts[0][1] - pts[10][1]),
            (pts[11][0] - pts[12][0], pts[11][1] - pts[12][1]),
        )
    )
    # print(333333, angle_list)
    # 4. Ring (无名指)
    # 向量: 0->14 vs 15->16
    angle_list.append(
        vector2d_angle(
            (pts[0][0] - pts[14][0], pts[0][1] - pts[14][1]),
            (pts[15][0] - pts[16][0], pts[15][1] - pts[16][1]),
        )
    )
    # print(444444, angle_list)
    # 5. Pinky (小指)
    # 向量: 0->18 vs 19->20
    angle_list.append(
        vector2d_angle(
            (pts[0][0] - pts[18][0], pts[0][1] - pts[18][1]),
            (pts[19][0] - pts[20][0], pts[19][1] - pts[20][1]),
        )
    )
    # print(555555, angle_list)
    # 返回角度列表和食指指尖 (index_tip) 像素坐标
    index_tip = pts[8]
    return angle_list, index_tip

def get_finger_open_mask(angle_list,
                         thr_angle=105.0,
                         thr_angle_thumb=43.0):
    """
    根据角度判断每根手指是否“伸直”(open=True)。
    返回 dict: { "thumb": bool, "index": bool, ... } 或 None 表示错误。
    """
    if 65535.0 in angle_list:
        return None

    a_thumb, a_index, a_middle, a_ring, a_pinky = angle_list

    thumb_open  = a_thumb  < thr_angle_thumb
    index_open  = a_index  < thr_angle
    middle_open = a_middle < thr_angle
    ring_open   = a_ring   < thr_angle
    pinky_open  = a_pinky  < thr_angle

    return {
        "thumb":  thumb_open,
        "index":  index_open,
        "middle": middle_open,
        "ring":   ring_open,
        "pinky":  pinky_open,
    }

def finger_direction_local(hand_landmarks, finger="index"):
    """
    使用“指尖下一个关节 -> 指尖”的向量来计算方向。
    finger: "thumb" / "index" / "middle" / "ring" / "pinky"
    返回: "Up" / "Down" / "Left" / "Right" / "Unknown"
    """
    # Mediapipe Hands 索引：
    # Thumb:  3 = THUMB_IP,   4 = THUMB_TIP
    # Index:  7 = INDEX_DIP,  8 = INDEX_TIP
    # Middle: 11 = MIDDLE_DIP,12 = MIDDLE_TIP
    # Ring:   15 = RING_DIP,  16 = RING_TIP
    # Pinky:  19 = PINKY_DIP, 20 = PINKY_TIP

    if finger == "thumb":
        base_idx, tip_idx = 3, 4
    elif finger == "index":
        base_idx, tip_idx = 7, 8
    elif finger == "middle":
        base_idx, tip_idx = 11, 12
    elif finger == "ring":
        base_idx, tip_idx = 15, 16
    elif finger == "pinky":
        base_idx, tip_idx = 19, 20
    else:
        return "Unknown"

    base = hand_landmarks.landmark[base_idx]
    tip  = hand_landmarks.landmark[tip_idx]

    dx = tip.x - base.x
    dy = tip.y - base.y   # y 越大越“向下”
    length = (dx*dx + dy*dy) ** 0.5
    if length < 1e-6:
        return "Unknown"

    vx, vy = dx / length, dy / length

    # 右为 0°，逆时针为正，上是 90°
    angle = math.degrees(math.atan2(-vy, vx))
    if angle < 0:
        angle += 360.0

    # 方向区间（可再调）
    if 60.0 <= angle <= 120.0:
        return "Up"
    elif 240.0 <= angle <= 300.0:
        return "Down"
    elif angle <= 30.0 or angle >= 330.0:
        return "Right"
    elif 150.0 <= angle <= 210.0:
        return "Left"

    # 模糊区域：用分量兜底
    if abs(vy) >= abs(vx):
        return "Up" if vy < 0 else "Down"
    else:
        return "Right" if vx > 0 else "Left"

def get_open_finger_directions(hand_landmarks, open_mask):
    """
    对所有 open=True 的手指计算方向。
    返回 dict，例如:
        {
            "thumb": "Up",
            "index": "Right",
            "middle": None,
            ...
        }
    """
    dirs = {
        "thumb":  None,
        "index":  None,
        "middle": None,
        "ring":   None,
        "pinky":  None,
    }

    for finger in dirs.keys():
        if open_mask.get(finger):
            dirs[finger] = finger_direction_local(hand_landmarks, finger=finger)

    return dirs


def judge_static_gesture(angle_list):
    """
    只根据角度模式判定“形状手势”（不带方向）：
    Fist / Thumb / One / Yeah/Two / Three / Four / Five / Six / Seven ...
    """
    thr_angle = 105.0
    thr_thumb = 43.0

    if 65535.0 in angle_list:
        return "Error"

    a_thumb, a_index, a_middle, a_ring, a_pinky = angle_list

    thumb_open  = a_thumb  < thr_thumb
    index_open  = a_index  < thr_angle
    middle_open = a_middle < thr_angle
    ring_open   = a_ring   < thr_angle
    pinky_open  = a_pinky  < thr_angle

    # ✊ Fist: 五指全弯
    if (not thumb_open and not index_open and
        not middle_open and not ring_open and not pinky_open):
        return "Fist/Rock"

    # Thumb: 只有大拇指伸直
    if (thumb_open and not index_open and
        not middle_open and not ring_open and not pinky_open):
        return "Thumb"

    # One: 只有食指伸直
    if (not thumb_open and index_open and
        not middle_open and not ring_open and not pinky_open):
        return "One/Point"

    if (not thumb_open and not index_open and
        middle_open and not ring_open and not pinky_open):
        return "Middle Finger"


    # Yeah/Two: 食指 + 中指
    if (not thumb_open and index_open and
        middle_open and not ring_open and not pinky_open):
        return "Yeah/Two/Scissors"

    # Three: 食指 + 中指 + 无名指
    if (not thumb_open and index_open and
        middle_open and ring_open and not pinky_open):
        return "Three"

    # Four: 四指伸直，大拇指弯
    if (not thumb_open and index_open and
        middle_open and ring_open and pinky_open):
        return "Four"

    # Five: 五指全伸
    if (thumb_open and index_open and
        middle_open and ring_open and pinky_open):
        return "Five"

    # Six: 大拇指 + 小指
    if (thumb_open and not index_open and
        not middle_open and not ring_open and pinky_open):
        return "Six"

    # Seven: 大拇指 + 食指
    if (thumb_open and index_open and
        not middle_open and not ring_open and not pinky_open):
        return "Seven"

    if (not thumb_open and not index_open and
        middle_open and ring_open and pinky_open):
        return "Ok"

    return "Unknown"

def classify_single_hand_gesture(hand_landmarks, img_w, img_h):
    """
    统一封装：
    输入：单只手的 hand_landmarks + 图像宽高
    输出： (final_gesture_name, index_tip)

    final_gesture_name 例子：
        "Fist"
        "Thumb-Up"
        "Thumb-Left"
        "Point-Up"
        "Yeah/Two-Right"
        "Five"
        ...
    """
    angle_list, index_tip = get_finger_angles(hand_landmarks, img_w, img_h)

    # 有错误就直接返回 Error
    if 65535.0 in angle_list:
        return "Error", index_tip

    open_mask = get_finger_open_mask(angle_list)
    if open_mask is None:
        return "Error", index_tip
    
    # ✅ 最小改动：单手爱心优先判别（在 base_gesture 之前或之后都行，建议放这里）
    if is_single_hand_heart(hand_landmarks, open_mask=open_mask):
        return "Heart", index_tip

    base_gesture = judge_static_gesture(angle_list)
    if base_gesture in ["Error", "Unknown"]:
        return base_gesture, index_tip

    # 计算所有伸直手指的方向
    dirs = get_open_finger_directions(hand_landmarks, open_mask)

    # ===== 在这里把“形状 + 方向”组合成最终标签 =====
    final = base_gesture

    # 1) One -> Point-方向（用食指）
    if "One" in base_gesture and dirs["index"]:
        final = f"Point-{dirs['index']}"

    # 2) Thumb -> Thumb-方向
    elif "Thumb" in base_gesture and dirs["thumb"]:
        final = f"Thumb-{dirs['thumb']}"

    # 3) Yeah/Two / Three / Seven 等，可以挂上 index 的方向
    elif base_gesture in ["Yeah/Two", "Three", "Seven"]:
        main_dir = dirs["index"] or dirs["middle"]
        if main_dir:
            final = f"{base_gesture}-{main_dir}"

    # 4) Six 可以用 thumb 或 pinky 的方向（这里用 thumb）
    elif base_gesture == "Six" and dirs["thumb"]:
        final = f"Six-{dirs['thumb']}"

    # 其他（Fist / Four / Five ...）就不加方向
    return final, index_tip

def classify_hand_gesture(hand_input, img_w, img_h, multi_handedness=None):
    """
    统一入口：支持单手 / 双手

    - hand_input 是单手: hand_landmarks
        返回 (gesture_name, index_tip)

    - hand_input 是双手: list[hand_landmarks] / results.multi_hand_landmarks
        返回 (gesture_name, (x,y))   # (x,y) 用于 putText 的位置
    """

    # ========= 情况 A：传入的是单只手 =========
    # 静态场景应该都走这里
    if hasattr(hand_input, "landmark"):
        # 如果你的 classify_single_hand_gesture 需要 handedness，可以自己改成：
        #   return classify_single_hand_gesture(hand_input, img_w, img_h, multi_handedness)
        return classify_single_hand_gesture(hand_input, img_w, img_h)

    # ========= 情况 B：传入的是多只手（通常 2 只，用于交互场景） =========
    if hand_input is None or len(hand_input) < 2:
        return "Error", (50, 80)

    # 只取前两只（你也可以拓展为挑选最重要的两只）
    h1 = hand_input[0]
    h2 = hand_input[1]

    g1, pt1 = classify_single_hand_gesture(h1, img_w, img_h)
    g2, pt2 = classify_single_hand_gesture(h2, img_w, img_h)

    # putText 的位置：两只手食指指尖的中点（更自然）
    draw_pt = (int((pt1[0] + pt2[0]) / 2), int((pt1[1] + pt2[1]) / 2))

    # ---------- 一些辅助函数，让逻辑更清晰 ----------
    def is_five(g):      return "Five" in g     # 张开手掌
    def is_fist(g):      return "Fist" in g     # 握拳
    def is_point(g):     return ("Point" in g) or ("One" in g)  # 指/一根手指
    def is_scissors(g):  return any(s in g for s in ("Yeah", "Two", "Scissors"))

    # 只要有一只是 Error / Unknown，就认为组合不可靠
    if g1 in ("Error", "Unknown") or g2 in ("Error", "Unknown"):
        return "TwoHands-Error", draw_pt

    # ============ 组合规则（你可以按自己需求继续扩展）===========

    # 1) 双拳 -> Fist-Bump
    if is_fist(g1) and is_fist(g2):
        return "Fist-Bump", draw_pt

    # 2) 双开掌 -> Put-Palms-Together（比如双手合十/双掌对着）
    if is_five(g1) and is_five(g2):
        return "Put-Palms-Together", draw_pt

    # 3) 一只开掌 + 一只指/One -> Stop
    if (is_five(g1) and is_point(g2)) or (is_five(g2) and is_point(g1)):
        return "Stop", draw_pt

    # 4) 双剪刀 -> TwoHands-Scissors
    if is_scissors(g1) and is_scissors(g2):
        return "TwoHands-Scissors", draw_pt

    # 5) 只要有一只是 Point/One，就把两个姿态都带上
    if is_point(g1) or is_point(g2):
        return f"TwoHands({g1} + {g2})", draw_pt

    # 6) 默认：直接返回两个单手的组合标签（至少信息不丢）
    return f"TwoHands({g1} + {g2})", draw_pt
