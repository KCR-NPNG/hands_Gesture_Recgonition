import math

def _is_edge_hand(hand_lms, edge_margin=0.05, out_of_frame_tol=0.2):
    """
    判断这只手是不是“飘在边缘 / 基本出界”的手。
    只看 2D 归一化坐标 (0~1)。
    """
    xs = [lm.x for lm in hand_lms.landmark]
    ys = [lm.y for lm in hand_lms.landmark]

    xmin, xmax = min(xs), max(xs)
    ymin, ymax = min(ys), max(ys)

    # 1) 整个手都在可视区域外（严重越界）
    if xmax < 0 - out_of_frame_tol or xmin > 1 + out_of_frame_tol:
        return True
    if ymax < 0 - out_of_frame_tol or ymin > 1 + out_of_frame_tol:
        return True

    # 2) 中心点非常靠近画面边缘（只露一点点）
    cx = sum(xs) / len(xs)
    cy = sum(ys) / len(ys)

    if cx < edge_margin or cx > 1 - edge_margin:
        return True
    if cy < edge_margin or cy > 1 - edge_margin:
        return True

    return False


def _min_inter_hand_distance_2d(hand1_lms, hand2_lms):
    """
    计算两只手之间的“最小点对点距离”（2D 归一化坐标上）。
    hand1_lms / hand2_lms: mediapipe 的单只手 landmarks（21 个点）
    """
    min_d2 = float("inf")

    for lm1 in hand1_lms.landmark:
        for lm2 in hand2_lms.landmark:
            dx = lm1.x - lm2.x
            dy = lm1.y - lm2.y
            d2 = dx * dx + dy * dy
            if d2 < min_d2:
                min_d2 = d2

    if min_d2 == float("inf"):
        return 999.0  # 理论不会出现，只是兜底
    return math.sqrt(min_d2)


def interaction(
    multi_hand_landmarks,
    multi_hand_world_landmarks=None,   # 仅为兼容，下面不再使用 world
    min_pair_dist_2d=0.08,            # ★ 阈值：两手最近点距离 < 这个值 → 认为在交互
    enable_edge_filter=True
):
    """
    判断是否“交互”的新版逻辑（几何最小距离版）：

    - 不再依赖“手掌大小”“比例归一化”；
    - 只考虑所有点对点距离中的最小值：
        min_dist = min_{i∈hand1, j∈hand2} ||p_i - p_j||_2
      如果 min_dist < min_pair_dist_2d → True (交互)
      否则 False (非交互)
    - 坐标使用 mediapipe 的 2D 归一化坐标 (0~1)；
    - multi_hand_world_landmarks 参数保留只是为了兼容旧接口，这里不用。

    参数：
        multi_hand_landmarks : results.multi_hand_landmarks
        min_pair_dist_2d     : 最近点距离阈值（归一化坐标，建议 0.05~0.12 之间微调）
        enable_edge_filter   : 是否启用边缘过滤（防止把边缘幽灵手配对）

    返回：
        is_interacting: bool
    """

    if multi_hand_landmarks is None or len(multi_hand_landmarks) < 2:
        return False

    # 1) 拿出所有手（可能 >=2）
    hands = list(multi_hand_landmarks)

    # 2) 过滤掉明显在边缘 / 出界的手（可选）
    if enable_edge_filter:
        hands = [h for h in hands if not _is_edge_hand(h)]
        if len(hands) < 2:
            return False

    # 3) 对每一对手（i,j）计算点对点最小距离，取其中最小的一对
    global_min_dist = float("inf")

    n = len(hands)
    for i in range(n):
        for j in range(i + 1, n):
            d = _min_inter_hand_distance_2d(hands[i], hands[j])
            if d < global_min_dist:
                global_min_dist = d

    # 调试时打印一眼，方便你在线调阈值
    print(f"[interaction] min_pair_dist_2d = {global_min_dist:.4f}")

    # 4) 只看这个最小距离是否小于阈值
    if global_min_dist < min_pair_dist_2d:
        return True
    else:
        return False
