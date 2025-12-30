import math

SPAN_STABILITY_THRESHOLD = 0.25
WAVE_COUNT_THRESHOLD = 3
WAVE_MIN_DX_LEN = 0.35
SWIPE_THRESHOLD = 0.20

# ===== Clap detection thresholds (add) =====
CLAP_WINDOW_POINTS = 10              # 用最近多少帧做拍手判断（越大越稳但越慢）
CLAP_CONTACT_THRESHOLD = 0.10        # 两手wrist距离小于该值视为“拍到”（归一化坐标）
CLAP_MIN_START_SEPARATION = 0.18     # 窗口开始时两手距离至少要这么大，避免一开始就贴着误触
CLAP_APPROACH_THRESHOLD = 0.14       # 距离下降幅度至少这么多才算“拍手靠近”
CLAP_MAX_TIME_TO_CONTACT = 0.35      # 从窗口开始到最小距离的时间上限（秒）
CLAP_MIN_APPROACH_SPEED = 0.8        # (approach/dt) 下限，越大越“需要快”
CLAP_MIN_TRAVEL = 0.10               # 接触前两手移动总量下限，避免静止抖动误触
CLAP_REBOUND_THRESHOLD = 0.05        # 可选：接触后回弹距离（不满足也可用速度触发）

def detect_clap(point_histories):
    """
    Two-hand clap detection.
    points: [(t, wrist_x, wrist_y, index_x, index_y, span), ...]
    """
    if "Left" not in point_histories or "Right" not in point_histories:
        return False, "None"

    hist_l = point_histories["Left"]
    hist_r = point_histories["Right"]

    if len(hist_l) < 3 or len(hist_r) < 3:
        return False, "None"

    pts_l = list(hist_l)
    pts_r = list(hist_r)

    k = min(len(pts_l), len(pts_r), CLAP_WINDOW_POINTS)
    pts_l = pts_l[-k:]
    pts_r = pts_r[-k:]

    # 两手稳定性检查（复用你现有的SPAN_STABILITY_THRESHOLD）
    spans_l = [p[5] for p in pts_l]
    spans_r = [p[5] for p in pts_r]
    if (max(spans_l) - min(spans_l)) > SPAN_STABILITY_THRESHOLD:
        return False, "None"
    if (max(spans_r) - min(spans_r)) > SPAN_STABILITY_THRESHOLD:
        return False, "None"

    # 计算窗口内每帧两手wrist间距离
    ts = []
    dists = []
    for pl, pr in zip(pts_l, pts_r):
        t = pl[0]  # 通常左右手同一帧时间戳一致；不一致也够用
        dx = pl[1] - pr[1]
        dy = pl[2] - pr[2]
        dist = math.sqrt(dx * dx + dy * dy)
        ts.append(t)
        dists.append(dist)

    dist_start = dists[0]
    dist_end = dists[-1]
    dist_min = min(dists)
    i_min = dists.index(dist_min)

    # 1) 开始时要有一定间距，避免本来就很近造成误触
    if dist_start < CLAP_MIN_START_SEPARATION:
        return False, "None"

    # 2) 需要真的“拍到”（距离足够小）
    if dist_min > CLAP_CONTACT_THRESHOLD:
        return False, "None"

    # 3) 需要明显靠近
    approach = dist_start - dist_min
    if approach < CLAP_APPROACH_THRESHOLD:
        return False, "None"

    # 4) 需要在较短时间内完成靠近
    t_start = ts[0]
    t_min = ts[i_min]
    dt_to_contact = t_min - t_start
    if dt_to_contact <= 0 or dt_to_contact > CLAP_MAX_TIME_TO_CONTACT:
        return False, "None"

    approach_speed = approach / dt_to_contact

    # 5) 接触前两手确实在动（用wrist轨迹长度）
    def _path_len(pts, end_i):
        L = 0.0
        for i in range(1, end_i + 1):
            dx = pts[i][1] - pts[i - 1][1]
            dy = pts[i][2] - pts[i - 1][2]
            L += math.sqrt(dx * dx + dy * dy)
        return L

    l_travel = _path_len(pts_l, i_min)
    r_travel = _path_len(pts_r, i_min)
    if (l_travel + r_travel) < CLAP_MIN_TRAVEL:
        return False, "None"

    # 6) 可选：看是否有“回弹”（更像拍手而不是合十停住）
    rebound = (dist_end - dist_min) > CLAP_REBOUND_THRESHOLD

    # 7) 方向约束：接触前左右手相向运动（假设x轴向右为正）
    l_dx = pts_l[i_min][1] - pts_l[0][1]
    r_dx = pts_r[i_min][1] - pts_r[0][1]
    towards_each_other = (l_dx > 0) and (r_dx < 0)

    # 触发条件：速度足够快且相向，或者存在回弹（两者满足其一即可）
    if (approach_speed >= CLAP_MIN_APPROACH_SPEED and towards_each_other) or rebound:
        hist_l.clear()
        hist_r.clear()
        return True, "Clap"

    return False, "None"



def detect_dynamic_gesture(point_histories, hand_label):
    """对指定手（Left/Right）的历史进行动态手势检测"""
    hist = point_histories[hand_label]
    if len(hist) < 3:
        return False, "None"

    points = list(hist)

    # === 1. 稳定性检查 (防止握拳误触) ===
    spans = [p[5] for p in points]
    span_diff = max(spans) - min(spans)

    if span_diff > SPAN_STABILITY_THRESHOLD:
        # 手型变化太大，视为不稳定，不触发动态手势
        return False, "None"
    
    #     # === 1.5 拍手检测 (Clap) - two-hand ===
    # clap_ok, clap_name = detect_clap(point_histories)
    # if clap_ok:
    #     return True, clap_name

    # === 2. 准备基础变量 ===
    total_wrist_dx = points[-1][1] - points[0][1]
    total_wrist_dy = points[-1][2] - points[0][2]

    x_coords = [p[3] for p in points]
    y_coords = [p[4] for p in points]
    x_spread = max(x_coords) - min(x_coords)
    y_spread = max(y_coords) - min(y_coords)

    wrist_path_len = 0.0
    wrist_dx_len = 0.0
    index_dx_len = 0.0
    index_dy_len = 0.0

    wrist_x_direction_changes = 0
    wrist_last_dx = 0.0
    wrist_dir_threshold = 0.003  # 变向死区

    # === 3. 循环计算路径长度与变向 ===
    for i in range(1, len(points)):
        wrist_dx = points[i][1] - points[i - 1][1]
        wrist_dy = points[i][2] - points[i - 1][2]
        index_dx = points[i][3] - points[i - 1][3]
        index_dy = points[i][4] - points[i - 1][4]

        # 手腕两帧之间的距离
        wrist_dist = math.sqrt(wrist_dx ** 2 + wrist_dy ** 2)
        wrist_path_len += wrist_dist

        # 绝对行程
        wrist_dx_len += abs(wrist_dx)
        index_dx_len += abs(index_dx)
        index_dy_len += abs(index_dy)

        # 统计 X 轴变向次数（用于区分“来回挥手”和“单向滑动”）
        if abs(wrist_dx) > wrist_dir_threshold:
            if wrist_last_dx * wrist_dx < 0:
                wrist_x_direction_changes += 1
            wrist_last_dx = wrist_dx

    # ==========================================
    # A. 挥手 (Wave) 判定逻辑 - 能量/行程对比法
    # ==========================================
    # 可以保留打印做调试
    # 1) 基础条件：X 轴有往复变向且总路径够长
    if wrist_x_direction_changes >= WAVE_COUNT_THRESHOLD and wrist_path_len > WAVE_MIN_DX_LEN:
        # 2) 运动总量对比：X 轴主导
        is_horizontal_dominant = index_dx_len > (index_dy_len * 1.2)
        # 3) 形状为“扁平”更像水平挥手
        is_flat_shape = x_spread > y_spread

        if is_horizontal_dominant and is_flat_shape:
            # 4) 回归原点检查：净位移远小于总行程，说明是在原地摇晃而不是滑动
            if abs(total_wrist_dx) < (wrist_dx_len * 0.6):
                hist.clear()
                return True, "Waving"
    # points: [(t, wrist_x, wrist_y, index_x, index_y, span), ...]
    t_start = points[0][0]
    t_end = points[-1][0]
    dt = t_end - t_start
    if dt <= 0:
        return False, "None"

    avg_speed = wrist_path_len / dt  # 单位：归一化坐标 / 秒
    print(avg_speed)
    # 你可以在 __init__ 里加一条：
    # self.swipe_speed_threshold = 1.0  # 需要你自己调，越大越“需要快”
    if avg_speed < 0.35:#self.swipe_speed_threshold
        # 速度太慢，不算 Swipe
        return False, "None"
    # ==========================================
    # B. 移动 (Swipe) 判定逻辑
    # ==========================================
    if wrist_path_len > SWIPE_THRESHOLD:
        # 横向为主
        if abs(total_wrist_dx) > abs(total_wrist_dy):
            # 净位移足够直线（占比 >= 60%）
            if abs(total_wrist_dx) > (wrist_path_len * 0.6):
                hist.clear()
                if total_wrist_dx > 0:
                    return True, "Swipe Right"
                else:
                    return True, "Swipe Left"
        else:
            # 纵向为主
            if abs(total_wrist_dy) > (wrist_path_len * 0.6):
                hist.clear()
                if total_wrist_dy > 0:
                    return True, "Swipe Down"
                else:
                    return True, "Swipe Up"

    return False, "None"