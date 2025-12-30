import math
# =========================
# Clap thresholds (tune)
# =========================
CLAP_WINDOW_POINTS = 10
CLAP_CONTACT_THRESHOLD = 0.12        # 两手“掌心近似点”距离小于该值视为接触
CLAP_MIN_START_SEPARATION = 0.10     # 窗口开始距离至少这么大
CLAP_APPROACH_THRESHOLD = 0.08       # 距离下降幅度至少这么多
CLAP_MAX_TIME_TO_CONTACT = 0.25      # 接触必须足够快
CLAP_MIN_APPROACH_SPEED = 0.6        # approach/dt
CLAP_MIN_TRAVEL = 0.10               # 接触前两手运动总量下限
CLAP_REBOUND_THRESHOLD = 0.04        # 可选：接触后回弹


def _palm_point(p):
    # p: (t, wrist_x, wrist_y, index_x, index_y, span)
    # 用 wrist 与 index_tip 的中点近似掌心中心
    return ((p[1] + p[3]) * 0.5, (p[2] + p[4]) * 0.5)


def _dist2(a, b):
    dx = a[0] - b[0]
    dy = a[1] - b[1]
    return dx * dx + dy * dy


def _path_len(points, end_i):
    L = 0.0
    for i in range(1, end_i + 1):
        a = _palm_point(points[i - 1])
        b = _palm_point(points[i])
        L += math.sqrt(_dist2(a, b))
    return L


def detect_clap(point_histories):
    """
    Two-hand clap detection. Must be called ONCE per frame (in process), not per-hand loop.
    Returns (ok, "Clap").
    """
    if "Left" not in point_histories or "Right" not in point_histories:
        return False, "None"

    hl = point_histories["Left"]
    hr = point_histories["Right"]
    if len(hl) < 4 or len(hr) < 4:
        return False, "None"

    k = min(len(hl), len(hr), CLAP_WINDOW_POINTS)
    pl = list(hl)[-k:]
    pr = list(hr)[-k:]

    # 时间窗
    t_start = max(pl[0][0], pr[0][0])
    t_end = min(pl[-1][0], pr[-1][0])
    if t_end - t_start <= 0:
        return False, "None"

    # 计算每帧两手“掌心近似点”距离
    dists = []
    ts = []
    for a, b in zip(pl, pr):
        pa = _palm_point(a)
        pb = _palm_point(b)
        d = math.sqrt(_dist2(pa, pb))
        dists.append(d)
        ts.append(min(a[0], b[0]))

    dist_start = dists[0]
    dist_end = dists[-1]
    dist_min = min(dists)
    i_min = dists.index(dist_min)

    # 1) 初始要有间距
    if dist_start < CLAP_MIN_START_SEPARATION:
        return False, "None"

    # 2) 必须足够接近（拍到）
    if dist_min > CLAP_CONTACT_THRESHOLD:
        return False, "None"

    # 3) 明显靠近
    approach = dist_start - dist_min
    if approach < CLAP_APPROACH_THRESHOLD:
        return False, "None"

    # 4) 接触够快
    dt_to_contact = ts[i_min] - ts[0]
    if dt_to_contact <= 0 or dt_to_contact > CLAP_MAX_TIME_TO_CONTACT:
        return False, "None"
    approach_speed = approach / dt_to_contact
    if approach_speed < CLAP_MIN_APPROACH_SPEED:
        return False, "None"

    # 5) 接触前两手确实在动（防抖动误触）
    travel = _path_len(pl, i_min) + _path_len(pr, i_min)
    if travel < CLAP_MIN_TRAVEL:
        return False, "None"

    # 6) 回弹（可选加强）
    rebound = (dist_end - dist_min) > CLAP_REBOUND_THRESHOLD
    if not rebound:
        # 没回弹也可以算拍手（很多人会拍完停住），这里保持宽松
        pass

    return True, "Clap"


def clap_candidate(point_histories):
    """
    Clap 候选期：两手距离明显下降且已经比较接近 -> 本帧不要跑单手 wave/swipe，防止 wave 抢占。
    """
    if "Left" not in point_histories or "Right" not in point_histories:
        return False
    hl = point_histories["Left"]
    hr = point_histories["Right"]
    if len(hl) < 4 or len(hr) < 4:
        return False

    k = min(len(hl), len(hr), 6)
    pl = list(hl)[-k:]
    pr = list(hr)[-k:]

    p0l, p0r = _palm_point(pl[0]), _palm_point(pr[0])
    p1l, p1r = _palm_point(pl[-1]), _palm_point(pr[-1])

    d0 = math.sqrt(_dist2(p0l, p0r))
    d1 = math.sqrt(_dist2(p1l, p1r))

    approaching = (d0 - d1) > (CLAP_APPROACH_THRESHOLD * 0.5)
    near = d1 < (CLAP_CONTACT_THRESHOLD + 0.06)
    return approaching and near