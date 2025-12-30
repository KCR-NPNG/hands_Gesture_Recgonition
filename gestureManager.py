import cv2
import mediapipe as mp
import time
import math
from collections import deque

from interactDetection import interaction
from staticGesture import classify_hand_gesture
from dynamicGesture import detect_dynamic_gesture
from clapDetection import clap_candidate


class GestureManager:
    def __init__(self, complexity=1, static_mode=False, max_hands=2, history_window_sec=1.0):
        self.mp_hands = mp.solutions.hands
        self.mp_drawing = mp.solutions.drawing_utils
        self.mp_drawing_styles = mp.solutions.drawing_styles

        self.hands = self.mp_hands.Hands(
            static_image_mode=static_mode,
            max_num_hands=max_hands,
            model_complexity=complexity,
            min_detection_confidence=0.3,
            min_tracking_confidence=0.3
        )

        self.history_window_sec = float(history_window_sec)
        self.point_histories = {"Left": deque(), "Right": deque()}

        # 动态结果保持（你原来的）
        self.last_dynamic_gesture = {"Left": "None", "Right": "None"}
        self.last_dynamic_gesture_time = {"Left": 0.0, "Right": 0.0}

        # 动态结果显示保留时间（秒）
        self.display_retention_time = 1.5

        # ✅ Clap 单独显示时间窗（秒）——建议 0.4~1.2 自己调
        self.clap_retention_time = 0.8

        self.current_dynamic_bar_time = 0.0

    def _prune_history(self, hand_label, now_t):
        hist = self.point_histories[hand_label]
        cutoff = now_t - self.history_window_sec
        while hist and hist[0][0] < cutoff:
            hist.popleft()

    def update_point_history(self, hand_label, landmark_list, frame_w, frame_h, t=None):
        if t is None:
            t = time.time()

        index_tip = landmark_list.landmark[self.mp_hands.HandLandmark.INDEX_FINGER_TIP]
        wrist = landmark_list.landmark[self.mp_hands.HandLandmark.WRIST]

        hand_span = math.sqrt((index_tip.x - wrist.x) ** 2 + (index_tip.y - wrist.y) ** 2)
        self.point_histories[hand_label].append((t, wrist.x, wrist.y, index_tip.x, index_tip.y, hand_span))
        self._prune_history(hand_label, t)

    # =========================
    # Clap retention helpers
    # =========================
    def _set_clap(self, now_t: float, name="Clap"):
        # Clap 是“全局事件”：两只手都置为 Clap
        for hl in ("Left", "Right"):
            self.last_dynamic_gesture[hl] = name
            self.last_dynamic_gesture_time[hl] = now_t

    def _is_clap_active(self, now_t: float) -> bool:
        # 只要任意一只手的 last_dynamic 还是 Clap 且在时间窗内，就认为 Clap 正在显示
        for hl in ("Left", "Right"):
            if self.last_dynamic_gesture[hl] == "Clap":
                if (now_t - self.last_dynamic_gesture_time[hl]) < self.clap_retention_time:
                    return True
        return False

    def process(self, frame):
        """
        一帧处理逻辑：
        0) 更新两只手历史（clap 需要）
        1) Clap：命中 -> 写入动态保持，并直接返回 "Clap"
           Clap 保持窗内 -> 强制返回 "Clap"（不再跑交互/单手，避免跳变）
        2) 非 Clap：再走交互/单手动态/静态
        """
        h, w, c = frame.shape

        # 0. MediaPipe 检测
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        frame_rgb.flags.writeable = False
        results = self.hands.process(frame_rgb)
        frame_rgb.flags.writeable = True

        current_time = time.time()

        # 没有手：如果 Clap 仍在显示窗内，也继续显示 Clap（防止一两帧丢手导致跳变）
        if not results.multi_hand_landmarks:
            if self._is_clap_active(current_time):
                return frame, "Clap"
            return frame, "None"

        # 1) 先更新两只手历史（放最前面）
        for hand_landmarks, handedness in zip(results.multi_hand_landmarks, results.multi_handedness):
            hand_label = handedness.classification[0].label  # "Left"/"Right"
            self.update_point_history(hand_label, hand_landmarks, w, h, current_time)

        # 2) 先画骨架（可选，但一般你都要画）
        for hand_landmarks in results.multi_hand_landmarks:
            self.mp_drawing.draw_landmarks(
                frame,
                hand_landmarks,
                self.mp_hands.HAND_CONNECTIONS,
                self.mp_drawing_styles.get_default_hand_landmarks_style(),
                self.mp_drawing_styles.get_default_hand_connections_style()
            )

        # 3) Clap 显示窗内：强制只显示 Clap（避免跳到交互/单手）
        if self._is_clap_active(current_time):
            return frame, "Clap"

        # 4) 单独判 clap（每帧一次）
        clap_ret = clap_candidate(self.point_histories)

        # 兼容：clap_candidate 可能返回 bool 或 (ok, name)
        if isinstance(clap_ret, (tuple, list)):
            clap_ok = bool(clap_ret[0])
            clap_name = clap_ret[1] if len(clap_ret) > 1 else "Clap"
        else:
            clap_ok = bool(clap_ret)
            clap_name = "Clap"

        if clap_ok:
            # 写入 Clap 动态保持
            self._set_clap(current_time, clap_name)

            # 可选：清空历史，避免一拍多帧重复触发（不是优化核心，但更干净）
            self.point_histories["Left"].clear()
            self.point_histories["Right"].clear()

            return frame, "Clap"

        # 5) 再判断交互模式
        interaction_result = interaction(
            results.multi_hand_landmarks,
            results.multi_hand_world_landmarks
        )

        # ============================================
        # 5.1 非交互：单手动态/静态
        # ============================================
        if not interaction_result:
            gesture_texts = []
            dynamic_results = []
            active_times = []

            for hand_landmarks, handedness in zip(results.multi_hand_landmarks, results.multi_handedness):
                hand_label = handedness.classification[0].label
                short_label = "L" if hand_label == "Left" else "R"

                # 单手动态
                is_new_dynamic, dyn_gesture = detect_dynamic_gesture(self.point_histories, hand_label)
                if is_new_dynamic:
                    self.last_dynamic_gesture[hand_label] = dyn_gesture
                    self.last_dynamic_gesture_time[hand_label] = current_time
                    print(f"Dynamic Detected ({hand_label}): {dyn_gesture}")

                # 动态保持判断
                last_g = self.last_dynamic_gesture[hand_label]
                elapsed = current_time - self.last_dynamic_gesture_time[hand_label]
                is_dynamic_active = (last_g != "None") and (elapsed < self.display_retention_time)

                if is_dynamic_active:
                    dynamic_results.append(f"{short_label}: {last_g}")
                    active_times.append(self.last_dynamic_gesture_time[hand_label])
                else:
                    # 单手静态
                    gesture, index_tip = classify_hand_gesture(hand_landmarks, w, h, results.multi_handedness)
                    if gesture not in ["Error", "Unknown"]:
                        gesture_texts.append((short_label, gesture, index_tip))

            if dynamic_results:
                display_text = " | ".join(dynamic_results)
                self.current_dynamic_bar_time = max(active_times)
                return frame, display_text

            # 静态输出
            name_list = []
            for short_label, g, index_tip in gesture_texts:
                name_list.append(f"{short_label}: {g}")
                cv2.putText(
                    frame,
                    f"{short_label}: {g}",
                    (index_tip[0] + 10, index_tip[1] - 10),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1.0,
                    (0, 255, 0),
                    2,
                    cv2.LINE_AA
                )

            static_gesture_name = " | ".join(name_list) if name_list else "None"
            return frame, static_gesture_name

        # ============================================
        # 5.2 交互：双手静态组合
        # ============================================
        else:
            multi_static_gesture_name, draw_pt = classify_hand_gesture(
                results.multi_hand_landmarks, w, h, results.multi_handedness
            )

            cv2.putText(
                frame,
                multi_static_gesture_name,
                draw_pt,
                cv2.FONT_HERSHEY_SIMPLEX,
                1.2,
                (0, 0, 255),
                2,
                cv2.LINE_AA
            )
            return frame, multi_static_gesture_name
