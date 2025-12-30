import os
import cv2
import time
from gestureManager import GestureManager


def main():
    # 路径处理
    # current_dir = os.path.dirname(os.path.abspath(__file__))
    # video_path = os.path.join(current_dir, 'img', 'vid1.mp4')
    # print(video_path)
    
    # 初始化管理器 (所有的逻辑都在这里面了)
    manager = GestureManager(complexity=1)
    cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)  # Windows 建议用 CAP_DSHOW 更稳定
    if not cap.isOpened():
        raise RuntimeError("无法打开摄像头：请尝试把 VideoCapture(0) 改成 1 或 2，或检查权限/占用")

    # 可选：设置分辨率（不保证一定生效）
    # cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    # cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    
    # cap = cv2.VideoCapture(video_path)
    
    # 简单的FPS计算
    
    pTime = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            continue
            
        # 缩放画面 (优化性能)
        h, w, c = frame.shape
        if w > 960:
            frame = cv2.resize(frame, (480, int(h * 480/w)))

        # ==========================================
        # 核心调用：只需要这一行
        # frame 是画好骨架的图，gesture 是结果字符串
        # ==========================================
        frame, gesture_name = manager.process(frame)
        
        # 显示结果 UI
        cv2.rectangle(frame, (0, 0), (frame.shape[1], 80), (0, 0, 0), -1)
        
        # 显示 FPS
        cTime = time.time()
        fps = 1 / (cTime - pTime) if (cTime - pTime) > 0 else 0
        pTime = cTime
        cv2.putText(frame, f"FPS: {int(fps)}", (20, 20), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 0), 2)

        # 显示手势名称
        color = (0, 255, 0) if gesture_name not in ["None", "Unknown"] else (200, 200, 200)
        cv2.putText(frame, f"Result: {gesture_name}", (10, 70), 
                    cv2.FONT_HERSHEY_SIMPLEX, 1, color, 3)


        cv2.imshow('Robust Gesture System', frame)
        
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == '__main__':
    main()