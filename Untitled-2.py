import cv2
import mediapipe as mp
import numpy as np

# 初始化 MediaPipe Face Mesh (468 個特徵點，能更精準地抓取臉部角度)
mp_drawing = mp.solutions.drawing_utils
mp_drawing_styles = mp.solutions.drawing_styles
mp_face_mesh = mp.solutions.face_mesh
face_mesh = mp_face_mesh.FaceMesh(
    static_image_mode=False,
    max_num_faces=1,
    refine_landmarks=True,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

# 打開攝像頭
cap = cv2.VideoCapture(0)

while cap.isOpened():
    success, frame = cap.read()
    if not success:
        break

    # 轉換 BGR 到 RGB 以供 MediaPipe 使用
    image_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = face_mesh.process(image_rgb)

    h, w, _ = frame.shape

    if results.multi_face_landmarks:
        for face_landmarks in results.multi_face_landmarks:
            # 定義繪圖輔助函式，使用 cv2.line 串接指定索引
            def draw_path(indices, color, thickness, closed=True):
                points = []
                for idx in indices:
                    lm = face_landmarks.landmark[idx]
                    points.append((int(lm.x * w), int(lm.y * h)))
                
                for i in range(len(points) - 1):
                    cv2.line(frame, points[i], points[i+1], color, thickness)
                if closed:
                    cv2.line(frame, points[-1], points[0], color, thickness)

            # 1. 嘴唇外圍串接 (編號 409, 270... 291)，紅色，粗細 15
            lips_outer = [409, 270, 269, 267, 0, 37, 39, 40, 185, 61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291]
            draw_path(lips_outer, (0, 0, 255), 15)

            # 2. 嘴唇內圍串接 (編號 76, 77... 184)，紅色，粗細 15
            lips_inner = [76, 77, 90, 180, 85, 16, 315, 404, 320, 307, 306, 408, 304, 303, 302, 11, 72, 73, 74, 184]
            draw_path(lips_inner, (0, 0, 255), 15)

            # 3. 右眼外圈 (編號 247 為首的獨立圈)，紅色
            # 定義右眼外圍迴圈索引 (MediaPipe 標準右眼外圈)
            eye_right_outer = [247, 30, 29, 28, 27, 26, 25, 110, 24, 23, 22, 21, 20, 109, 67, 103]
            draw_path(eye_right_outer, (0, 0, 255), 5)

            # 4. 右眼內圈 (編號 246 為首的獨立圈)，紅色
            # 定義右眼主輪廓迴圈索引 (MediaPipe 標準右眼內圈)
            eye_right_inner = [33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246]
            draw_path(eye_right_inner, (0, 0, 255), 5)

    cv2.imshow('Face Skeleton & Feature Tracking', frame)

    if cv2.waitKey(5) & 0xFF == 27: # 按下 ESC 退出
        break

cap.release()
cv2.destroyAllWindows()
