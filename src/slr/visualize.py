"""Vẽ landmark lên frame bằng OpenCV thuần (không phụ thuộc drawing_utils)."""
import cv2

HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12), (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20), (0, 17),
]
# Phần thân trên: vai, khuỷu, cổ tay
POSE_UPPER = [(11, 12), (11, 13), (13, 15), (12, 14), (14, 16)]


def _draw(frame, landmarks, connections, color, radius=3):
    if not landmarks:
        return
    h, w = frame.shape[:2]
    pts = [(int(p.x * w), int(p.y * h)) for p in landmarks]
    for a, b in connections:
        if a < len(pts) and b < len(pts):
            cv2.line(frame, pts[a], pts[b], color, 2)
    for p in pts:
        cv2.circle(frame, p, radius, color, -1)


def draw_result(frame, r):
    _draw(frame, r.pose, POSE_UPPER, (255, 200, 0))
    _draw(frame, r.left_hand, HAND_CONNECTIONS, (0, 255, 0))
    _draw(frame, r.right_hand, HAND_CONNECTIONS, (0, 128, 255))
    if r.face:  # chỉ chấm điểm nhỏ cho mặt
        h, w = frame.shape[:2]
        for p in r.face[::6]:
            cv2.circle(frame, (int(p.x * w), int(p.y * h)), 1, (200, 200, 200), -1)
    return frame
