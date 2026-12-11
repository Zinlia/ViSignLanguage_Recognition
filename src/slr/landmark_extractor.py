"""Trích landmark Hand + Pose + Face từ một frame bằng MediaPipe Tasks API.

Quy ước: frame đưa vào đã được lật gương (selfie view), nên nhãn
'Left'/'Right' của MediaPipe đúng với tay thật của người dùng.
"""
from dataclasses import dataclass, field

import mediapipe as mp
import numpy as np
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

from .config import FEATURE_DIM, MODEL_DIR, N_BLEND


@dataclass
class FrameResult:
    pose: list = field(default_factory=list)          # 33 landmark hoặc []
    left_hand: list = field(default_factory=list)     # 21 landmark hoặc []
    right_hand: list = field(default_factory=list)    # 21 landmark hoặc []
    face: list = field(default_factory=list)          # 478 landmark hoặc []
    blendshapes: np.ndarray = field(default_factory=lambda: np.zeros(N_BLEND, np.float32))


def _lm_to_array(landmarks, n_points: int) -> np.ndarray:
    """Danh sách landmark -> mảng phẳng (n_points*3). Thiếu thì trả về 0."""
    if not landmarks:
        return np.zeros(n_points * 3, dtype=np.float32)
    return np.array([[p.x, p.y, p.z] for p in landmarks], dtype=np.float32).flatten()


class LandmarkExtractor:
    def __init__(self, max_hands: int = 2, image_mode: bool = False):
        """image_mode=True: xử lý từng frame độc lập (dùng cho dataset video offline,
        tránh trạng thái tracking bị rò rỉ giữa các video)."""
        self.image_mode = image_mode
        base = lambda name: mp_python.BaseOptions(model_asset_path=str(MODEL_DIR / name))
        mode = vision.RunningMode.IMAGE if image_mode else vision.RunningMode.VIDEO

        self.hand = vision.HandLandmarker.create_from_options(
            vision.HandLandmarkerOptions(
                base_options=base("hand_landmarker.task"),
                running_mode=mode,
                num_hands=max_hands,
                min_hand_detection_confidence=0.5,
                min_tracking_confidence=0.5,
            )
        )
        self.pose = vision.PoseLandmarker.create_from_options(
            vision.PoseLandmarkerOptions(
                base_options=base("pose_landmarker_full.task"),
                running_mode=mode,
            )
        )
        self.face = vision.FaceLandmarker.create_from_options(
            vision.FaceLandmarkerOptions(
                base_options=base("face_landmarker.task"),
                running_mode=mode,
                output_face_blendshapes=True,
                num_faces=1,
            )
        )

    def process(self, frame_bgr: np.ndarray, timestamp_ms: int = 0) -> FrameResult:
        """frame_bgr: ảnh OpenCV đã lật gương. timestamp_ms phải tăng dần."""
        rgb = frame_bgr[:, :, ::-1].copy()
        mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

        if self.image_mode:
            hand_res = self.hand.detect(mp_img)
            pose_res = self.pose.detect(mp_img)
            face_res = self.face.detect(mp_img)
        else:
            hand_res = self.hand.detect_for_video(mp_img, timestamp_ms)
            pose_res = self.pose.detect_for_video(mp_img, timestamp_ms)
            face_res = self.face.detect_for_video(mp_img, timestamp_ms)

        out = FrameResult()
        for lms, handed in zip(hand_res.hand_landmarks, hand_res.handedness):
            label = handed[0].category_name  # "Left" / "Right"
            if label == "Left":
                out.left_hand = lms
            else:
                out.right_hand = lms
        if pose_res.pose_landmarks:
            out.pose = pose_res.pose_landmarks[0]
        if face_res.face_landmarks:
            out.face = face_res.face_landmarks[0]
        if face_res.face_blendshapes:
            out.blendshapes = np.array(
                [c.score for c in face_res.face_blendshapes[0]], dtype=np.float32
            )[:N_BLEND]
        return out

    @staticmethod
    def to_feature_vector(r: FrameResult) -> np.ndarray:
        """Ghép thành vector (FEATURE_DIM,) = pose + left + right + blendshapes."""
        vec = np.concatenate([
            _lm_to_array(r.pose, 33),
            _lm_to_array(r.left_hand, 21),
            _lm_to_array(r.right_hand, 21),
            r.blendshapes,
        ])
        assert vec.shape[0] == FEATURE_DIM
        return vec

    def close(self):
        self.hand.close()
        self.pose.close()
        self.face.close()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()
