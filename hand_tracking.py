import cv2
import mediapipe as mp


class HandTracker:
    def __init__(self, max_num_hands=1, det_conf=0.5, track_conf=0.5):
        self.mp_hands = mp.solutions.hands
        self.hands = self.mp_hands.Hands(static_image_mode=False, max_num_hands=max_num_hands, min_detection_confidence=det_conf, min_tracking_confidence=track_conf)
        self.prev_px = None
        self.prev_py = None

    def process(self, frame_bgr, dt):
        h, w = frame_bgr.shape[:2]
        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        res = self.hands.process(frame_rgb)
        if not res.multi_hand_landmarks:
            self.prev_px = None
            self.prev_py = None
            return False, 0.0, (0, 0), (0.0, 0.0)
        hand = res.multi_hand_landmarks[0]
        lm = hand.landmark
        ix = lm[self.mp_hands.HandLandmark.INDEX_FINGER_TIP].x
        iy = lm[self.mp_hands.HandLandmark.INDEX_FINGER_TIP].y
        tx = lm[self.mp_hands.HandLandmark.THUMB_TIP].x
        ty = lm[self.mp_hands.HandLandmark.THUMB_TIP].y
        d = ((ix - tx) ** 2 + (iy - ty) ** 2) ** 0.5
        pinch = 1.0 - d / 0.2
        if pinch < 0.0:
            pinch = 0.0
        if pinch > 1.0:
            pinch = 1.0
        px = int(ix * w)
        py = int(iy * h)
        if self.prev_px is None:
            vx = 0.0
            vy = 0.0
        else:
            t = dt if dt > 1e-6 else 1e-6
            vx = (px - self.prev_px) / t
            vy = (py - self.prev_py) / t
        self.prev_px = px
        self.prev_py = py
        return True, pinch, (px, py), (vx, vy)
