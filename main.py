import argparse
import time
import numpy as np
import cv2
from fluid_sim import StableFluid
from hand_tracking import HandTracker


def draw_cube(img, x, y, w, h, color=(255, 255, 255)):
    o = int(w * 0.12)
    p1f = (x, y)
    p2f = (x + w, y)
    p3f = (x + w, y + h)
    p4f = (x, y + h)
    p1b = (x - o, y - o)
    p2b = (x + w - o, y - o)
    p3b = (x + w - o, y + h - o)
    p4b = (x - o, y + h - o)
    cv2.rectangle(img, p1f, p3f, color, 1, cv2.LINE_AA)
    cv2.rectangle(img, p1b, p3b, color, 1, cv2.LINE_AA)
    cv2.line(img, p1f, p1b, color, 1, cv2.LINE_AA)
    cv2.line(img, p2f, p2b, color, 1, cv2.LINE_AA)
    cv2.line(img, p3f, p3b, color, 1, cv2.LINE_AA)
    cv2.line(img, p4f, p4b, color, 1, cv2.LINE_AA)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--mouse", action="store_true")
    args = ap.parse_args()
    cap = cv2.VideoCapture(args.camera, cv2.CAP_DSHOW)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    mouse_mode = args.mouse or not cap.isOpened()
    if not mouse_mode:
        tracker = HandTracker()
    else:
        tracker = None
        cv2.namedWindow("Fluid Particle Demo", cv2.WINDOW_NORMAL)
        win_w, win_h = 1280, 720
        mx, my = win_w // 2, win_h // 2
        prev_mx, prev_my = mx, my
        mdown = False
        emit_strength = 0.7
        def on_mouse(event, x, y, flags, param):
            nonlocal mx, my, mdown
            mx, my = x, y
            if event == cv2.EVENT_LBUTTONDOWN:
                mdown = True
            elif event == cv2.EVENT_LBUTTONUP:
                mdown = False
        cv2.setMouseCallback("Fluid Particle Demo", on_mouse)
    N = 128
    sim = StableFluid(N=N, diff=2e-5, visc=2e-5, dt=0.12, iters=20)
    t_prev = time.perf_counter()
    fps = 0.0
    while True:
        if not mouse_mode:
            ok, frame = cap.read()
            if not ok:
                break
            frame = cv2.flip(frame, 1)
        else:
            ok = True
            frame = np.zeros((win_h, win_w, 3), dtype=np.uint8)
        t_now = time.perf_counter()
        dt = t_now - t_prev
        t_prev = t_now
        h, w = frame.shape[:2]
        if not mouse_mode:
            detected, pinch, (px, py), (vx, vy) = tracker.process(frame, dt)
        else:
            detected = True
            px, py = mx, my
            t = dt if dt > 1e-6 else 1e-6
            vx = (mx - prev_mx) / t
            vy = (my - prev_my) / t
            prev_mx, prev_my = mx, my
            pinch = emit_strength if mdown else 0.0
        if detected:
            gx = int((px / max(w, 1)) * N) + 1
            gy = int((py / max(h, 1)) * N) + 1
            if gx < 1:
                gx = 1
            if gx > N:
                gx = N
            if gy < 1:
                gy = 1
            if gy > N:
                gy = N
            dens_amt = 40.0 * pinch * dt
            sim.add_density(gx, gy, dens_amt, radius=2)
            su = (vx / max(w, 1)) * 8.0
            sv = (vy / max(h, 1)) * 8.0
            sim.add_velocity(gx, gy, su, sv, radius=1)
        sim.step()
        dens = sim.density_view()
        m = float(dens.max())
        if m > 0.0:
            norm = np.clip(dens / m, 0.0, 1.0)
        else:
            norm = dens
        img = (norm * 255.0).astype(np.uint8)
        img = cv2.resize(img, (h, h), interpolation=cv2.INTER_CUBIC)
        img_color = cv2.applyColorMap(img, cv2.COLORMAP_INFERNO)
        overlay = frame.copy()
        ox = (w - h) // 2 if w >= h else 0
        oy = 0 if w >= h else (h - w) // 2
        if w >= h:
            roi = overlay[0:h, ox:ox + h]
        else:
            img_color = cv2.resize(img_color, (w, w), interpolation=cv2.INTER_CUBIC)
            roi = overlay[oy:oy + w, 0:w]
        alpha = 0.45
        beta = 1.0 - alpha
        blended = cv2.addWeighted(img_color, alpha, roi, beta, 0.0)
        if w >= h:
            overlay[0:h, ox:ox + h] = blended
            draw_cube(overlay, ox, 0, h, h, (200, 220, 255))
        else:
            overlay[oy:oy + w, 0:w] = blended
            draw_cube(overlay, 0, oy, w, w, (200, 220, 255))
        if detected:
            cv2.circle(overlay, (px, py), 6, (255, 255, 255), -1, cv2.LINE_AA)
        fps = 0.9 * fps + 0.1 * (1.0 / dt if dt > 1e-6 else 0.0)
        cv2.putText(overlay, "Stable Fluids", (20, 36), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (230, 230, 255), 2, cv2.LINE_AA)
        cv2.putText(overlay, f"FPS {fps:5.1f}", (20, 72), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (230, 230, 255), 2, cv2.LINE_AA)
        if not mouse_mode:
            info = "Pinch to emit, move to stir"
        else:
            info = "Hold LMB to emit, move to stir, [ ] to adjust"
        cv2.putText(overlay, info, (20, 104), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (230, 230, 255), 2, cv2.LINE_AA)
        cv2.imshow("Fluid Particle Demo", overlay)
        k = cv2.waitKey(1) & 0xFF
        if mouse_mode:
            if k == ord(']'):
                emit_strength = min(1.0, emit_strength + 0.05)
            if k == ord('['):
                emit_strength = max(0.0, emit_strength - 0.05)
        if k == 27 or k == ord("q"):
            break
    if cap is not None:
        cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
