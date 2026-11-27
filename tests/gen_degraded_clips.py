"""
Generates degraded versions of the real test video (footage/vtest.avi) to
exercise environmental robustness: rain, fog, low-light, shadow occlusion,
and sensor noise. Each clip has IDENTICAL underlying scene content/motion
to the clean baseline -- only pixel-level degradation differs. This lets
the robustness harness attribute any extra alerts under degradation to
the degradation itself, not to genuinely new threats (same people, same
movements, same frames).
"""
import cv2
import numpy as np

SRC = "footage/vtest.avi"
OUT_DIR = "footage/degraded"

import os
os.makedirs(OUT_DIR, exist_ok=True)

rng = np.random.default_rng(7)


def add_rain(frame, rng):
    h, w = frame.shape[:2]
    rain_layer = np.zeros((h, w), dtype=np.uint8)
    n_drops = 350
    for _ in range(n_drops):
        x = rng.integers(0, w)
        y = rng.integers(0, h)
        length = rng.integers(8, 18)
        cv2.line(rain_layer, (x, y), (x - 2, y + length), 200, 1)
    rain_bgr = cv2.cvtColor(rain_layer, cv2.COLOR_GRAY2BGR)
    out = cv2.addWeighted(frame, 0.8, rain_bgr, 0.5, 0)
    # slight desaturation/haze typical of rain
    out = cv2.convertScaleAbs(out, alpha=0.9, beta=-5)
    return out


def add_fog(frame):
    h, w = frame.shape[:2]
    fog_color = np.full_like(frame, 200)
    # denser fog with distance (top of frame = further away)
    alpha_grad = np.linspace(0.75, 0.35, h).reshape(h, 1, 1)
    out = (frame.astype(np.float32) * (1 - alpha_grad) + fog_color.astype(np.float32) * alpha_grad)
    return np.clip(out, 0, 255).astype(np.uint8)


def low_light(frame):
    out = cv2.convertScaleAbs(frame, alpha=0.22, beta=0)
    return out


def add_shadow(frame):
    h, w = frame.shape[:2]
    overlay = frame.copy()
    pts = np.array([[0, 0], [int(w * 0.4), 0], [int(w * 0.15), h], [0, h]], dtype=np.int32)
    cv2.fillPoly(overlay, [pts], (0, 0, 0))
    return cv2.addWeighted(frame, 0.35, overlay, 0.65, 0)


def add_noise(frame, rng):
    noise = rng.normal(0, 25, frame.shape).astype(np.int16)
    out = frame.astype(np.int16) + noise
    return np.clip(out, 0, 255).astype(np.uint8)


CONDITIONS = {
    "rain": lambda f: add_rain(f, rng),
    "fog": add_fog,
    "low_light": low_light,
    "shadow": add_shadow,
    "noise": lambda f: add_noise(f, rng),
}


def main():
    cap = cv2.VideoCapture(SRC)
    fps = cap.get(cv2.CAP_PROP_FPS) or 25
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    frames = []
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frames.append(frame)
    cap.release()
    print(f"source frames: {len(frames)} size: {w}x{h}")

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    for name, fn in CONDITIONS.items():
        out_path = f"{OUT_DIR}/{name}.mp4"
        writer = cv2.VideoWriter(out_path, fourcc, fps, (w, h))
        for f in frames:
            writer.write(fn(f))
        writer.release()
        print(f"wrote {out_path}")


if __name__ == "__main__":
    main()
