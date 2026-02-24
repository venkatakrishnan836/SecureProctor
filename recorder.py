"""
Session Recorder — Continuous side-by-side video (screen | webcam) with
periodic snapshots and violation-specific evidence capture.
"""

import os
import threading
import time
from datetime import datetime
import cv2
import mss
import numpy as np


class SessionRecorder:
    """
    Records the entire exam session as a single side-by-side MP4
    (screen on left, webcam on right) and saves:
      • periodic high-quality snapshots (webcam + screen)
      • violation-specific evidence composites on demand
    """

    VIDEO_FPS = 3
    VIDEO_HEIGHT = 540
    SNAPSHOT_INTERVAL = 15       # seconds between auto-saved snapshots

    def __init__(self, data_dir):
        self.data_dir = data_dir
        self.webcam_dir = os.path.join(data_dir, "webcam")
        self.screen_dir = os.path.join(data_dir, "screen")
        self.evidence_dir = os.path.join(data_dir, "evidence")
        self.video_path = os.path.join(data_dir, "session_recording.mp4")

        for d in (self.webcam_dir, self.screen_dir, self.evidence_dir):
            os.makedirs(d, exist_ok=True)

        self.running = False
        self.thread = None
        self.cap = None
        self.writer = None

        self._latest_webcam = None
        self._latest_screen = None
        self._lock = threading.Lock()

    # ---------------------------------------------------------------- internal

    def _init_webcam(self):
        self.cap = cv2.VideoCapture(0)
        if not self.cap.isOpened():
            print("⚠️  Webcam not available")
            return False

        # Request 720p
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        # Warmup — let auto-exposure settle
        for _ in range(20):
            self.cap.read()
        return True

    def _grab_screen(self, sct):
        shot = sct.grab(sct.monitors[1])
        return cv2.cvtColor(np.array(shot), cv2.COLOR_BGRA2BGR)

    def _recording_loop(self):
        if not self._init_webcam():
            return

        # Small delay so kiosk browser appears in first screen capture
        time.sleep(4)

        with mss.mss() as sct:
            mon = sct.monitors[1]
            sw, sh = mon["width"], mon["height"]

            h = self.VIDEO_HEIGHT
            screen_w = int(sw * h / sh)

            cam_w_raw = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            cam_h_raw = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            webcam_w = int(cam_w_raw * h / max(cam_h_raw, 1))

            total_w = screen_w + webcam_w

            # Try codecs in order of browser compatibility
            writer = None
            for codec, ext in [("X264", ".mp4"), ("XVID", ".avi"), ("MJPG", ".avi")]:
                self.video_path = os.path.join(self.data_dir, f"session_recording{ext}")
                fourcc = cv2.VideoWriter_fourcc(*codec)
                writer = cv2.VideoWriter(
                    self.video_path, fourcc, self.VIDEO_FPS, (total_w, h)
                )
                if writer.isOpened():
                    print(f"🎬 Recording ({codec}) → {self.video_path}  ({total_w}×{h} @ {self.VIDEO_FPS}fps)")
                    break
                writer.release()
                writer = None

            if writer is None:
                print("⚠️  No working video codec found — recording disabled")
                return
            self.writer = writer

            last_snap_w = 0
            last_snap_s = 0
            interval = 1.0 / self.VIDEO_FPS

            while self.running:
                t0 = time.time()

                # ---- Webcam ----
                ret, webcam = self.cap.read()
                if not ret:
                    time.sleep(0.03)
                    continue

                # ---- Screen ----
                screen = self._grab_screen(sct)

                with self._lock:
                    self._latest_webcam = webcam.copy()
                    self._latest_screen = screen.copy()

                # ---- Compose side-by-side ----
                screen_r = cv2.resize(screen, (screen_w, h))
                webcam_r = cv2.resize(webcam, (webcam_w, h))
                combined = np.hstack([screen_r, webcam_r])

                # Timestamp overlay
                ts = datetime.now().strftime("%Y-%m-%d  %H:%M:%S")
                cv2.putText(combined, ts, (12, h - 14),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                            (255, 255, 255), 1, cv2.LINE_AA)

                # Label panels
                cv2.putText(combined, "SCREEN", (12, 24),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                            (100, 200, 100), 1, cv2.LINE_AA)
                cv2.putText(combined, "WEBCAM", (screen_w + 12, 24),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                            (100, 200, 100), 1, cv2.LINE_AA)

                # Divider
                cv2.line(combined, (screen_w, 0), (screen_w, h),
                         (60, 60, 60), 2)

                self.writer.write(combined)

                # ---- Periodic snapshots ----
                now = time.time()
                if now - last_snap_w >= self.SNAPSHOT_INTERVAL:
                    name = datetime.now().strftime("webcam_%Y%m%d_%H%M%S.jpg")
                    cv2.imwrite(os.path.join(self.webcam_dir, name), webcam,
                                [cv2.IMWRITE_JPEG_QUALITY, 92])
                    last_snap_w = now

                if now - last_snap_s >= self.SNAPSHOT_INTERVAL:
                    name = datetime.now().strftime("screen_%Y%m%d_%H%M%S.png")
                    cv2.imwrite(os.path.join(self.screen_dir, name), screen)
                    last_snap_s = now

                # Pace to target FPS
                elapsed = time.time() - t0
                remain = interval - elapsed
                if remain > 0:
                    time.sleep(remain)

        # Cleanup
        if self.cap:
            self.cap.release()
        if self.writer:
            self.writer.release()
            print(f"🎬 Recording saved: {self.video_path}")

    # ---------------------------------------------------------------- public

    def get_latest_webcam(self):
        """Most recent webcam frame (BGR) for AI processing."""
        with self._lock:
            return self._latest_webcam.copy() if self._latest_webcam is not None else None

    def get_latest_screen(self):
        """Most recent screen frame (BGR)."""
        with self._lock:
            return self._latest_screen.copy() if self._latest_screen is not None else None

    def save_violation_evidence(self, v_type):
        """
        Capture the current webcam + screen as violation evidence.
        Returns path relative to data_dir, or None.
        """
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"{v_type}_{ts}.jpg"
        path = os.path.join(self.evidence_dir, filename)

        with self._lock:
            webcam = self._latest_webcam.copy() if self._latest_webcam is not None else None
            screen = self._latest_screen.copy() if self._latest_screen is not None else None

        # If no frames yet (e.g. violation fires before recorder warms up),
        # wait briefly and retry
        if webcam is None and screen is None:
            for _ in range(3):
                time.sleep(2)
                with self._lock:
                    webcam = self._latest_webcam.copy() if self._latest_webcam is not None else None
                    screen = self._latest_screen.copy() if self._latest_screen is not None else None
                if webcam is not None or screen is not None:
                    break

        if webcam is None and screen is None:
            return None

        # Compose evidence: screen (left) + webcam (right) at 360p
        h = 360
        parts = []
        if screen is not None:
            sh_, sw_ = screen.shape[:2]
            parts.append(cv2.resize(screen, (int(sw_ * h / sh_), h)))
        if webcam is not None:
            wh_, ww_ = webcam.shape[:2]
            parts.append(cv2.resize(webcam, (int(ww_ * h / wh_), h)))

        evidence = np.hstack(parts) if len(parts) > 1 else parts[0]

        # Red violation label
        label = f"{v_type}  {ts}"
        cv2.putText(evidence, label, (10, h - 12),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                    (0, 0, 255), 2, cv2.LINE_AA)
        cv2.imwrite(path, evidence, [cv2.IMWRITE_JPEG_QUALITY, 90])
        return os.path.join("evidence", filename)

    def start(self):
        self.running = True
        self.thread = threading.Thread(target=self._recording_loop, daemon=True)
        self.thread.start()

    def stop(self):
        self.running = False
        if self.thread:
            self.thread.join(timeout=8)
