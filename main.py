"""
SecureProctor — AI-Powered Exam Proctoring Desktop App
Entry point. Ties together all components.

Usage:
    python main.py                              → Start Screen UI
    python main.py <exam_url> [admin_password]  → Direct launch (skip UI)

Exit:
    Press Ctrl+Shift+Q → Enter admin password → Exam ends + report generated

AI Pipeline (per tick — every 2 seconds):
    1. Face detection (BlazeFace) — count, presence
    2. Face verification (dlib 128-D) — identity match
    3. Gaze tracking (MediaPipe iris) — looking away
    4. Head pose estimation (solvePnP) — head turned
    5. Lip movement detection (MAR variance) — talking/whispering
    6. Blink anomaly detection (EAR statistics) — photo spoof / drowsiness
    7. Object detection (YOLO26n) — phone, book
    8. Hand tracking (MediaPipe hands) — near ear (hidden earphone)
    9. Liveness detection (multi-cue CV) — anti-spoofing [every 15s]
   10. Appearance tracking (color histogram) — person swap [every 30s]
   11. Behavioral analysis (state machine) — temporal patterns [every 30s]
"""

import sys
import os
import time
import threading
from datetime import datetime

from PyQt6.QtWidgets import QApplication
from PyQt6.QtCore import QTimer

from browser import KioskBrowser
from keyblocker import KeyBlocker
from monitor import ProcessMonitor
from recorder import SessionRecorder
from violations import ViolationDB
from trust_score import TrustScore

# AI modules
from ai.face_detect import FaceDetector
from ai.face_verify import FaceVerifier
from ai.gaze_tracker import GazeTracker
from ai.head_pose import HeadPoseEstimator
from ai.lip_movement import LipMovementDetector
from ai.blink_detector import BlinkDetector
from ai.object_detector import ObjectDetector
from ai.hand_tracker import HandTracker
from ai.liveness import LivenessDetector
from ai.appearance_tracker import AppearanceTracker
from ai.behavior_analyzer import BehaviorAnalyzer

# UI
from report.generator import ReportGenerator
from ui.start_screen import StartScreen


class SecureProctor:
    """
    Violation Rules:
    ─────────────────────────────────────────────────────────
    IMMEDIATE (1 detection = 1 violation + evidence capture):
      • OBJECT_DETECTED  — phone, book seen
      • MULTIPLE_FACES   — more than 1 person in frame
      • FACE_MISMATCH    — different person than reference
      • KEY_VIOLATION     — Alt+Tab, Win, Ctrl+Alt+Del pressed
      • BLINK_ANOMALY    — abnormal eye pattern (possible photo)
      • LIVENESS_FAIL    — anti-spoofing check failed
      • BEHAVIOR_ANOMALY — suspicious temporal pattern detected
      • APPEARANCE_CHANGE— clothing/appearance changed significantly
    ─────────────────────────────────────────────────────────
    DURATION-BASED (must persist N seconds before logging):
      • GAZE_AWAY        — looking away for 10+ seconds
      • NO_FACE          — face missing for 5+ seconds
      • HEAD_TURN        — head turned away for 8+ seconds
      • LIP_MOVEMENT     — sustained lip movement for 8+ seconds
      • HAND_NEAR_EAR    — hand near ear for 5+ seconds
    ─────────────────────────────────────────────────────────
    NOT violations (info only):
      • Background processes — logged to console, not DB
    ─────────────────────────────────────────────────────────
    """

    AI_TICK_INTERVAL = 2000   # milliseconds between AI checks

    def __init__(self, exam_url, password="proctor123", reference_frame=None):
        self.exam_url = exam_url
        self.password = password
        self.session_id = f"session_{int(datetime.now().timestamp())}"
        self.reference_frame = reference_frame  # from system check

        self.data_dir = os.path.join(
            os.path.dirname(os.path.abspath(__file__)),
            "sessions", self.session_id
        )
        os.makedirs(self.data_dir, exist_ok=True)

        # --- Core Components ---
        self.db = ViolationDB(os.path.join(self.data_dir, "violations.db"))
        self.key_blocker = KeyBlocker(self._on_key_violation)
        self.process_monitor = ProcessMonitor(self._on_process_info)
        self.recorder = SessionRecorder(self.data_dir)
        self.trust = TrustScore()

        # --- AI Components ---
        self.face_detector = FaceDetector()
        self.face_verifier = FaceVerifier()
        self.gaze_tracker = GazeTracker()
        self.head_pose = HeadPoseEstimator()
        self.lip_detector = LipMovementDetector()
        self.blink_detector = BlinkDetector()
        self.object_detector = ObjectDetector()
        self.hand_tracker = HandTracker()
        self.liveness = LivenessDetector()
        self.appearance = AppearanceTracker()
        self.behavior = BehaviorAnalyzer()

        # Report
        self.report_gen = ReportGenerator(self.data_dir)

        # Throttle: cooldown between same-type violations
        self._last_violation_time = {}
        self._violation_cooldown = 15

        # Duration tracking: when each condition first started
        self._condition_start = {}
        self._duration_thresholds = {
            "GAZE_AWAY":      10,
            "NO_FACE":         5,
            "HEAD_TURN":       8,
            "LIP_MOVEMENT":    8,
            "HAND_NEAR_EAR":   5,
        }

        # Pre-load reference face from system check
        if self.reference_frame is not None:
            success = self.face_verifier.set_reference(self.reference_frame)
            if success:
                print("✅ Reference face loaded from system check")

        # Track if blink detector has ever seen a blink (for liveness)
        self._blink_ever_seen = False

    # ──────────────────────────── Callbacks ────────────────────────────

    def _on_key_violation(self, key_name):
        """Immediate violation: blocked key press."""
        self._log_violation("KEY_VIOLATION", f"Pressed: {key_name}")

    def _on_process_info(self, process_name, violation_type):
        """Background process detected — INFO only, NOT a violation."""
        print(f"ℹ️  Process running: {process_name} ({violation_type})")

    # ──────────────────────────── Violation Logging ─────────────────────

    def _log_violation(self, v_type, message):
        """Log a violation with throttle, evidence capture, and trust penalty."""
        now = time.time()
        last = self._last_violation_time.get(v_type, 0)

        if now - last >= self._violation_cooldown:
            self._last_violation_time[v_type] = now

            # Capture evidence frame
            evidence = self.recorder.save_violation_evidence(v_type)

            self.db.add_violation(
                v_type, message, self.session_id,
                screenshot_path=evidence
            )

            # Trust score penalty
            self.trust.penalize(v_type, message)

            print(f"⚠️  VIOLATION [{v_type}]: {message}  (Trust: {self.trust.get_score()})")

    # ──────────────────────────── Duration Tracking ────────────────────

    def _check_duration(self, v_type, message):
        """Track duration-based conditions. Logs violation when threshold met."""
        now = time.time()
        threshold = self._duration_thresholds.get(v_type, 5)

        if v_type not in self._condition_start:
            self._condition_start[v_type] = now

        elapsed = now - self._condition_start[v_type]

        if elapsed >= threshold:
            self._condition_start[v_type] = now
            self._log_violation(v_type, f"{message} ({int(elapsed)}s)")
            return True
        return False

    def _reset_duration(self, v_type):
        """Clear the duration timer when condition stops."""
        if v_type in self._condition_start:
            del self._condition_start[v_type]

    # ──────────────────────────── AI Processing ────────────────────────

    def _process_frame(self, frame):
        """Run webcam frame through the full AI pipeline."""
        if frame is None:
            return

        active_violations = []

        # ── 1. Face count ──
        faces = self.face_detector.detect(frame)

        if len(faces) == 0:
            self._check_duration("NO_FACE", "Face not detected")
            active_violations.append("NO_FACE")
        else:
            self._reset_duration("NO_FACE")

        if len(faces) > 1:
            self._log_violation(
                "MULTIPLE_FACES",
                f"{len(faces)} people detected in frame"
            )
            active_violations.append("MULTIPLE_FACES")

        # ── 2. Face verification ──
        if len(faces) == 1:
            if not self.face_verifier.has_reference():
                success = self.face_verifier.set_reference(frame)
                if success:
                    print("✅ Reference face captured")
                    # Also set appearance reference
                    self.appearance.set_reference(frame, faces[0])
            else:
                match, confidence = self.face_verifier.verify(frame)
                if not match:
                    self._log_violation(
                        "FACE_MISMATCH",
                        f"Different person detected (confidence: {confidence}%)"
                    )
                    active_violations.append("FACE_MISMATCH")

        # ── 3. Gaze tracking + shared landmarks ──
        gaze = self.gaze_tracker.track(frame)
        landmarks = None
        fh, fw = frame.shape[:2]

        if gaze:
            landmarks = gaze.get("landmarks")
            fh, fw = gaze.get("frame_dims", (fh, fw))

            if gaze["direction"] != "center":
                self._check_duration("GAZE_AWAY", f"Looking {gaze['direction']}")
                active_violations.append("GAZE_AWAY")
            else:
                self._reset_duration("GAZE_AWAY")

        # ── 4. Head pose (reuses landmarks from gaze tracker) ──
        if landmarks:
            pose = self.head_pose.estimate(frame, landmarks)
            if pose and pose["direction"] != "center":
                self._check_duration(
                    "HEAD_TURN",
                    f"Head turned {pose['direction']} (yaw={pose['yaw']}°)"
                )
                active_violations.append("HEAD_TURN")
            else:
                self._reset_duration("HEAD_TURN")

        # ── 5. Lip movement (reuses landmarks) ──
        if landmarks:
            lip = self.lip_detector.analyze(landmarks, fh, fw)
            if lip and lip.get("talking"):
                self._check_duration(
                    "LIP_MOVEMENT",
                    f"Lip movement detected (MAR variance: {lip['variance']:.4f})"
                )
                active_violations.append("LIP_MOVEMENT")
            else:
                self._reset_duration("LIP_MOVEMENT")

        # ── 6. Blink anomaly (reuses landmarks) ──
        if landmarks:
            blink = self.blink_detector.analyze(landmarks, fh, fw)
            if blink:
                if blink.get("blink_seen"):
                    self._blink_ever_seen = True
                if blink.get("anomaly"):
                    self._log_violation("BLINK_ANOMALY", blink["anomaly"])
                    active_violations.append("BLINK_ANOMALY")

        # ── 7. Object detection ──
        objects = self.object_detector.detect(frame)
        for obj in objects:
            self._log_violation(
                "OBJECT_DETECTED",
                f"{obj['label']} detected ({obj['confidence']:.0%})"
            )
            active_violations.append("OBJECT_DETECTED")

        # ── 8. Hand tracking (uses face landmarks for ear position) ──
        hands = self.hand_tracker.detect(frame, face_landmarks=landmarks)
        for hand in hands:
            if hand.get("near_ear"):
                self._check_duration(
                    "HAND_NEAR_EAR",
                    f"Hand near {hand['ear_side']} ear"
                )
                active_violations.append("HAND_NEAR_EAR")
                break
        else:
            self._reset_duration("HAND_NEAR_EAR")

        # ── 9. Liveness check (runs every ~15s internally) ──
        if len(faces) >= 1:
            liveness = self.liveness.analyze(
                frame, faces[0], blink_ever_seen=self._blink_ever_seen
            )
            if not liveness["is_live"]:
                self._log_violation(
                    "LIVENESS_FAIL",
                    f"Possible spoofing (confidence: {liveness['confidence']:.2f})"
                )
                active_violations.append("LIVENESS_FAIL")

        # ── 10. Appearance consistency (runs every ~30s internally) ──
        if len(faces) == 1 and self.appearance.has_reference():
            appearance = self.appearance.check(frame, faces[0])
            if appearance and not appearance["consistent"]:
                self._log_violation(
                    "APPEARANCE_CHANGE",
                    f"Appearance changed (similarity: {appearance['similarity']:.2f})"
                )
                active_violations.append("APPEARANCE_CHANGE")

        # ── 11. Behavioral analysis (state machine) ──
        state = {
            "gaze": gaze["direction"] if gaze else None,
            "face_count": len(faces),
            "head_direction": None,
            "lip_movement": False,
            "objects": bool(objects),
            "hand_near_ear": any(h.get("near_ear") for h in hands),
            "active_violations": active_violations,
            "timestamp": time.time(),
        }
        self.behavior.record_state(state)
        anomalies = self.behavior.analyze()
        for anomaly_msg in anomalies:
            self._log_violation("BEHAVIOR_ANOMALY", anomaly_msg)

        # ── Trust score recovery tick ──
        self.trust.tick()

    def _ai_tick(self):
        """Called by QTimer to run AI on latest webcam frame."""
        frame = self.recorder.get_latest_webcam()
        if frame is not None:
            threading.Thread(
                target=self._process_frame, args=(frame,), daemon=True
            ).start()

    # ──────────────────────────── Lifecycle ─────────────────────────────

    def _cleanup(self):
        """Stop all components and generate report."""
        print("\n🛑 Shutting down...")

        self.key_blocker.stop()
        self.process_monitor.stop()
        self.recorder.stop()
        self.db.end_session(self.session_id)

        # Finalize trust score
        self.trust.finalize()

        # Generate report with trust timeline
        violations = self.db.get_violations(self.session_id)
        report_path = self.report_gen.generate(
            self.session_id, violations,
            trust_timeline=self.trust.get_timeline(),
            trust_score=self.trust.get_score(),
            session_duration=self.trust.get_session_duration(),
        )

        self.face_detector.close()
        self.gaze_tracker.close()
        self.hand_tracker.close()
        self.db.close()

        print(f"✅ Session ended. Report: {report_path}")
        os.startfile(report_path)

    def start(self):
        """Start the exam lockdown."""
        print(f"🛡️ SecureProctor starting...")
        print(f"   Session:  {self.session_id}")
        print(f"   Exam URL: {self.exam_url}")
        print(f"   Data dir: {self.data_dir}")
        print(f"   Unlock:   Ctrl+Shift+Q")
        print(f"   AI modules: 11 active")
        print()

        # Start session in DB
        self.db.start_session(self.session_id, self.exam_url)

        # Start background services
        self.key_blocker.start()
        self.process_monitor.start()
        self.recorder.start()

        # Kiosk browser
        self.browser = KioskBrowser(
            url=self.exam_url,
            password=self.password,
            on_close=self._cleanup
        )
        self.browser.show()

        # AI timer
        self.ai_timer = QTimer()
        self.ai_timer.timeout.connect(self._ai_tick)
        self.ai_timer.start(self.AI_TICK_INTERVAL)


def main():
    app = QApplication(sys.argv)

    if len(sys.argv) >= 2:
        url = sys.argv[1]
        password = sys.argv[2] if len(sys.argv) > 2 else "proctor123"
        proctor = SecureProctor(exam_url=url, password=password)
        proctor.start()
    else:
        screen = StartScreen()

        def on_start(url, password, reference_frame):
            screen.close()
            app._proctor = SecureProctor(
                exam_url=url, password=password,
                reference_frame=reference_frame
            )
            app._proctor.start()

        screen.start_requested.connect(on_start)
        screen.show()

    sys.exit(app.exec())


if __name__ == "__main__":
    main()
