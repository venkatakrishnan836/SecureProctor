"""
Behavioral Analyzer — Detects suspicious temporal patterns from sequences
of proctoring states.

This is a rule-based state machine, NOT a neural network (LSTM/GRU).
An LSTM would require labeled training data of cheating behaviors,
which we don't have. Instead, we detect specific sequences of events
that are statistically associated with cheating attempts.

Detected patterns:
1. Repeated look-away: gaze oscillating center↔away (checking notes repeatedly)
2. Face cycling: face disappearing and reappearing (person swapping)
3. Correlated events: object + gaze away (using hidden phone)
4. Escalating suspicion: multiple violation types in short window

Honest limitations:
- Rule-based = only catches known patterns, not novel cheating methods.
- Thresholds are empirically set, not learned from data.
- For production, an LSTM trained on labeled proctoring sessions would
  be superior, but requires a labeled dataset of cheating behaviors.
"""

import time
from collections import deque, Counter


class BehaviorAnalyzer:
    """
    Temporal pattern detector using state history and rule matching.
    Records per-tick states and periodically scans for suspicious sequences.
    """

    def __init__(self, history_size=150, analysis_interval=30):
        """
        Args:
            history_size: max ticks to keep (~5 min at 2s intervals)
            analysis_interval: seconds between pattern scans
        """
        self.state_history = deque(maxlen=history_size)
        self.analysis_interval = analysis_interval
        self.last_analysis_time = 0
        self.reported_patterns = set()  # avoid duplicate reports

    def record_state(self, state):
        """
        Record a snapshot of the current proctoring state.

        Args:
            state: dict with keys like:
                'gaze', 'face_count', 'head_direction', 'lip_movement',
                'objects', 'hand_near_ear', 'timestamp'
        """
        state["_time"] = time.time()
        self.state_history.append(state)

    def analyze(self):
        """
        Scan state history for suspicious patterns.
        Returns list of description strings for detected patterns.
        Only returns NEW patterns (not previously reported).
        """
        now = time.time()
        if now - self.last_analysis_time < self.analysis_interval:
            return []
        self.last_analysis_time = now

        if len(self.state_history) < 10:
            return []

        detected = []

        # Pattern 1: Repeated gaze oscillation
        p = self._check_gaze_oscillation()
        if p:
            detected.append(p)

        # Pattern 2: Face cycling (disappear/reappear)
        p = self._check_face_cycling()
        if p:
            detected.append(p)

        # Pattern 3: Object + gaze correlation
        p = self._check_object_gaze_correlation()
        if p:
            detected.append(p)

        # Pattern 4: Violation burst
        p = self._check_violation_burst()
        if p:
            detected.append(p)

        # Filter already-reported patterns
        new_patterns = []
        for p in detected:
            key = p[:40]  # use first 40 chars as dedup key
            if key not in self.reported_patterns:
                self.reported_patterns.add(key)
                new_patterns.append(p)

        return new_patterns

    def _recent(self, n=30):
        """Last n states."""
        return list(self.state_history)[-n:]

    def _check_gaze_oscillation(self):
        """Detect rapid center↔away switching (>6 times in 60s)."""
        states = self._recent(30)  # ~60 seconds
        transitions = 0
        prev_gaze = None
        for s in states:
            gaze = s.get("gaze")
            if gaze and prev_gaze:
                if (gaze == "center") != (prev_gaze == "center"):
                    transitions += 1
            prev_gaze = gaze

        if transitions >= 6:
            return f"Repeated gaze shifting detected ({transitions} transitions in 60s — possible reference checking)"
        return None

    def _check_face_cycling(self):
        """Detect face appearing/disappearing repeatedly."""
        states = self._recent(30)
        transitions = 0
        prev_count = None
        for s in states:
            count = s.get("face_count", 1)
            if prev_count is not None:
                if (count == 0) != (prev_count == 0):
                    transitions += 1
            prev_count = count

        if transitions >= 4:
            return f"Face appearing/disappearing repeatedly ({transitions} transitions — possible person swap)"
        return None

    def _check_object_gaze_correlation(self):
        """Detect objects appearing when gaze is away."""
        states = self._recent(30)
        correlated = 0
        for s in states:
            has_objects = bool(s.get("objects"))
            gaze_away = s.get("gaze") not in (None, "center")
            if has_objects and gaze_away:
                correlated += 1

        if correlated >= 3:
            return f"Object detected while looking away ({correlated} occurrences — possible phone use)"
        return None

    def _check_violation_burst(self):
        """Detect multiple different violation types in short window."""
        states = self._recent(15)  # ~30 seconds
        violation_types = set()
        for s in states:
            for v in s.get("active_violations", []):
                violation_types.add(v)

        if len(violation_types) >= 3:
            types_str = ", ".join(sorted(violation_types))
            return f"Multiple simultaneous violations ({types_str})"
        return None
