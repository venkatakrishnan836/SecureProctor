"""
Process Monitor — Detects suspicious applications running during exam.
"""

import threading
import time
import psutil

SUSPICIOUS_PROCESSES = {
    "taskmgr": "TASK_MANAGER",
    "procexp": "PROCESS_EXPLORER",
    "procmon": "PROCESS_MONITOR",
    "vmware": "VM_VMWARE",
    "virtualbox": "VM_VIRTUALBOX",
    "vbox": "VM_VIRTUALBOX",
    "vmtoolsd": "VM_TOOLS",
    "mstsc": "REMOTE_DESKTOP",
    "anydesk": "REMOTE_ANYDESK",
    "teamviewer": "REMOTE_TEAMVIEWER",
    "obs64": "SCREEN_RECORDER",
    "obs32": "SCREEN_RECORDER",
    "obs": "SCREEN_RECORDER",
    "bandicam": "SCREEN_RECORDER",
    "fraps": "SCREEN_RECORDER",
    "discord": "CHAT_DISCORD",
    "slack": "CHAT_SLACK",
    "telegram": "CHAT_TELEGRAM",
    "whatsapp": "CHAT_WHATSAPP",
}


class ProcessMonitor:
    def __init__(self, violation_callback=None, interval=3):
        """
        Args:
            violation_callback: function(process_name: str, violation_type: str)
            interval: seconds between scans
        """
        self.violation_callback = violation_callback
        self.interval = interval
        self.running = False
        self.thread = None
        self.detected = set()

    def _scan(self):
        while self.running:
            try:
                for proc in psutil.process_iter(['name']):
                    try:
                        name = proc.info['name'].lower().replace('.exe', '')
                        for pattern, v_type in SUSPICIOUS_PROCESSES.items():
                            if pattern in name and v_type not in self.detected:
                                self.detected.add(v_type)
                                if self.violation_callback:
                                    self.violation_callback(proc.info['name'], v_type)
                    except (psutil.NoSuchProcess, psutil.AccessDenied):
                        pass
            except Exception:
                pass
            time.sleep(self.interval)

    def start(self):
        self.running = True
        self.thread = threading.Thread(target=self._scan, daemon=True)
        self.thread.start()

    def stop(self):
        self.running = False
