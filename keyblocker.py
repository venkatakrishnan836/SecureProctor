"""
OS-Level Keyboard Hook — Blocks system keys (Win, Alt+Tab, etc.) using ctypes.
Windows only.
"""

import ctypes
import ctypes.wintypes
import threading

user32 = ctypes.windll.user32
kernel32 = ctypes.windll.kernel32

# Hook constants
WH_KEYBOARD_LL = 13
WM_KEYDOWN = 0x0100
WM_SYSKEYDOWN = 0x0104

# Virtual key codes
VK_LWIN = 0x5B
VK_RWIN = 0x5C
VK_TAB = 0x09
VK_ESCAPE = 0x1B
VK_F1 = 0x70
VK_F12 = 0x7B
VK_F4 = 0x73
VK_LCONTROL = 0xA2
VK_RCONTROL = 0xA3
VK_LMENU = 0xA4   # Left Alt
VK_RMENU = 0xA5   # Right Alt
VK_LSHIFT = 0xA0
VK_RSHIFT = 0xA1
VK_SNAPSHOT = 0x2C # Print Screen
VK_D = 0x44
VK_R = 0x52
VK_DELETE = 0x2E

# Hook procedure type
HOOKPROC = ctypes.CFUNCTYPE(
    ctypes.c_long, ctypes.c_int,
    ctypes.wintypes.WPARAM, ctypes.wintypes.LPARAM
)


class KeyBlocker:
    def __init__(self, violation_callback=None):
        """
        Args:
            violation_callback: function(key_name: str) called when a key is blocked
        """
        self.violation_callback = violation_callback
        self.hook_id = None
        self.thread = None
        self.running = False
        # MUST keep reference to prevent garbage collection
        self._hook_proc = HOOKPROC(self._hook_callback)

    def _get_key_state(self, vk):
        return user32.GetAsyncKeyState(vk) & 0x8000

    def _hook_callback(self, nCode, wParam, lParam):
        if nCode >= 0 and wParam in (WM_KEYDOWN, WM_SYSKEYDOWN):
            vk_code = ctypes.cast(lParam, ctypes.POINTER(ctypes.c_ulong))[0]

            ctrl = self._get_key_state(VK_LCONTROL) or self._get_key_state(VK_RCONTROL)
            alt = self._get_key_state(VK_LMENU) or self._get_key_state(VK_RMENU)
            win = self._get_key_state(VK_LWIN) or self._get_key_state(VK_RWIN)

            blocked = False
            key_name = ""

            # Windows key
            if vk_code in (VK_LWIN, VK_RWIN):
                blocked, key_name = True, "Windows Key"
            # Alt+Tab
            elif alt and vk_code == VK_TAB:
                blocked, key_name = True, "Alt+Tab"
            # Alt+F4
            elif alt and vk_code == VK_F4:
                blocked, key_name = True, "Alt+F4"
            # Ctrl+Esc
            elif ctrl and vk_code == VK_ESCAPE:
                blocked, key_name = True, "Ctrl+Esc"
            # Win+D (Show Desktop)
            elif win and vk_code == VK_D:
                blocked, key_name = True, "Win+D"
            # Win+Tab (Task View)
            elif win and vk_code == VK_TAB:
                blocked, key_name = True, "Win+Tab"
            # Win+R (Run)
            elif win and vk_code == VK_R:
                blocked, key_name = True, "Win+R"
            # Print Screen
            elif vk_code == VK_SNAPSHOT:
                blocked, key_name = True, "Print Screen"
            # F1-F12
            elif VK_F1 <= vk_code <= VK_F12:
                blocked, key_name = True, f"F{vk_code - VK_F1 + 1}"
            # Ctrl+Alt+Del — can't block, just detect
            elif ctrl and alt and vk_code == VK_DELETE:
                if self.violation_callback:
                    self.violation_callback("Ctrl+Alt+Del (detected)")

            if blocked:
                if self.violation_callback:
                    self.violation_callback(key_name)
                return 1  # Swallow the key

        return user32.CallNextHookEx(self.hook_id, nCode, wParam, lParam)

    def _run(self):
        self.hook_id = user32.SetWindowsHookExW(
            WH_KEYBOARD_LL, self._hook_proc,
            kernel32.GetModuleHandleW(None), 0
        )
        if not self.hook_id:
            return

        msg = ctypes.wintypes.MSG()
        while self.running:
            result = user32.GetMessageW(ctypes.byref(msg), None, 0, 0)
            if result <= 0:
                break
            user32.TranslateMessage(ctypes.byref(msg))
            user32.DispatchMessageW(ctypes.byref(msg))

    def start(self):
        self.running = True
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def stop(self):
        self.running = False
        if self.hook_id:
            user32.UnhookWindowsHookEx(self.hook_id)
            self.hook_id = None
        if self.thread and self.thread.is_alive():
            user32.PostThreadMessageW(self.thread.ident, 0x0012, 0, 0)
