import tkinter as tk
from tkinter import ttk, messagebox
import pyautogui
import time
import threading
import numpy as np
import cv2
import os
from collections import deque

try:
    import mss  # type: ignore[import]
    HAS_MSS = True
except ImportError:
    mss = None
    HAS_MSS = False

try:
    from Quartz import (
        CGEventCreateMouseEvent,
        CGEventPost,
        CGEventGetLocation,
        CGEventCreate,
        kCGEventRightMouseDown,
        kCGEventRightMouseUp,
        kCGHIDEventTap,
        kCGMouseButtonRight,
    )
    HAS_QUARTZ = True
except Exception:
    HAS_QUARTZ = False


class SkyblockFishingDetector:
    def __init__(self, root):
        self.root = root
        self.root.title("Skyblock Trophy Fishing Detector")
        self.root.geometry("600x700")
        self.root.resizable(True, True)

        # State
        self.is_running = False
        self.detector_thread = None
        self.count = 0
        self.triggered_this_burst = False
        self.macro_running = False
        self.last_detection_time = None

        # Detection settings
        self.detection_region = (826, 140, 419, 417)  # (x, y, width, height) 826, 140, 419, 417 # lunar client, 1.8.9. usually set to none


        self.check_interval = 0.05
        self.failsafe_interval = 60.0
        self.min_red_pixels = 20

        # Input system
        pyautogui.FAILSAFE = True
        pyautogui.PAUSE = 0

        try:
            os.nice(5)
        except Exception:
            pass

        if not HAS_MSS:
            messagebox.showerror(
                "Missing Dependency",
                "The 'mss' package is required. Install it with 'pip install mss'.",
            )
            raise RuntimeError("mss dependency missing")

        self.sct = mss.mss()
        self.hsv_kernel = cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3))
        self.mode_var = tk.StringVar(value="Balanced")
        self.energy_modes = {
            "Fast": {"fast": 0.05, "slow": 0.18, "idle": 0.30},
            "Balanced": {"fast": 0.08, "slow": 0.25, "idle": 0.38},
            "Saver": {"fast": 0.12, "slow": 0.35, "idle": 0.50},
        }
        self.quartz_enabled = HAS_QUARTZ
        self.pixel_scale_x = None
        self.pixel_scale_y = None
        self.permission_warning_shown = False
        self.target_hex = ["#ff281f", "#ff404a", "#d7363e"]
        self.target_bgr = np.stack([self.hex_to_bgr(hx) for hx in self.target_hex], axis=0)
        self.target_bgr_i16 = self.target_bgr.astype(np.int16)

        # Concurrency
        self.macro_lock = threading.Lock()
        self._click_gate_lock = threading.Lock()
        self._last_click_ts = 0.0
        self._min_click_gap = 0.12

        # Safety: sustained red
        self.sustained_red_ms = 0.0
        self.sustained_red_trip_ms = 4000.0  # trip after about four seconds
        self.saturation_ratio = 0.20         # twenty percent of sampled region
        self.saturation_floor_px = 200       # at least this many pixels after downsample

        # Safety: click rate watchdog
        self.click_times = deque()
        self.click_window_sec = 3.0
        self.click_limit = 6

        # Repeated failsafe watchdog
        self.failsafe_limit = 5          # stop after 5 failsafes in a row
        self.failsafe_count = 0          # how many failsafes since last real macro

        # Edge trigger and cooldown
        self.red_above = False
        self.last_arm_time_mono = 0.0
        self.last_below_time_mono = 0.0
        self.hit_cooldown_ms = 650.0
        self.rearm_absence_ms = 180.0

        self.setup_ui()
        # self.log("init complete")

    # ------------- UI -------------

    def setup_ui(self):
        main_frame = ttk.Frame(self.root, padding="20")
        main_frame.grid(row=0, column=0, sticky=(tk.W, tk.E, tk.N, tk.S))

        title_label = ttk.Label(main_frame, text="Skyblock Trophy Fishing Detector", font=("Arial", 16, "bold"))
        title_label.grid(row=0, column=0, columnspan=2, pady=(0, 20))

        setup_frame = ttk.LabelFrame(main_frame, text="Setup Instructions", padding="10")
        setup_frame.grid(row=1, column=0, columnspan=2, sticky=(tk.W, tk.E), pady=(0, 20))

        instructions = """1. Click 'Select Detection Area' and drag to select where the red ! appears
2. Click 'Test Red Detection' to see if it can detect red pixels
3. Adjust sensitivity slider if needed (higher = more selective)
4. Click 'Start Detection' to begin monitoring for the red !"""
        ttk.Label(setup_frame, text=instructions, justify=tk.LEFT).grid(row=0, column=0, sticky=tk.W)

        area_frame = ttk.LabelFrame(main_frame, text="Detection Area", padding="10")
        area_frame.grid(row=2, column=0, columnspan=2, sticky=(tk.W, tk.E), pady=(0, 20))

        self.area_label = ttk.Label(area_frame, text="No area selected")
        self.area_label.grid(row=0, column=0, sticky=tk.W)

        ttk.Button(area_frame, text="Select Detection Area", command=self.select_area).grid(row=0, column=1, padx=(10, 0))

        color_frame = ttk.LabelFrame(main_frame, text="Red Exclamation Detection", padding="10")
        color_frame.grid(row=3, column=0, columnspan=2, sticky=(tk.W, tk.E), pady=(0, 20))

        ttk.Label(color_frame, text="Sensitivity:").grid(row=0, column=0, sticky=tk.W)
        self.tolerance_var = tk.DoubleVar(value=70.0)
        self.tolerance_scale = ttk.Scale(
            color_frame,
            from_=0,
            to=100,
            orient=tk.HORIZONTAL,
            variable=self.tolerance_var,
            command=lambda _: self.update_tolerance_label(),
        )
        self.tolerance_scale.grid(row=0, column=1, padx=(10, 0), sticky=(tk.W, tk.E))
        color_frame.columnconfigure(1, weight=1)

        self.tolerance_label = ttk.Label(color_frame, text="Strict (70)")
        self.tolerance_label.grid(row=1, column=1, sticky=tk.W)
        self.update_tolerance_label()

        ttk.Label(color_frame, text="Min Pixels:").grid(row=2, column=0, sticky=tk.W, pady=(5, 0))
        self.min_pixels_var = tk.StringVar(value="20")
        pixels_entry = ttk.Entry(color_frame, textvariable=self.min_pixels_var, width=10)
        pixels_entry.grid(row=2, column=1, padx=(10, 0), pady=(5, 0), sticky=tk.W)

        ttk.Label(color_frame, text="Power Mode:").grid(row=3, column=0, sticky=tk.W, pady=(5, 0))
        self.mode_selector = ttk.Combobox(
            color_frame,
            textvariable=self.mode_var,
            values=list(self.energy_modes.keys()),
            state="readonly",
            width=12,
        )
        self.mode_selector.grid(row=3, column=1, padx=(10, 0), pady=(5, 0), sticky=tk.W)
        self.mode_selector.bind("<<ComboboxSelected>>", lambda _: self.update_mode_hint())
        self.mode_selector.set(self.mode_var.get())

        self.mode_hint_label = ttk.Label(color_frame, text="")
        self.mode_hint_label.grid(row=4, column=1, sticky=tk.W)

        ttk.Button(color_frame, text="Test Red Detection", command=self.test_red_detection).grid(row=5, column=0, pady=(10, 0))

        self.test_label = ttk.Label(color_frame, text="Click 'Test Red Detection' to check")
        self.test_label.grid(row=5, column=1, padx=(10, 0), pady=(10, 0), sticky=tk.W)

        status_frame = ttk.LabelFrame(main_frame, text="Status", padding="10")
        status_frame.grid(row=4, column=0, columnspan=2, sticky=(tk.W, tk.E), pady=(0, 20))

        self.status_label = ttk.Label(status_frame, text="Ready to setup", font=("Arial", 10))
        self.status_label.grid(row=0, column=0, sticky=tk.W)

        self.count_label = ttk.Label(status_frame, text="Catches detected: 0", font=("Arial", 12, "bold"))
        self.count_label.grid(row=1, column=0, sticky=tk.W, pady=(5, 0))

        button_frame = ttk.Frame(main_frame)
        button_frame.grid(row=5, column=0, columnspan=2, pady=(0, 20))

        self.start_button = ttk.Button(button_frame, text="Start Detection", command=self.start_detection)
        self.start_button.grid(row=0, column=0, padx=(0, 10))

        self.stop_button = ttk.Button(button_frame, text="Stop Detection", command=self.stop_detection, state="disabled")
        self.stop_button.grid(row=0, column=1, padx=(0, 10))

        self.reset_button = ttk.Button(button_frame, text="Reset Count", command=self.reset_count, state="disabled")
        self.reset_button.grid(row=0, column=2)

        self.update_mode_hint()

    # ------------- Region selection -------------

    def select_area(self):
        self.update_status("Click and drag to select the area where the red ! appears...")

        def on_select():
            try:
                self.root.withdraw()
                self.create_selection_overlay()
            except Exception as e:
                self.update_status(f"Error selecting area: {e}")
                self.root.deiconify()

        threading.Thread(target=on_select, daemon=True).start()

    def create_selection_overlay(self):
        try:
            self.selection_window = tk.Toplevel()
            self.selection_window.attributes('-fullscreen', True)
            self.selection_window.attributes('-alpha', 0.1)
            self.selection_window.configure(bg='white')
            self.selection_window.attributes('-topmost', True)
            self.selection_window.overrideredirect(True)

            self.selection_canvas = tk.Canvas(self.selection_window, highlightthickness=0, bg='white')
            self.selection_canvas.pack(fill=tk.BOTH, expand=True)

            self.selection_canvas.bind('<Button-1>', self.start_selection)
            self.selection_canvas.bind('<B1-Motion>', self.update_selection)
            self.selection_canvas.bind('<ButtonRelease-1>', self.end_selection)
            self.selection_window.bind('<Return>', self.confirm_selection)
            self.selection_window.bind('<Escape>', self.cancel_selection)

            self.selection_canvas.create_rectangle(
                self.selection_window.winfo_screenwidth() // 2 - 200, 20,
                self.selection_window.winfo_screenwidth() // 2 + 200, 100,
                fill='black', outline='black'
            )
            self.selection_canvas.create_text(
                self.selection_window.winfo_screenwidth() // 2, 50,
                text="Click and drag to select the area where the red ! appears",
                fill='white', font=('Arial', 16)
            )
            self.selection_canvas.create_text(
                self.selection_window.winfo_screenwidth() // 2, 80,
                text="Press Enter to confirm or Escape to cancel",
                fill='white', font=('Arial', 12)
            )

            self.selection_start = None
            self.selection_rect = None

        except Exception as e:
            self.update_status(f"Error creating overlay: {e}")
            self.root.deiconify()

    def start_selection(self, event):
        self.selection_start = (event.x, event.y)

    def update_selection(self, event):
        if self.selection_start:
            if self.selection_rect:
                self.selection_canvas.delete(self.selection_rect)
            self.selection_rect = self.selection_canvas.create_rectangle(
                self.selection_start[0], self.selection_start[1],
                event.x, event.y,
                outline='red', width=3, fill='red', stipple='gray50'
            )

    def end_selection(self, event):
        if self.selection_start:
            x1, y1 = self.selection_start
            x2, y2 = event.x, event.y
            x = min(x1, x2)
            y = min(y1, y2)
            width = abs(x2 - x1)
            height = abs(y2 - y1)
            self.selection_coords = (x, y, width, height)

    def confirm_selection(self, event=None):
        if hasattr(self, 'selection_coords'):
            self.detection_region = self.selection_coords
            self.area_label.config(text=f"Area: {self.detection_region}")
            self.update_status("Area selected. Now test red detection.")
        self.selection_window.destroy()
        self.root.deiconify()

    def cancel_selection(self, event=None):
        self.selection_window.destroy()
        self.root.deiconify()
        self.update_status("Area selection cancelled.")

    # ------------- Detection -------------

    def test_red_detection(self):
        if not self.detection_region:
            messagebox.showerror("Error", "Please select a detection area first")
            return

        try:
            self.min_red_pixels = int(self.min_pixels_var.get())
            img_bgr = self.grab_region(self.detection_region)
            if img_bgr is None:
                self.update_status("Unable to capture detection area.")
                return

            red_pixels, pixel_scale = self.count_target_exact(img_bgr)
            threshold = self._clamped_threshold(pixel_scale, self.detection_region)
            self.test_label.config(text=f"Found {red_pixels} target red pixels (threshold {threshold})")

            if red_pixels >= threshold:
                self.update_status("Red detection working. Ready to start.")
            else:
                self.update_status(f"Red test: {red_pixels} pixels needed {threshold}")
        except Exception as e:
            self.update_status(f"Error testing red detection: {e}")

    def compute_scale_factor(self):
        screen_w, screen_h = pyautogui.size()
        try:
            with mss.mss() as temp_sct:
                monitor = temp_sct.monitors[1]
                mss_w = monitor.get("width", screen_w)
                mss_h = monitor.get("height", screen_h)
        except Exception:
            mss_w, mss_h = screen_w, screen_h

        if screen_w == 0 or screen_h == 0:
            self.pixel_scale_x = 1.0
            self.pixel_scale_y = 1.0
        else:
            self.pixel_scale_x = mss_w / screen_w
            self.pixel_scale_y = mss_h / screen_h

    def grab_region(self, region):
        if not region:
            return None

        if self.pixel_scale_x is None or self.pixel_scale_y is None:
            self.compute_scale_factor()

        x, y, w, h = region
        if w <= 0 or h <= 0:
            return None

        left = int(round(x * self.pixel_scale_x))
        top = int(round(y * self.pixel_scale_y))
        width = max(1, int(round(w * self.pixel_scale_x)))
        height = max(1, int(round(h * self.pixel_scale_y)))

        monitor = {"left": left, "top": top, "width": width, "height": height}

        try:
            shot = self.sct.grab(monitor)
        except Exception as exc:
            if not self.permission_warning_shown:
                self.permission_warning_shown = True
                self.ui(
                    messagebox.showwarning,
                    "Enable Permissions",
                    "Screen capture failed. Please grant Screen Recording and Accessibility permissions "
                    "in System Settings → Privacy & Security.",
                )
                # self.log(f"screen capture warning: {exc}")
            return None

        img = np.frombuffer(shot.rgb, dtype=np.uint8).reshape(shot.height, shot.width, 3)
        return img[:, :, ::-1]

    def get_hsv_thresholds(self):
        tol = max(0.0, min(100.0, float(self.tolerance_var.get())))
        s_floor = int(80 + (160 - 80) * (tol / 100.0))
        v_floor = int(80 + (160 - 80) * (tol / 100.0))
        lower1 = np.array([0, s_floor, v_floor], dtype=np.uint8)
        upper1 = np.array([10, 255, 255], dtype=np.uint8)
        lower2 = np.array([170, s_floor, v_floor], dtype=np.uint8)
        upper2 = np.array([180, 255, 255], dtype=np.uint8)
        return lower1, upper1, lower2, upper2

    def count_red_hsv(self, img_bgr):
        if img_bgr is None or img_bgr.size == 0:
            return 0, 1.0

        height, width = img_bgr.shape[:2]
        if height > 1 and width > 1:
            img_small = cv2.resize(img_bgr, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
            pixel_scale = 0.25
        else:
            img_small = img_bgr
            pixel_scale = 1.0

        red_channel = img_small[:, :, 2]
        if int(red_channel.mean()) < 20 and int(red_channel.max()) < 80:
            return 0, pixel_scale

        hsv = cv2.cvtColor(img_small, cv2.COLOR_BGR2HSV)

        lower1, upper1, lower2, upper2 = self.get_hsv_thresholds()
        mask1 = cv2.inRange(hsv, lower1, upper1)
        mask2 = cv2.inRange(hsv, lower2, upper2)
        mask = cv2.bitwise_or(mask1, mask2)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, self.hsv_kernel, iterations=1)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, self.hsv_kernel, iterations=1)

        return int(cv2.countNonZero(mask)), pixel_scale

    def hex_to_bgr(self, hx: str):
        hx = hx.lstrip("#")
        r = int(hx[0:2], 16)
        g = int(hx[2:4], 16)
        b = int(hx[4:6], 16)
        return np.array([b, g, r], dtype=np.uint8)

    def get_exact_tol(self) -> int:
        value = max(0.0, min(100.0, float(self.tolerance_var.get())))
        t = value / 100.0
        eased = t * t
        tol = 40 - int(round(34 * eased))
        return max(1, tol)

    def count_target_exact(self, img_bgr):
        if img_bgr is None or img_bgr.size == 0:
            return 0, 1.0

        height, width = img_bgr.shape[:2]
        if height > 1 and width > 1:
            img_small = cv2.resize(img_bgr, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
            pixel_scale = 0.25
        else:
            img_small = img_bgr
            pixel_scale = 1.0

        if int(img_small[:, :, 2].max()) < 80:
            return 0, pixel_scale

        tol = self.get_exact_tol()
        targets = self.target_bgr_i16.reshape(-1, 1, 1, 3)
        img = img_small[None, ...].astype(np.int16)

        diff = np.abs(img - targets)
        within = (diff <= tol).all(axis=3)
        mask = within.any(axis=0)

        count_raw = int(mask.sum())
        if count_raw < 8:
            return count_raw, pixel_scale

        mask_uint = mask.astype(np.uint8) * 255
        kernel = self.hsv_kernel
        mask_uint = cv2.morphologyEx(mask_uint, cv2.MORPH_OPEN, kernel, iterations=1)
        mask_uint = cv2.morphologyEx(mask_uint, cv2.MORPH_CLOSE, kernel, iterations=1)

        return int(cv2.countNonZero(mask_uint)), pixel_scale

    def _clamped_threshold(self, pixel_scale, region):
        base = max(5, int(self.min_red_pixels * pixel_scale))
        if region:
            _, _, w, h = region
            max_px = max(1, int((w * h) * 0.30))
            return min(base, max_px)
        return base

    # ------------- Logging -------------

    def log(self, msg: str):
        ts = time.strftime("%H:%M:%S")
        print(f"[{ts}] {msg}")

    # ------------- Input helpers -------------

    def _quartz_click_once_safe(self) -> bool:
        try:
            location = CGEventGetLocation(CGEventCreate(None))
            down = CGEventCreateMouseEvent(None, kCGEventRightMouseDown, location, kCGMouseButtonRight)
            CGEventPost(kCGHIDEventTap, down)
            time.sleep(0.008)
        except Exception as exc:
            # self.log(f"quartz down failed: {exc}")
            try:
                up = CGEventCreateMouseEvent(
                    None,
                    kCGEventRightMouseUp,
                    CGEventGetLocation(CGEventCreate(None)),
                    kCGMouseButtonRight,
                )
                CGEventPost(kCGHIDEventTap, up)
            except Exception as exc2:
                # self.log(f"quartz recovery up failed: {exc2}")
                pass
            return False
        try:
            up = CGEventCreateMouseEvent(None, kCGEventRightMouseUp, location, kCGMouseButtonRight)
            CGEventPost(kCGHIDEventTap, up)
            return True
        except Exception as exc:
            # self.log(f"quartz up failed: {exc}")
            try:
                time.sleep(0.006)
                up_retry = CGEventCreateMouseEvent(
                    None,
                    kCGEventRightMouseUp,
                    CGEventGetLocation(CGEventCreate(None)),
                    kCGMouseButtonRight,
                )
                CGEventPost(kCGHIDEventTap, up_retry)
                return True
            except Exception as exc2:
                # self.log(f"quartz up retry failed: {exc2}")
                return False

    def _click_once_with(self, path: str) -> bool:
        if path == "quartz":
            ok = self._quartz_click_once_safe()
        else:
            try:
                pyautogui.mouseDown(button='right')
                time.sleep(0.010)
                pyautogui.mouseUp(button='right')
                ok = True
            except Exception as exc:
                # self.log(f"pyautogui click failed: {exc}")
                ok = False
        return ok

    def _emit_click(self, path: str) -> bool:
        with self._click_gate_lock:
            now = time.monotonic()
            if now - self._last_click_ts < self._min_click_gap:
                # self.log("click gate blocked due to min gap")
                return False
            ok = self._click_once_with(path)
            self._last_click_ts = time.monotonic()
            if ok:
                self._note_click_and_check_watchdog()
            return ok

    def _note_click_and_check_watchdog(self):
        now = time.monotonic()
        self.click_times.append(now)
        while self.click_times and now - self.click_times[0] > self.click_window_sec:
            self.click_times.popleft()
        if len(self.click_times) > self.click_limit:
            # self.log(f"watchdog tripped, {len(self.click_times)} clicks in {self.click_window_sec} sec")
            self._trip_safety_and_exit("Click watchdog")

    def _note_failsafe_and_check(self):
        self.failsafe_count += 1
        # self.update_status(f"Failsafe count {self.failsafe_count}/{self.failsafe_limit}")
        if self.failsafe_count >= self.failsafe_limit:
            self._trip_safety_and_exit("Repeated failsafe without catches")

    def _ms_since(self, t_mono: float) -> float:
        return (time.monotonic() - t_mono) * 1000.0

    # ------------- Status UI -------------

    def update_status(self, message):
        self.ui(self.status_label.config, text=message)
        # self.log(f"status: {message}")

    def update_count(self):
        self.ui(self.count_label.config, text=f"Catches detected: {self.count}")
        # self.log(f"count updated: {self.count}")

    def ui(self, fn, *args, **kwargs):
        if self.root and self.root.winfo_exists():
            self.root.after(0, lambda: fn(*args, **kwargs))

    # ------------- Macro -------------

    def trigger_macro(self):
        def run_macro():
            if not self.macro_lock.acquire(blocking=False):
                # self.log("macro lock busy, skip")
                return
            self.macro_running = True
            # reset the repeated failsafe counter since a real macro just started
            self.failsafe_count = 0
            try:
                path = "quartz" if self.quartz_enabled else "pyautogui"

                time.sleep(0.20)
                ok1 = self._emit_click(path)
                # self.log(f"macro click 1 ok={ok1}")

                time.sleep(0.22 + np.random.uniform(0.0, 0.05))
                ok2 = self._emit_click(path)
                # self.log(f"macro click 2 ok={ok2}")

                if path == "quartz" and not (ok1 and ok2):
                    self.quartz_enabled = False
                    # self.log("quartz path disabled due to click failure")
            except Exception as e:
                # self.log(f"macro error: {e}")
                pass
            finally:
                self.macro_running = False
                try:
                    self.macro_lock.release()
                except Exception:
                    pass

        macro_thread = threading.Thread(target=run_macro, daemon=True)
        macro_thread.start()

    # ------------- Run loop -------------

    def start_detection(self):
        if not self.detection_region:
            messagebox.showerror("Error", "Please select detection area first")
            return

        try:
            self.min_red_pixels = int(self.min_pixels_var.get())
        except ValueError:
            messagebox.showerror("Error", "Please enter a valid number for min pixels")
            return

        self.is_running = True
        self.macro_running = False
        self.last_detection_time = None
        self.sustained_red_ms = 0.0
        self.click_times.clear()
        self.failsafe_count = 0
        self.red_above = False
        current_mono = time.monotonic()
        self.last_arm_time_mono = current_mono - (self.hit_cooldown_ms / 1000.0)
        self.last_below_time_mono = current_mono - (self.rearm_absence_ms / 1000.0)

        self.start_button.config(state="disabled")
        self.stop_button.config(state="normal")
        self.reset_button.config(state="normal")

        self.detector_thread = threading.Thread(target=self.run_detection, daemon=True)
        self.detector_thread.start()
        # self.log("detection started")

    def run_detection(self):
        try:
            self.update_status("Monitoring for red exclamation mark...")

            interval = self.get_mode_intervals()["slow"]
            last_hit = time.monotonic()

            while self.is_running:
                intervals = self.get_mode_intervals()
                fast_interval = intervals["fast"]
                slow_interval = intervals["slow"]
                idle_interval = intervals["idle"]

                t0_mono = time.monotonic()
                img_bgr = self.grab_region(self.detection_region)

                red_pixels, pixel_scale = self.count_target_exact(img_bgr) if img_bgr is not None else (0, 1.0)
                threshold = self._clamped_threshold(pixel_scale, self.detection_region)
                normal_hit = red_pixels >= threshold

                region_px_sampled = 0
                if self.detection_region:
                    _, _, w, h = self.detection_region
                    region_px_sampled = int(w * h * pixel_scale)
                saturation_threshold = max(self.saturation_floor_px, int(self.saturation_ratio * max(1, region_px_sampled)))

                if red_pixels >= saturation_threshold:
                    pass
                else:
                    if self.sustained_red_ms != 0.0:
                        # self.log(f"sustained red reset at {self.sustained_red_ms:.0f} ms")
                        pass
                    self.sustained_red_ms = 0.0

                # Edge trigger with cooldown and rearm rules
                if self.macro_running:
                    # Do not arm while macro is running, but keep tracking below time
                    if not normal_hit and self.red_above:
                        self.last_below_time_mono = t0_mono
                    self.red_above = normal_hit
                else:
                    # Update below time when we drop under threshold
                    if not normal_hit and self.red_above:
                        self.last_below_time_mono = t0_mono

                    # Rising edge
                    if normal_hit and not self.red_above:
                        cooldown_ok = self._ms_since(self.last_arm_time_mono) >= self.hit_cooldown_ms
                        rearm_ok = self._ms_since(self.last_below_time_mono) >= self.rearm_absence_ms
                        if cooldown_ok and rearm_ok:
                            self.count += 1
                            self.update_count()
                            # when a normal hit arms the macro
                            self.failsafe_count = 0
                            self.last_detection_time = time.time()
                            last_hit = t0_mono
                            self.macro_running = True
                            self.last_arm_time_mono = t0_mono
                            self.trigger_macro()
                            interval = fast_interval
                        # otherwise ignore this edge
                    self.red_above = normal_hit

                    # Pace when idle
                    if not normal_hit:
                        dt_since = t0_mono - last_hit
                        if dt_since > 3.0:
                            interval = idle_interval
                        elif dt_since > 1.0:
                            interval = slow_interval

                now_time = time.time()
                if (self.last_detection_time is None or (now_time - self.last_detection_time) > self.failsafe_interval):
                    if not self.macro_running:
                        path = "quartz" if self.quartz_enabled else "pyautogui"
                        _ = self._emit_click(path)  # still try a nudge
                        self.last_detection_time = now_time
                        self._note_failsafe_and_check()

                spent = time.monotonic() - t0_mono
                to_sleep = max(0.0, interval - spent)
                time.sleep(to_sleep)
                frame_time_ms = (time.monotonic() - t0_mono) * 1000.0

                if red_pixels >= saturation_threshold:
                    self.sustained_red_ms += frame_time_ms
                    if int(self.sustained_red_ms) % 500 < frame_time_ms:
                        # self.log(
                        #     f"sustained red {self.sustained_red_ms:.0f} ms "
                        #     f"(need {self.sustained_red_trip_ms:.0f} ms), "
                        #     f"red_pixels={red_pixels}, threshold={saturation_threshold}"
                        # )
                        pass
                    if self.sustained_red_ms >= self.sustained_red_trip_ms:
                        self._trip_safety_and_exit("Sustained red")

        except Exception as e:
            self.update_status(f"Error: {str(e)}")
            # self.log(f"run_detection error: {e}")
            self.stop_detection()

    # ------------- Safety trip -------------

    def _trip_safety_and_exit(self, reason: str):
        # self.log(f"SAFETY TRIPPED: {reason}")
        try:
            self.ui(messagebox.showerror, "Safety Stopped", f"{reason} detected. Stopping.")
        except Exception:
            pass
        self.is_running = False
        try:
            self.sct.close()
        except Exception:
            pass
        try:
            self.root.destroy()
        except Exception:
            os._exit(1)

    # ------------- Helpers -------------

    def detect_red_exclamation(self, img_bgr):
        if img_bgr is None:
            return False
        red_pixels, pixel_scale = self.count_target_exact(img_bgr)
        threshold = self._clamped_threshold(pixel_scale, self.detection_region)
        return red_pixels >= threshold

    def get_mode_intervals(self):
        return self.energy_modes.get(self.mode_var.get(), self.energy_modes["Balanced"])

    def update_mode_hint(self):
        intervals = self.get_mode_intervals()
        hint = (
            f"fast {intervals['fast']:.2f}s • "
            f"slow {intervals['slow']:.2f}s • "
            f"idle {intervals['idle']:.2f}s"
        )
        if hasattr(self, "mode_hint_label"):
            self.mode_hint_label.config(text=hint)

    def update_tolerance_label(self):
        value = int(round(float(self.tolerance_var.get())))
        if value <= 33:
            descriptor = "Loose"
        elif value >= 67:
            descriptor = "Strict"
        else:
            descriptor = "Balanced"
        self.tolerance_label.config(text=f"{descriptor} ({value})")
        if hasattr(self, "test_label") and not self.is_running:
            self.test_label.config(text="Click 'Test Red Detection' to check")

    def stop_detection(self):
        self.is_running = False
        self.ui(self.start_button.config, state="normal")
        self.ui(self.stop_button.config, state="disabled")
        self.update_status("Detection stopped")

    def reset_count(self):
        self.count = 0
        self.update_count()
        self.update_status("Count reset")


def main():
    root = tk.Tk()
    app = SkyblockFishingDetector(root)

    def on_close():
        app.is_running = False
        try:
            app.sct.close()
        except Exception:
            pass
        root.destroy()

    root.protocol("WM_DELETE_WINDOW", on_close)
    root.mainloop()


if __name__ == "__main__":
    main()
import tkinter as tk
from tkinter import ttk, messagebox
import pyautogui
import time
import threading
import numpy as np
import cv2
import os
try:
    import mss  # type: ignore[import]
    HAS_MSS = True
except ImportError:
    mss = None
    HAS_MSS = False

try:
    from Quartz import (
        CGEventCreateMouseEvent,
        CGEventPost,
        CGEventGetLocation,
        CGEventCreate,
        kCGEventRightMouseDown,
        kCGEventRightMouseUp,
        kCGHIDEventTap,
        kCGMouseButtonRight,
    )
    HAS_QUARTZ = True
except Exception:
    HAS_QUARTZ = False


class SkyblockFishingDetector:
    def __init__(self, root):
        self.root = root
        self.root.title("Skyblock Trophy Fishing Detector")
        self.root.geometry("600x700")
        self.root.resizable(True, True)
        
        # Variables
        self.is_running = False
        self.detector_thread = None
        self.count = 0
        self.triggered_this_burst = False
        self.macro_running = False  # Flag to prevent multiple macro triggers
        self.last_detection_time = None  # Track when we last detected something
        
        # Detection settings
        self.detection_region = None  # (x, y, width, height)
        self.check_interval = 0.05  # Default check interval (adjusted dynamically)
        self.failsafe_interval = 60.0  # Failsafe after 60 seconds
        self.min_red_pixels = 20  # Baseline minimum pixels (scaled after downsampling)
        
        # Configure pyautogui
        pyautogui.FAILSAFE = True
        pyautogui.PAUSE = 0

        try:
            os.nice(5)  # lower scheduling priority when idle
        except Exception:
            pass

        if not HAS_MSS:
            messagebox.showerror(
                "Missing Dependency",
                "The 'mss' package is required. Install it with 'pip install mss'.",
            )
            raise RuntimeError("mss dependency missing")

        self.sct = mss.mss()
        self.hsv_kernel = cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3))
        self.mode_var = tk.StringVar(value="Balanced")
        self.energy_modes = {
            "Fast": {"fast": 0.05, "slow": 0.18, "idle": 0.30},
            "Balanced": {"fast": 0.08, "slow": 0.25, "idle": 0.38},
            "Saver": {"fast": 0.12, "slow": 0.35, "idle": 0.50},
        }
        self.quartz_enabled = HAS_QUARTZ
        self.pixel_scale_x = None
        self.pixel_scale_y = None
        self.permission_warning_shown = False
        self.target_hex = ["#ff281f", "#ff404a", "#d7363e"]
        self.target_bgr = np.stack([self.hex_to_bgr(hx) for hx in self.target_hex], axis=0)
        self.target_bgr_i16 = self.target_bgr.astype(np.int16)
        self.macro_lock = threading.Lock()
        self._click_gate_lock = threading.Lock()
        self._last_click_ts = 0.0
        self._min_click_gap = 0.12
        
        self.setup_ui()
        
    def setup_ui(self):
        # Main frame
        main_frame = ttk.Frame(self.root, padding="20")
        main_frame.grid(row=0, column=0, sticky=(tk.W, tk.E, tk.N, tk.S))
        
        # Title
        title_label = ttk.Label(main_frame, text="Skyblock Trophy Fishing Detector", font=("Arial", 16, "bold"))
        title_label.grid(row=0, column=0, columnspan=2, pady=(0, 20))
        
        # Setup instructions
        setup_frame = ttk.LabelFrame(main_frame, text="Setup Instructions", padding="10")
        setup_frame.grid(row=1, column=0, columnspan=2, sticky=(tk.W, tk.E), pady=(0, 20))
        
        instructions = """1. Click 'Select Detection Area' and drag to select where the red ! appears
2. Click 'Test Red Detection' to see if it can detect red pixels
3. Adjust sensitivity slider if needed (higher = more selective)
4. Click 'Start Detection' to begin monitoring for the red !"""
        
        ttk.Label(setup_frame, text=instructions, justify=tk.LEFT).grid(row=0, column=0, sticky=tk.W)
        
        # Detection area selection
        area_frame = ttk.LabelFrame(main_frame, text="Detection Area", padding="10")
        area_frame.grid(row=2, column=0, columnspan=2, sticky=(tk.W, tk.E), pady=(0, 20))
        
        self.area_label = ttk.Label(area_frame, text="No area selected")
        self.area_label.grid(row=0, column=0, sticky=tk.W)
        
        ttk.Button(area_frame, text="Select Detection Area", command=self.select_area).grid(row=0, column=1, padx=(10, 0))
        
        # Red detection settings
        color_frame = ttk.LabelFrame(main_frame, text="Red Exclamation Detection", padding="10")
        color_frame.grid(row=3, column=0, columnspan=2, sticky=(tk.W, tk.E), pady=(0, 20))
        
        ttk.Label(color_frame, text="Sensitivity:").grid(row=0, column=0, sticky=tk.W)
        self.tolerance_var = tk.DoubleVar(value=50.0)
        self.tolerance_scale = ttk.Scale(
            color_frame,
            from_=0,
            to=100,
            orient=tk.HORIZONTAL,
            variable=self.tolerance_var,
            command=lambda _: self.update_tolerance_label(),
        )
        self.tolerance_scale.grid(row=0, column=1, padx=(10, 0), sticky=(tk.W, tk.E))
        color_frame.columnconfigure(1, weight=1)

        self.tolerance_label = ttk.Label(color_frame, text="Balanced (50)")
        self.tolerance_label.grid(row=1, column=1, sticky=tk.W)
        self.update_tolerance_label()

        ttk.Label(color_frame, text="Min Pixels:").grid(row=2, column=0, sticky=tk.W, pady=(5, 0))
        self.min_pixels_var = tk.StringVar(value="20")
        pixels_entry = ttk.Entry(color_frame, textvariable=self.min_pixels_var, width=10)
        pixels_entry.grid(row=2, column=1, padx=(10, 0), pady=(5, 0), sticky=tk.W)

        ttk.Label(color_frame, text="Power Mode:").grid(row=3, column=0, sticky=tk.W, pady=(5, 0))
        self.mode_selector = ttk.Combobox(
            color_frame,
            textvariable=self.mode_var,
            values=list(self.energy_modes.keys()),
            state="readonly",
            width=12,
        )
        self.mode_selector.grid(row=3, column=1, padx=(10, 0), pady=(5, 0), sticky=tk.W)
        self.mode_selector.bind("<<ComboboxSelected>>", lambda _: self.update_mode_hint())
        self.mode_selector.set(self.mode_var.get())

        self.mode_hint_label = ttk.Label(color_frame, text="")
        self.mode_hint_label.grid(row=4, column=1, sticky=tk.W)

        ttk.Button(color_frame, text="Test Red Detection", command=self.test_red_detection).grid(row=5, column=0, pady=(10, 0))

        self.test_label = ttk.Label(color_frame, text="Click 'Test Red Detection' to check")
        self.test_label.grid(row=5, column=1, padx=(10, 0), pady=(10, 0), sticky=tk.W)
        
        # Status display
        status_frame = ttk.LabelFrame(main_frame, text="Status", padding="10")
        status_frame.grid(row=4, column=0, columnspan=2, sticky=(tk.W, tk.E), pady=(0, 20))
        
        self.status_label = ttk.Label(status_frame, text="Ready to setup", font=("Arial", 10))
        self.status_label.grid(row=0, column=0, sticky=tk.W)
        
        self.count_label = ttk.Label(status_frame, text="Catches detected: 0", font=("Arial", 12, "bold"))
        self.count_label.grid(row=1, column=0, sticky=tk.W, pady=(5, 0))
        
        # Control buttons
        button_frame = ttk.Frame(main_frame)
        button_frame.grid(row=5, column=0, columnspan=2, pady=(0, 20))
        
        self.start_button = ttk.Button(button_frame, text="Start Detection", command=self.start_detection)
        self.start_button.grid(row=0, column=0, padx=(0, 10))
        
        self.stop_button = ttk.Button(button_frame, text="Stop Detection", command=self.stop_detection, state="disabled")
        self.stop_button.grid(row=0, column=1, padx=(0, 10))
        
        self.reset_button = ttk.Button(button_frame, text="Reset Count", command=self.reset_count, state="disabled")
        self.reset_button.grid(row=0, column=2)

        self.update_mode_hint()
        
    def select_area(self):
        """Let user select detection area by dragging"""
        self.update_status("Click and drag to select the area where the red ! appears...")
        
        def on_select():
            try:
                # Hide the main window temporarily
                self.root.withdraw()
                # Create a full-screen transparent overlay for selection
                self.create_selection_overlay()
                
            except Exception as e:
                self.update_status(f"Error selecting area: {e}")
                self.root.deiconify()  # Show main window again
        
        # Run in separate thread to avoid blocking UI
        threading.Thread(target=on_select, daemon=True).start()
        
    def create_selection_overlay(self):
        """Create a full-screen overlay for area selection"""
        try:
            # Create a new window for selection
            self.selection_window = tk.Toplevel()
            self.selection_window.attributes('-fullscreen', True)
            self.selection_window.attributes('-alpha', 0.1)  # Very transparent
            self.selection_window.configure(bg='white')
            self.selection_window.attributes('-topmost', True)
            self.selection_window.overrideredirect(True)  # Remove window decorations
            
            # Create canvas for drawing selection rectangle
            self.selection_canvas = tk.Canvas(
                self.selection_window, 
                highlightthickness=0,
                bg='white'
            )
            self.selection_canvas.pack(fill=tk.BOTH, expand=True)
            
            # Bind mouse events
            self.selection_canvas.bind('<Button-1>', self.start_selection)
            self.selection_canvas.bind('<B1-Motion>', self.update_selection)
            self.selection_canvas.bind('<ButtonRelease-1>', self.end_selection)
            self.selection_window.bind('<Return>', self.confirm_selection)
            self.selection_window.bind('<Escape>', self.cancel_selection)
            
            # Show instructions on the overlay (with dark background for visibility)
            self.selection_canvas.create_rectangle(
                self.selection_window.winfo_screenwidth() // 2 - 200, 20,
                self.selection_window.winfo_screenwidth() // 2 + 200, 100,
                fill='black', outline='black'
            )
            self.selection_canvas.create_text(
                self.selection_window.winfo_screenwidth() // 2, 50,
                text="Click and drag to select the area where the red ! appears",
                fill='white', font=('Arial', 16)
            )
            self.selection_canvas.create_text(
                self.selection_window.winfo_screenwidth() // 2, 80,
                text="Press Enter to confirm or Escape to cancel",
                fill='white', font=('Arial', 12)
            )
            
            # Variables for selection
            self.selection_start = None
            self.selection_rect = None
            
        except Exception as e:
            self.update_status(f"Error creating overlay: {e}")
            self.root.deiconify()
            
    def start_selection(self, event):
        """Start drawing selection rectangle"""
        self.selection_start = (event.x, event.y)
        
    def update_selection(self, event):
        """Update selection rectangle while dragging"""
        if self.selection_start:
            # Remove previous rectangle
            if self.selection_rect:
                self.selection_canvas.delete(self.selection_rect)
            
            # Draw new rectangle
            self.selection_rect = self.selection_canvas.create_rectangle(
                self.selection_start[0], self.selection_start[1],
                event.x, event.y,
                outline='red', width=3, fill='red', stipple='gray50'
            )
            
    def end_selection(self, event):
        """End selection dragging"""
        if self.selection_start:
            # Calculate final coordinates
            x1, y1 = self.selection_start
            x2, y2 = event.x, event.y
            
            # Ensure positive width and height
            x = min(x1, x2)
            y = min(y1, y2)
            width = abs(x2 - x1)
            height = abs(y2 - y1)
            
            # Store the selection
            self.selection_coords = (x, y, width, height)
            
    def confirm_selection(self, event=None):
        """Confirm the selected area"""
        if hasattr(self, 'selection_coords'):
            self.detection_region = self.selection_coords
            self.area_label.config(text=f"Area: {self.detection_region}")
            self.update_status("Area selected. Now test red detection.")
            
        # Clean up
        self.selection_window.destroy()
        self.root.deiconify()  # Show main window again
        
    def cancel_selection(self, event=None):
        """Cancel area selection"""
        self.selection_window.destroy()
        self.root.deiconify()  # Show main window again
        self.update_status("Area selection cancelled.")
        
    def test_red_detection(self):
        """Test red detection in the selected area"""
        if not self.detection_region:
            messagebox.showerror("Error", "Please select a detection area first")
            return
            
        try:
            # Update settings from UI
            self.min_red_pixels = int(self.min_pixels_var.get())
            
            # Take screenshot of the selected area
            img_bgr = self.grab_region(self.detection_region)
            if img_bgr is None:
                self.update_status("Unable to capture detection area.")
                return

            # Count red pixels using exact color matching
            red_pixels, pixel_scale = self.count_target_exact(img_bgr)
            threshold = self._clamped_threshold(pixel_scale, self.detection_region)
            
            self.test_label.config(text=f"Found {red_pixels} target red pixels (threshold {threshold})")
            
            if red_pixels >= threshold:
                self.update_status("Red detection working. Ready to start.")
            else:
                self.update_status(f"Red test: {red_pixels} pixels needed {threshold}")
            
        except Exception as e:
            self.update_status(f"Error testing red detection: {e}")
            
    def compute_scale_factor(self):
        screen_w, screen_h = pyautogui.size()
        try:
            with mss.mss() as temp_sct:
                monitor = temp_sct.monitors[1]
                mss_w = monitor.get("width", screen_w)
                mss_h = monitor.get("height", screen_h)
        except Exception:
            mss_w, mss_h = screen_w, screen_h

        if screen_w == 0 or screen_h == 0:
            self.pixel_scale_x = 1.0
            self.pixel_scale_y = 1.0
        else:
            self.pixel_scale_x = mss_w / screen_w
            self.pixel_scale_y = mss_h / screen_h

    def grab_region(self, region):
        """Grab a region of the screen using MSS and return a BGR image"""
        if not region:
            return None

        if self.pixel_scale_x is None or self.pixel_scale_y is None:
            self.compute_scale_factor()

        x, y, w, h = region
        if w <= 0 or h <= 0:
            return None

        left = int(round(x * self.pixel_scale_x))
        top = int(round(y * self.pixel_scale_y))
        width = max(1, int(round(w * self.pixel_scale_x)))
        height = max(1, int(round(h * self.pixel_scale_y)))

        monitor = {
            "left": left,
            "top": top,
            "width": width,
            "height": height,
        }

        try:
            shot = self.sct.grab(monitor)
        except Exception as exc:
            if not self.permission_warning_shown:
                self.permission_warning_shown = True
                self.ui(
                    messagebox.showwarning,
                    "Enable Permissions",
                    "Screen capture failed. Please grant Screen Recording and Accessibility permissions "
                    "in System Settings → Privacy & Security.",
                )
                print(f"Screen capture warning: {exc}")
            return None

        img = np.frombuffer(shot.rgb, dtype=np.uint8).reshape(shot.height, shot.width, 3)
        return img[:, :, ::-1]

    def get_hsv_thresholds(self):
        tol = max(0.0, min(100.0, float(self.tolerance_var.get())))
        s_floor = int(80 + (160 - 80) * (tol / 100.0))
        v_floor = int(80 + (160 - 80) * (tol / 100.0))
        lower1 = np.array([0, s_floor, v_floor], dtype=np.uint8)
        upper1 = np.array([10, 255, 255], dtype=np.uint8)
        lower2 = np.array([170, s_floor, v_floor], dtype=np.uint8)
        upper2 = np.array([180, 255, 255], dtype=np.uint8)
        return lower1, upper1, lower2, upper2

    def count_red_hsv(self, img_bgr):
        """Count red pixels using HSV thresholding"""
        if img_bgr is None or img_bgr.size == 0:
            return 0, 1.0

        height, width = img_bgr.shape[:2]
        if height > 1 and width > 1:
            img_small = cv2.resize(img_bgr, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
            pixel_scale = 0.25
        else:
            img_small = img_bgr
            pixel_scale = 1.0

        red_channel = img_small[:, :, 2]
        if int(red_channel.mean()) < 20 and int(red_channel.max()) < 80:
            return 0, pixel_scale

        hsv = cv2.cvtColor(img_small, cv2.COLOR_BGR2HSV)

        lower1, upper1, lower2, upper2 = self.get_hsv_thresholds()

        mask1 = cv2.inRange(hsv, lower1, upper1)
        mask2 = cv2.inRange(hsv, lower2, upper2)
        mask = cv2.bitwise_or(mask1, mask2)

        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, self.hsv_kernel, iterations=1)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, self.hsv_kernel, iterations=1)

        return int(cv2.countNonZero(mask)), pixel_scale

    def hex_to_bgr(self, hx: str):
        hx = hx.lstrip("#")
        r = int(hx[0:2], 16)
        g = int(hx[2:4], 16)
        b = int(hx[4:6], 16)
        return np.array([b, g, r], dtype=np.uint8)

    def get_exact_tol(self) -> int:
        value = max(0.0, min(100.0, float(self.tolerance_var.get())))
        t = value / 100.0
        eased = t * t
        tol = 40 - int(round(34 * eased))
        return max(1, tol)

    def count_target_exact(self, img_bgr):
        """Count pixels that match target reds within tolerance"""
        if img_bgr is None or img_bgr.size == 0:
            return 0, 1.0

        height, width = img_bgr.shape[:2]
        if height > 1 and width > 1:
            img_small = cv2.resize(img_bgr, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
            pixel_scale = 0.25
        else:
            img_small = img_bgr
            pixel_scale = 1.0

        if int(img_small[:, :, 2].max()) < 80:
            return 0, pixel_scale

        tol = self.get_exact_tol()
        targets = self.target_bgr_i16.reshape(-1, 1, 1, 3)
        img = img_small[None, ...].astype(np.int16)

        diff = np.abs(img - targets)
        within = (diff <= tol).all(axis=3)
        mask = within.any(axis=0)

        count_raw = int(mask.sum())
        if count_raw < 8:
            return count_raw, pixel_scale

        mask_uint = mask.astype(np.uint8) * 255
        kernel = self.hsv_kernel
        mask_uint = cv2.morphologyEx(mask_uint, cv2.MORPH_OPEN, kernel, iterations=1)
        mask_uint = cv2.morphologyEx(mask_uint, cv2.MORPH_CLOSE, kernel, iterations=1)

        return int(cv2.countNonZero(mask_uint)), pixel_scale

    def _clamped_threshold(self, pixel_scale, region):
        base = max(5, int(self.min_red_pixels * pixel_scale))
        if region:
            _, _, w, h = region
            max_px = max(1, int((w * h) * 0.30))
            return min(base, max_px)
        return base

    def update_tolerance_label(self):
        value = int(round(float(self.tolerance_var.get())))
        if value <= 33:
            descriptor = "Loose"
        elif value >= 67:
            descriptor = "Strict"
        else:
            descriptor = "Balanced"
        self.tolerance_label.config(text=f"{descriptor} ({value})")
        if hasattr(self, "test_label") and not self.is_running:
            self.test_label.config(text="Click 'Test Red Detection' to check")

    def get_mode_intervals(self):
        return self.energy_modes.get(self.mode_var.get(), self.energy_modes["Balanced"])

    def update_mode_hint(self):
        intervals = self.get_mode_intervals()
        hint = (
            f"fast {intervals['fast']:.2f}s • "
            f"slow {intervals['slow']:.2f}s • "
            f"idle {intervals['idle']:.2f}s"
        )
        if hasattr(self, "mode_hint_label"):
            self.mode_hint_label.config(text=hint)

    def ui(self, fn, *args, **kwargs):
        if self.root and self.root.winfo_exists():
            self.root.after(0, lambda: fn(*args, **kwargs))

    def _quartz_click_once_safe(self) -> bool:
        try:
            location = CGEventGetLocation(CGEventCreate(None))
            down = CGEventCreateMouseEvent(None, kCGEventRightMouseDown, location, kCGMouseButtonRight)
            CGEventPost(kCGHIDEventTap, down)
            time.sleep(0.008)
        except Exception as exc:
            print(f"quartz down failed: {exc}")
            try:
                up = CGEventCreateMouseEvent(
                    None,
                    kCGEventRightMouseUp,
                    CGEventGetLocation(CGEventCreate(None)),
                    kCGMouseButtonRight,
                )
                CGEventPost(kCGHIDEventTap, up)
            except Exception as exc2:
                print(f"quartz recovery up failed: {exc2}")
            return False
        try:
            up = CGEventCreateMouseEvent(None, kCGEventRightMouseUp, location, kCGMouseButtonRight)
            CGEventPost(kCGHIDEventTap, up)
            return True
        except Exception as exc:
            print(f"quartz up failed: {exc}")
            try:
                time.sleep(0.006)
                up_retry = CGEventCreateMouseEvent(
                    None,
                    kCGEventRightMouseUp,
                    CGEventGetLocation(CGEventCreate(None)),
                    kCGMouseButtonRight,
                )
                CGEventPost(kCGHIDEventTap, up_retry)
                return True
            except Exception as exc2:
                print(f"quartz up retry failed: {exc2}")
                return False

    def _click_once_with(self, path: str) -> bool:
        if path == "quartz":
            return self._quartz_click_once_safe()
        try:
            pyautogui.mouseDown(button='right')
            time.sleep(0.010)
            pyautogui.mouseUp(button='right')
            return True
        except Exception as exc:
            print(f"pyautogui click failed: {exc}")
            return False

    def _emit_click(self, path: str) -> bool:
        with self._click_gate_lock:
            now = time.monotonic()
            if now - self._last_click_ts < self._min_click_gap:
                return False
            ok = self._click_once_with(path)
            self._last_click_ts = time.monotonic()
            return ok
            
    def update_status(self, message):
        self.ui(self.status_label.config, text=message)
        
    def update_count(self):
        self.ui(self.count_label.config, text=f"Catches detected: {self.count}")
        
    def trigger_macro(self):
        """Execute the fishing macro with two right clicks, safely."""

        def run_macro():
            if not self.macro_lock.acquire(blocking=False):
                return
            self.macro_running = True
            try:
                path = "quartz" if self.quartz_enabled else "pyautogui"

                time.sleep(0.20)
                ok1 = self._emit_click(path)

                time.sleep(0.22 + np.random.uniform(0.0, 0.05))

                ok2 = self._emit_click(path)

                if path == "quartz" and not (ok1 and ok2):
                    self.quartz_enabled = False
            except Exception as e:
                print(f"Macro error: {e}")
            finally:
                self.macro_running = False
                try:
                    self.macro_lock.release()
                except Exception:
                    pass

        macro_thread = threading.Thread(target=run_macro, daemon=True)
        macro_thread.start()
        
    def start_detection(self):
        if not self.detection_region:
            messagebox.showerror("Error", "Please select detection area first")
            return
            
        try:
            self.min_red_pixels = int(self.min_pixels_var.get())
        except ValueError:
            messagebox.showerror("Error", "Please enter a valid number for min pixels")
            return
            
        self.is_running = True
        self.macro_running = False  # Reset macro flag
        self.last_detection_time = None  # Reset failsafe timer
        self.start_button.config(state="disabled")
        self.stop_button.config(state="normal")
        self.reset_button.config(state="normal")
        
        # Start detection in separate thread
        self.detector_thread = threading.Thread(target=self.run_detection)
        self.detector_thread.daemon = True
        self.detector_thread.start()
        
    def run_detection(self):
        try:
            self.update_status("Monitoring for red exclamation mark...")

            interval = self.get_mode_intervals()["slow"]
            last_hit = time.monotonic()

            while self.is_running:
                intervals = self.get_mode_intervals()
                fast_interval = intervals["fast"]
                slow_interval = intervals["slow"]
                idle_interval = intervals["idle"]

                t0 = time.monotonic()

                img_bgr = self.grab_region(self.detection_region)

                if self.detect_red_exclamation(img_bgr) and not self.macro_running:
                    self.count += 1
                    self.update_count()
                    self.last_detection_time = time.time()
                    last_hit = t0
                    self.macro_running = True
                    self.trigger_macro()
                    interval = fast_interval
                else:
                    dt = t0 - last_hit
                    if dt > 3.0:
                        interval = idle_interval
                    elif dt > 1.0:
                        interval = slow_interval

                now = time.time()
                if (self.last_detection_time is None or
                    (now - self.last_detection_time) > self.failsafe_interval):
                    if not self.macro_running:
                        path = "quartz" if self.quartz_enabled else "pyautogui"
                        self._emit_click(path)
                        self.last_detection_time = now

                spent = time.monotonic() - t0
                to_sleep = max(0.0, interval - spent)
                time.sleep(to_sleep)

        except Exception as e:
            self.update_status(f"Error: {str(e)}")
            self.stop_detection()
            
    def detect_red_exclamation(self, img_bgr):
        """Return True when red pixels exceed the adaptive threshold"""
        if img_bgr is None:
            return False
        red_pixels, pixel_scale = self.count_target_exact(img_bgr)
        threshold = self._clamped_threshold(pixel_scale, self.detection_region)
        return red_pixels >= threshold
        
    def stop_detection(self):
        self.is_running = False
        self.ui(self.start_button.config, state="normal")
        self.ui(self.stop_button.config, state="disabled")
        self.update_status("Detection stopped")
        
    def reset_count(self):
        self.count = 0
        self.update_count()
        self.update_status("Count reset")

def main():
    root = tk.Tk()
    app = SkyblockFishingDetector(root)
    def on_close():
        app.is_running = False
        try:
            app.sct.close()
        except Exception:
            pass
        root.destroy()

    root.protocol("WM_DELETE_WINDOW", on_close)
    root.mainloop()

if __name__ == "__main__":
    main()
