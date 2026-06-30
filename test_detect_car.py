"""
video_test_car.py
-----------------
Test YOLOv8n car detection on a webcam or video file.

Usage:
    python video_test_car.py                  # camera index 0
    python video_test_car.py --camera 1       # camera index 1
    python video_test_car.py --video path.mp4 # video file

Keys:
    t   -- toggle car detection ON / OFF
    q   -- quit
"""

import argparse
import os
import threading
import time

# Force X11 backend — RPi5 Wayland is not bundled with the cv2 Qt plugins
os.environ.setdefault("QT_QPA_PLATFORM", "xcb")

import cv2
import numpy as np

# ===================== CONFIG =====================
YOLO_MODEL_PATH = r"/home/pi/hailo-rpi5-examples/basic_pipelines/Car_detection/yolo26n_ncnn_model" 
CAR_CLASS_IDS   = {2,7}      # COCO class 2 = car
YOLO_CONF       = 0.25     # confidence threshold

horizontal_res = 480
vertical_res   = 480

# Camera calibration (optional)
USE_UNDISTORT = False
try:
    CAMERA_MATRIX = np.load("camera_matrix_logitech.npy")
    DIST_COEFF    = np.load("dist_coeff_logitech.npy")
    USE_UNDISTORT = True
    print("Camera calibration loaded")
except Exception:
    CAMERA_MATRIX = None
    DIST_COEFF    = None

video_path = r"/home/pi/hailo-rpi5-examples/basic_pipelines/Car_detection/6.mp4"

# ===================== GLOBAL CAMERA STATE =====================
_latest_frame_lock = threading.Lock()
_latest_frame_jpeg = None
_usb_cam           = None

_camera_thread     = None
_camera_running    = False
_undistort_map1    = None
_undistort_map2    = None


# ===================== CAMERA FUNCTIONS =====================
def start_camera(camera_index=0):
    global _usb_cam, _camera_running, _camera_thread
    if _camera_running:
        return
    try:
        _usb_cam = cv2.VideoCapture(camera_index)
        _usb_cam.set(cv2.CAP_PROP_FRAME_WIDTH,  horizontal_res)
        _usb_cam.set(cv2.CAP_PROP_FRAME_HEIGHT, vertical_res)
        _usb_cam.set(cv2.CAP_PROP_FPS, 30)
        if not _usb_cam.isOpened():
            raise RuntimeError("Cannot open USB camera")
        _camera_running = True
        _camera_thread  = threading.Thread(target=_camera_loop, daemon=True)
        _camera_thread.start()
        print("USB camera started")
    except Exception as e:
        print("Failed to start USB camera:", e)


def start_video(video_path):
    """Open a video file instead of a live camera."""
    global _usb_cam, _camera_running, _camera_thread
    if _camera_running:
        return
    try:
        _usb_cam = cv2.VideoCapture(video_path)
        if not _usb_cam.isOpened():
            raise RuntimeError(f"Cannot open video: {video_path}")
        _camera_running = True
        _camera_thread  = threading.Thread(target=_camera_loop, daemon=True)
        _camera_thread.start()
        print(f"Video opened: {video_path}")
    except Exception as e:
        print("Failed to open video:", e)


def _camera_loop():
    """Background thread: reads frames, optionally undistorts, stores as JPEG."""
    global _latest_frame_jpeg, _camera_running, _usb_cam
    global _undistort_map1, _undistort_map2

    while _camera_running and _usb_cam:
        try:
            ret, frame = _usb_cam.read()
            if not ret:
                # End of video file -> loop back to beginning
                _usb_cam.set(cv2.CAP_PROP_POS_FRAMES, 0)
                time.sleep(0.05)
                continue

            # Optional lens undistortion
            if USE_UNDISTORT and CAMERA_MATRIX is not None:
                if _undistort_map1 is None:
                    h, w = frame.shape[:2]
                    new_mtx, _ = cv2.getOptimalNewCameraMatrix(
                        CAMERA_MATRIX, DIST_COEFF, (w, h), alpha=0)
                    _undistort_map1, _undistort_map2 = cv2.initUndistortRectifyMap(
                        CAMERA_MATRIX, DIST_COEFF, None, new_mtx, (w, h), cv2.CV_16SC2)
                frame = cv2.remap(frame, _undistort_map1, _undistort_map2, cv2.INTER_LINEAR)

            ret, jpeg = cv2.imencode('.jpg', frame,
                [int(cv2.IMWRITE_JPEG_QUALITY), 85, int(cv2.IMWRITE_JPEG_OPTIMIZE), 1])
            if ret:
                with _latest_frame_lock:
                    _latest_frame_jpeg = jpeg.tobytes()

            time.sleep(0.033)   # ~30 fps capture rate

        except Exception as e:
            print("Camera loop error:", e)
            time.sleep(0.1)


def stop_camera():
    global _usb_cam, _camera_running, _camera_thread
    _camera_running = False
    if _camera_thread:
        _camera_thread.join(timeout=2.0)
        _camera_thread = None
    if _usb_cam:
        try:
            _usb_cam.release()
            _usb_cam = None
        except Exception as e:
            print("Error releasing camera:", e)
    print("Camera stopped")


def get_lastest_frame():
    with _latest_frame_lock:
        return _latest_frame_jpeg


# ===================== YOLO DETECTION =====================
def load_yolo(model_path):
    try:
        from ultralytics import YOLO
        model = YOLO(model_path)
        print(f"YOLO loaded: {model_path}")
        return model
    except Exception as e:
        print(f"Failed to load YOLO: {e}")
        return None


def run_detection(model, frame):
    """Run YOLOv26 inference, return list of (x1, y1, x2, y2, conf) for cars."""
    results = model.predict(
        frame,
        conf=YOLO_CONF,
        classes=list(CAR_CLASS_IDS),
        verbose=False,
    )[0]

    cars = []
    for box in results.boxes:
        if int(box.cls[0]) not in CAR_CLASS_IDS:
            continue
        x1, y1, x2, y2 = map(int, box.xyxy[0].tolist()) # tạo độ góc top-left và bottom-right
        conf = float(box.conf[0])
        cars.append((x1, y1, x2, y2, conf))
        print(f"Detected car: ({x1}, {y1}), ({x2}, {y2}), conf={conf:.2f}")
    return cars


# ===================== DRAWING =====================
def draw_detections(frame, cars):
    """Draw green bounding boxes with confidence labels."""
    for (x1, y1, x2, y2, conf) in cars:
        color = (0, 220, 60)
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        label = f"car {conf:.2f}"
        # Fill a small rect behind the text so it's readable on any background
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
        cv2.rectangle(frame, (x1, y1 - th - 6), (x1 + tw + 4, y1), color, -1)
        cv2.putText(frame, label, (x1 + 2, y1 - 4),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 2)
    return frame


def draw_hud(frame, detecting, car_count, fps=0.0, model_name=""):
    """Overlay status bar at the top of the frame."""
    w = frame.shape[1]
    cv2.rectangle(frame, (0, 0), (w, 34), (20, 20, 20), -1)

    if detecting:
        status_text  = f"DETECT: ON  FPS:{fps:.1f}  Cars:{car_count}   [T=toggle Q=quit]"
        status_color = (0, 220, 60)
    else:
        status_text  = "DETECT: OFF  [T=toggle  Q=quit]"
        status_color = (100, 100, 100)

    cv2.putText(frame, status_text, (8, 24),
                cv2.FONT_HERSHEY_SIMPLEX, 0.58, status_color, 2)

    # Tên model ở góc phải
    if model_name:
        (tw, _), _ = cv2.getTextSize(model_name, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
        cv2.putText(frame, model_name, (w - tw - 6, 24),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (180, 180, 180), 1)
    return frame


# ===================== MAIN LOOP =====================
def main(camera_index=0, video_path=None, model_path=YOLO_MODEL_PATH):
    # 1. Load model (.pt hoặc .onnx đều được)
    model = load_yolo(model_path)
    if model is None:
        print("Cannot continue without YOLO model.")
        return

    model_name = model_path.split("\\")[-1].split("/")[-1]  # chỉ lấy tên file

    # 2. Mở nguồn video
    if video_path:
        start_video(video_path)
    else:
        start_camera(camera_index)

    # 3. State
    detecting  = False
    car_count  = 0
    fps        = 0.0
    frame_cnt  = 0
    fps_timer  = time.time()
    print(f"\nModel: {model_path}")
    print("Controls:  T = toggle detection   Q = quit\n")

    try:
        while True:
            frame_jpeg = get_lastest_frame()
            if frame_jpeg is None:
                time.sleep(0.01)
                continue

            nparr = np.frombuffer(frame_jpeg, np.uint8) #chuyển đổi jpeg -> mảng 1D
            frame = cv2.imdecode(nparr, cv2.IMREAD_COLOR) # đọc giá trị các kênh màu Blue-Green_RED
            if frame is None:
                continue

            if detecting:
                cars = run_detection(model, frame)
                car_count = len(cars)
                draw_detections(frame, cars)
            else:
                car_count = 0

            # Tính FPS
            frame_cnt += 1
            now = time.time()
            if now - fps_timer >= 1.0:
                fps       = frame_cnt / (now - fps_timer)
                frame_cnt = 0
                fps_timer = now

            draw_hud(frame, detecting, car_count, fps, model_name)
            cv2.imshow("Car Detection Test", frame)

            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            elif key == ord('t'):
                detecting = not detecting
                print(f"Detection: {'ON' if detecting else 'OFF'}")

    finally:
        stop_camera()
        cv2.destroyAllWindows()


# ===================== ENTRY POINT =====================
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="YOLO car detection test (.pt or .onnx)")
    src = parser.add_mutually_exclusive_group()
    src.add_argument("--camera", type=int, default=None,
                     help="Camera index (default: 0)")
    src.add_argument("--video",  type=str, default=video_path,
                     help="Path to a video file")
    parser.add_argument("--model", type=str, default=YOLO_MODEL_PATH,
                        help="Model path: .pt or .onnx")
    args = parser.parse_args()

    main(camera_index=args.camera, video_path=args.video, model_path=args.model)


