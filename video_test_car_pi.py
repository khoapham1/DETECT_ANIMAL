"""
video_test_car_pi.py  —  Chạy trên Raspberry Pi 5
====================================================
Inference bằng ONNX Runtime (không cần ultralytics).
Nhẹ hơn, khởi động nhanh hơn, phù hợp ARM Cortex-A76.

Cài đặt trên Pi:
    pip install onnxruntime opencv-python numpy

Chạy:
    python video_test_car_pi.py                   # camera index 0
    python video_test_car_pi.py --camera 1
    python video_test_car_pi.py --video 6.mp4

Keys:
    t  — toggle detection ON / OFF
    q  — quit
"""

import argparse
import threading
import time

import cv2
import numpy as np

# ===================== CONFIG =====================
# Đường dẫn đến file INT8 đã export từ export_onnx.py
ONNX_MODEL   = "yolo26n_int8.onnx"   # copy file này sang Pi cùng thư mục
IMG_SIZE     = 320                    # phải khớp với lúc export
CAR_CLASS_ID = 2                      # COCO: 2 = car
CONF_THRESH  = 0.45
IOU_THRESH   = 0.45                   # NMS IoU threshold

# Số luồng CPU dùng cho ONNX Runtime (Pi 5 có 4 nhân)
ORT_THREADS  = 4

horizontal_res = 480
vertical_res   = 480

# ===================== GLOBAL CAMERA STATE =====================
_latest_frame_lock = threading.Lock()
_latest_frame      = None    # lưu BGR frame trực tiếp (không encode JPEG để tiết kiệm CPU)
_usb_cam           = None
_camera_thread     = None
_camera_running    = False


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
    """
    Thread riêng: đọc frame liên tục, lưu vào buffer.
    Main thread lấy frame mới nhất bất cứ lúc nào.
    Trên Pi dùng BGR frame trực tiếp (không JPEG) để tiết kiệm CPU.
    """
    global _latest_frame, _camera_running, _usb_cam

    while _camera_running and _usb_cam:
        try:
            ret, frame = _usb_cam.read()
            if not ret:
                _usb_cam.set(cv2.CAP_PROP_POS_FRAMES, 0)
                time.sleep(0.05)
                continue
            with _latest_frame_lock:
                _latest_frame = frame
            time.sleep(0.033)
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
        return _latest_frame.copy() if _latest_frame is not None else None


# ===================== ONNX INFERENCE =====================
def load_onnx(model_path):
    """Nạp ONNX Runtime session với tối ưu cho CPU ARM."""
    try:
        import onnxruntime as ort

        opts = ort.SessionOptions()
        opts.intra_op_num_threads  = ORT_THREADS   # dùng đủ 4 nhân Pi 5
        opts.inter_op_num_threads  = 1
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

        sess = ort.InferenceSession(
            model_path,
            sess_options = opts,
            providers    = ["CPUExecutionProvider"],
        )
        inp_name  = sess.get_inputs()[0].name
        inp_shape = sess.get_inputs()[0].shape   # [1, 3, H, W]
        print(f"ONNX loaded: {model_path}")
        print(f"  Input : {inp_name}  shape={inp_shape}")
        return sess, inp_name
    except Exception as e:
        print(f"Failed to load ONNX: {e}")
        return None, None


def preprocess(frame, size):
    """
    BGR frame → float32 tensor [1, 3, size, size] trong khoảng [0, 1].
    Giữ tỉ lệ (letterbox) để không méo hình.
    Trả về tensor + thông số scale/pad để đưa bbox về tọa độ gốc.
    """
    h0, w0 = frame.shape[:2]
    scale = size / max(h0, w0)          # scale để cạnh dài = size
    new_w = int(w0 * scale)
    new_h = int(h0 * scale)
    resized = cv2.resize(frame, (new_w, new_h), interpolation=cv2.INTER_LINEAR)

    # Padding về đúng size × size
    canvas = np.full((size, size, 3), 114, dtype=np.uint8)
    pad_top  = (size - new_h) // 2
    pad_left = (size - new_w) // 2
    canvas[pad_top:pad_top+new_h, pad_left:pad_left+new_w] = resized

    # BGR → RGB → CHW → float32 → thêm batch dim
    img = canvas[:, :, ::-1].transpose(2, 0, 1).astype(np.float32) / 255.0
    tensor = np.expand_dims(img, axis=0)  # [1, 3, size, size]

    return tensor, scale, pad_left, pad_top


_postprocess_printed = False

def postprocess(outputs, scale, pad_left, pad_top, frame_w, frame_h,
                conf_thresh, iou_thresh):
    """
    outputs: raw output từ ONNX.
    Hỗ trợ cả YOLOv8 (4+C, không có objectness) và YOLOv5 (5+C, có objectness).
    Trả về list (x1, y1, x2, y2, conf) đã đưa về tọa độ frame gốc.
    """
    global _postprocess_printed
    pred = outputs[0]               # [1, 4+C, N] hoặc [1, N, 4+C]

    # YOLOv8 export: shape [1, 4+C, N] → transpose về [1, N, 4+C]
    if pred.ndim == 3 and pred.shape[1] < pred.shape[2]:
        pred = pred.transpose(0, 2, 1)

    pred = pred[0]  # [N, 4+C] hoặc [N, 5+C]

    if not _postprocess_printed:
        print(f"[DEBUG] model output shape after transpose: {pred.shape}")
        _postprocess_printed = True

    n_cols = pred.shape[1]
    # YOLOv8: 4 bbox + 80 classes = 84 (không có objectness)
    # YOLOv5: 4 bbox + 1 obj + 80 classes = 85
    if n_cols % 5 != 0:  # YOLOv8 format: 4 + num_classes
        class_conf = pred[:, 4:]   # [N, num_classes]
        cls_ids    = class_conf.argmax(axis=1)
        scores     = class_conf.max(axis=1)
    else:               # YOLOv5 format: 4 + 1 + num_classes
        obj_conf   = pred[:, 4]
        class_conf = pred[:, 5:]
        cls_ids    = class_conf.argmax(axis=1)
        scores     = obj_conf * class_conf.max(axis=1)

    # Lọc theo class car và confidence
    mask = (cls_ids == CAR_CLASS_ID) & (scores >= conf_thresh)
    boxes  = pred[mask, :4]    # cx, cy, w, h (normalized to IMG_SIZE)
    scores = scores[mask]

    if len(boxes) == 0:
        return []

    # cx,cy,w,h → x1,y1,x2,y2 (trong không gian IMG_SIZE × IMG_SIZE)
    cx, cy, bw, bh = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
    x1 = cx - bw / 2;  y1 = cy - bh / 2
    x2 = cx + bw / 2;  y2 = cy + bh / 2

    # Đưa về tọa độ frame gốc: trừ padding, chia scale
    x1 = ((x1 - pad_left) / scale).clip(0, frame_w)
    y1 = ((y1 - pad_top)  / scale).clip(0, frame_h)
    x2 = ((x2 - pad_left) / scale).clip(0, frame_w)
    y2 = ((y2 - pad_top)  / scale).clip(0, frame_h)

    boxes_xyxy = np.stack([x1, y1, x2, y2], axis=1).astype(int)

    # NMS bằng OpenCV
    indices = cv2.dnn.NMSBoxes(
        bboxes     = boxes_xyxy.tolist(),
        scores     = scores.tolist(),
        score_threshold = conf_thresh,
        nms_threshold   = iou_thresh,
    )
    if len(indices) == 0:
        return []

    indices = indices.flatten()
    return [(boxes_xyxy[i, 0], boxes_xyxy[i, 1],
             boxes_xyxy[i, 2], boxes_xyxy[i, 3],
             float(scores[i])) for i in indices]


# ===================== DRAWING =====================
def draw_detections(frame, cars):
    for (x1, y1, x2, y2, conf) in cars:
        color = (0, 220, 60)
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        label = f"car {conf:.2f}"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
        cv2.rectangle(frame, (x1, y1 - th - 6), (x1 + tw + 4, y1), color, -1)
        cv2.putText(frame, label, (x1 + 2, y1 - 4),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 2)
    return frame


def draw_hud(frame, detecting, car_count, fps):
    w = frame.shape[1]
    cv2.rectangle(frame, (0, 0), (w, 34), (20, 20, 20), -1)
    if detecting:
        txt   = f"DETECT: ON  | Cars: {car_count} | FPS: {fps:.1f}  [T=toggle Q=quit]"
        color = (0, 220, 60)
    else:
        txt   = "DETECT: OFF  [T=toggle  Q=quit]"
        color = (100, 100, 100)
    cv2.putText(frame, txt, (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.58, color, 2)
    return frame


# ===================== MAIN LOOP =====================
def main(camera_index=0, video_path=None):
    # Nạp ONNX model
    sess, inp_name = load_onnx(ONNX_MODEL)
    if sess is None:
        print("Không thể tiếp tục khi thiếu model ONNX.")
        return

    # Mở nguồn video
    if video_path:
        start_video(video_path)
    else:
        start_camera(camera_index)

    detecting  = False
    car_count  = 0
    fps        = 0.0
    frame_cnt  = 0
    fps_timer  = time.time()

    print("\nControls:  T = toggle detection   Q = quit\n")

    try:
        while True:
            frame = get_lastest_frame()
            if frame is None:
                time.sleep(0.01)
                continue

            h0, w0 = frame.shape[:2]

            if detecting:
                # Tiền xử lý → inference → hậu xử lý
                tensor, scale, pl, pt = preprocess(frame, IMG_SIZE)
                outputs = sess.run(None, {inp_name: tensor})
                cars    = postprocess(outputs, scale, pl, pt, w0, h0,
                                      CONF_THRESH, IOU_THRESH)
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

            draw_hud(frame, detecting, car_count, fps)
            cv2.imshow("Car Detection  [Pi 5 ONNX]", frame)

            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            elif key == ord('t'):
                detecting = not detecting
                print("Detection:", "ON" if detecting else "OFF")

    finally:
        stop_camera()
        cv2.destroyAllWindows()


# ===================== ENTRY POINT =====================
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="YOLO ONNX car detection for Pi 5")
    src = parser.add_mutually_exclusive_group()
    src.add_argument("--camera", type=int, default=0)
    src.add_argument("--video",  type=str, default=None)
    args = parser.parse_args()

    main(camera_index=args.camera, video_path=args.video)
