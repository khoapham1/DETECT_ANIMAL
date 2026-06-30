
import time
import math
import threading
import numpy as np
import cv2
import os

from dronekit import connect, VehicleMode, LocationGlobalRelative
from pymavlink import mavutil
import requests

try:
    from ultralytics import YOLO
    YOLO_AVAILABLE = True
except ImportError:
    YOLO_AVAILABLE = False
    print("⚠️ ultralytics not available. Install: pip install ultralytics")

# ===================== CAR DETECTION CONSTANTS =====================
CAR_CLASS_IDS   = {2}          # COCO: 2=car; add 5=bus, 7=truck if needed
CAR_CLASS_NAMES = {2: 'car', 5: 'bus', 7: 'truck'}
YOLO_MODEL_PATH = os.getenv("YOLO_MODEL_PATH", "yolo26n_ncnn_model")
YOLO_CONF       = float(os.getenv("YOLO_CONF",  "0.25"))

CAR_SAVE_DIR     = os.getenv("CAR_SAVE_DIR", "car_detections")

# IoU threshold for within-frame tracking
CAR_IOU_MATCH_TH   = 0.35
CAR_TRACK_MAX_MISS = 12

# ===================== CAMERA CALIBRATION =====================
try:
    CAMERA_MATRIX = np.load("camera_matrix_gpt.npy")
    DIST_COEFF    = np.load("dist_coeff_gpt.npy")
    USE_UNDISTORT = True
    print("✅ Loaded camera calibration matrices")
except Exception:
    CAMERA_MATRIX = None
    DIST_COEFF    = None
    USE_UNDISTORT = False

HFOV_DEG = float(os.getenv("CAMERA_HFOV_DEG", "70.42"))
VFOV_DEG = float(os.getenv("CAMERA_VFOV_DEG", "43.3"))

_undistort_map1 = None
_undistort_map2 = None

# ===================== CAMERA =====================
horizontal_res = 640
vertical_res   = 480

_latest_frame_lock = threading.Lock()
_latest_frame_jpeg = None
_usb_cam        = None
_camera_thread  = None
_camera_running = False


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
        print("✅ USB camera started")
    except Exception as e:
        print("❌ Failed to start USB camera:", e)


def _camera_loop():
    global _latest_frame_jpeg, _camera_running, _usb_cam
    global _undistort_map1, _undistort_map2
    while _camera_running and _usb_cam:
        try:
            ret, frame = _usb_cam.read()
            if not ret:
                time.sleep(0.05)
                continue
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


def get_lastest_frame():
    with _latest_frame_lock:
        return _latest_frame_jpeg


# ===================== UTILITIES =====================
def compute_iou(box1, box2):
    ix1 = max(box1[0], box2[0]);  iy1 = max(box1[1], box2[1])
    ix2 = min(box1[2], box2[2]);  iy2 = min(box1[3], box2[3])
    if ix2 <= ix1 or iy2 <= iy1:
        return 0.0
    inter = (ix2 - ix1) * (iy2 - iy1)
    a1 = max(1, (box1[2]-box1[0]) * (box1[3]-box1[1]))
    a2 = max(1, (box2[2]-box2[0]) * (box2[3]-box2[1]))
    return inter / float(a1 + a2 - inter)


def pixel_to_gps(drone_lat, drone_lon, drone_alt_m, drone_heading_deg,
                 px, py, frame_w, frame_h, camera_matrix=None):
    """
    Estimate GPS of a ground pixel for a NADIR camera (pointing straight down).
    Image top = drone nose direction. heading_deg: 0=North, 90=East.
    """
    if None in (drone_lat, drone_lon) or (drone_alt_m or 0) < 0.3:
        return None, None
    if camera_matrix is not None and camera_matrix.shape == (3, 3):
        fx = float(camera_matrix[0, 0])
        fy = float(camera_matrix[1, 1])
    else:
        fx = frame_w / (2.0 * math.tan(math.radians(HFOV_DEG / 2.0)))
        fy = frame_h / (2.0 * math.tan(math.radians(VFOV_DEG / 2.0)))
    dx = float(px) - float(frame_w) / 2.0
    dy = float(py) - float(frame_h) / 2.0
    body_forward_m = -dy * float(drone_alt_m) / fy
    body_right_m   =  dx * float(drone_alt_m) / fx
    hr = math.radians(float(drone_heading_deg))
    north_m = body_forward_m * math.cos(hr) - body_right_m * math.sin(hr)
    east_m  = body_forward_m * math.sin(hr) + body_right_m * math.cos(hr)
    car_lat = float(drone_lat) + north_m / 111_320.0
    car_lon = float(drone_lon) + east_m  / (111_320.0 * math.cos(math.radians(float(drone_lat))))
    return car_lat, car_lon


# ===================== DRONE CONTROLLER =====================
class DroneController:
    def __init__(self, connection_str='/dev/ttyAMA0', takeoff_height=4):
        self.connection_str = connection_str
        print(f"Connecting to vehicle on {connection_str}")
        try:
            self.vehicle = connect(
                connection_str, baud=115200, wait_ready=True, timeout=60)
            print("✅ Vehicle connected")
        except Exception as e:
            print(f"❌ Failed to connect: {e}")
            self.vehicle = None

        self._telemetry_lock = threading.Lock()
        self.latest_telemetry = {
            'lat': None, 'lon': None, 'alt': None,
            'mode': None, 'velocity': 0.0,
            'connected': bool(self.vehicle), 'heading': None
        }

        if self.vehicle:
            try:
                self.vehicle.add_attribute_listener(
                    'location.global_frame', self._location_listener)
                self.vehicle.add_attribute_listener(
                    'location.global_relative_frame', self._rel_location_listener)
                self.vehicle.add_attribute_listener('velocity', self._velocity_listener)
                self.vehicle.add_attribute_listener('mode',    self._mode_listener)
                self.vehicle.add_attribute_listener('heading', self._heading_listener)
                self.vehicle.parameters['LAND_SPEED'] = 30
                print("✅ Listeners set")
            except Exception as e:
                print(f"Warning: {e}")

        self.takeoff_height = takeoff_height
        self.flown_path     = []

        # YOLO model
        self._yolo_model = None
        if YOLO_AVAILABLE:
            try:
                self._yolo_model = YOLO(YOLO_MODEL_PATH)
                # Warm-up inference so the NCNN backend loads now, not on first detection request
                dummy = np.zeros((horizontal_res, vertical_res, 3), dtype=np.uint8)
                self._yolo_model.predict(dummy, conf=YOLO_CONF, verbose=False)
                print(f"✅ YOLO loaded: {YOLO_MODEL_PATH}")
            except Exception as e:
                print(f"❌ YOLO load failed: {e}")

        # Detection thread (name kept for server.py compat)
        self.person_thread = None
        self.person_running = False
        self._person_stop_event = threading.Event()

        # Current-frame detections (list of dicts)
        self.detected_cars = []
        # All unique cars found during mission
        self.unique_cars      = []
        self._unique_car_lock = threading.Lock()

        # IOU tracker state
        self._car_tracks        = []
        self._car_track_next_id = 1

        # Maps a track_id to the car_id it was registered as
        self._track_to_car_id = {}

        self.last_detection_time        = 0.0
        self.detection_interval         = 0.05   # seconds between inferences
        self.detection_fps              = 0.0
        self._detection_frame_count     = 0
        self._detection_fps_last_time   = time.time()

        # Current waypoint (kept for goto loop)
        self._current_goto_target = None
        self._current_goto_speed  = 0.7

        os.makedirs(CAR_SAVE_DIR, exist_ok=True)

    # ===================== TELEMETRY LISTENERS =====================
    def _location_listener(self, vehicle, attr_name, value):
        try:
            if not value:
                return
            with self._telemetry_lock:
                self.latest_telemetry['lat'] = float(value.lat) if value.lat is not None else None
                self.latest_telemetry['lon'] = float(value.lon) if value.lon is not None else None
                self.latest_telemetry['connected'] = True
        except Exception as e:
            print("Location listener error:", e)

    def _rel_location_listener(self, vehicle, attr_name, value):
        try:
            if not value:
                return
            with self._telemetry_lock:
                self.latest_telemetry['alt'] = float(value.alt) if value.alt is not None else None
                self.latest_telemetry['connected'] = True
        except Exception as e:
            print("Rel location listener error:", e)

    def _velocity_listener(self, vehicle, attr_name, value):
        try:
            if not value:
                return
            vx, vy, vz = value
            with self._telemetry_lock:
                self.latest_telemetry['velocity'] = math.sqrt(vx**2 + vy**2 + vz**2)
                self.latest_telemetry['connected'] = True
        except Exception as e:
            print("Velocity listener error:", e)

    def _mode_listener(self, vehicle, attr_name, value):
        try:
            with self._telemetry_lock:
                self.latest_telemetry['mode'] = value.name if value else None
                self.latest_telemetry['connected'] = True
        except Exception as e:
            print("Mode listener error:", e)

    def _heading_listener(self, vehicle, attr_name, value):
        try:
            with self._telemetry_lock:
                self.latest_telemetry['heading'] = value
                self.latest_telemetry['connected'] = True
        except Exception as e:
            print("Heading listener error:", e)

    # ===================== CAMERA =====================
    def start_image_stream(self):
        try:
            start_camera()
        except Exception as e:
            print("❌ Failed to start camera:", e)

    def stop_image_stream(self):
        try:
            stop_camera()
        except Exception as e:
            print("❌ Failed to stop camera:", e)

    # ===================== GPS HELPERS =====================
    def _get_drone_pose(self):
        with self._telemetry_lock:
            return (self.latest_telemetry.get('lat'),
                    self.latest_telemetry.get('lon'),
                    self.latest_telemetry.get('alt'),
                    self.latest_telemetry.get('heading'))

    def _estimate_car_gps(self, cx, cy, frame_w, frame_h,
                          lat, lon, alt, heading):
        return pixel_to_gps(lat, lon, alt,
                             heading if heading is not None else 0.0,
                             cx, cy, frame_w, frame_h, CAMERA_MATRIX)

    # ===================== CAR REGISTRY =====================
    def _register_new_car(self, track_id, car_lat, car_lon, crop_img, timestamp):
        """Count a newly tracked car immediately. Saves a crop and returns its car_id."""
        with self._unique_car_lock:
            car_id        = len(self.unique_cars) + 1
            crop_filename = f"car_{car_id:04d}_{int(timestamp)}.jpg"
            crop_path     = os.path.join(CAR_SAVE_DIR, crop_filename)
            try:
                if crop_img is not None and crop_img.size > 0:
                    cv2.imwrite(crop_path, crop_img)
                else:
                    crop_filename = None
            except Exception as e:
                print(f"Crop save error: {e}")
                crop_filename = None

            entry = {'id': car_id, 'lat': car_lat, 'lon': car_lon,
                     'crop_filename': crop_filename, 'timestamp': timestamp}
            self.unique_cars.append(entry)
            self._track_to_car_id[track_id] = car_id
            print(f"🚗 New car #{car_id} (track {track_id})")
            return car_id

    def get_unique_cars(self):
        with self._unique_car_lock:
            return list(self.unique_cars)

    # ===================== IOU TRACKER =====================
    def _update_car_tracks(self, detections, now):
        unmatched = list(range(len(self._car_tracks)))
        for det in detections:
            best_iou, best_ti = 0.0, -1
            for i, track in enumerate(self._car_tracks):
                iou = compute_iou(det['bbox'], track['bbox'])
                if iou > best_iou:
                    best_iou, best_ti = iou, i
            if best_iou >= CAR_IOU_MATCH_TH:
                track = self._car_tracks[best_ti]
                track['bbox']      = det['bbox']
                track['last_seen'] = now
                track['missed']    = 0
                det['track_id']    = track['track_id']
                det['is_new_track'] = False
                if best_ti in unmatched:
                    unmatched.remove(best_ti)
            else:
                nid = self._car_track_next_id
                self._car_track_next_id += 1
                self._car_tracks.append({'track_id': nid, 'bbox': det['bbox'],
                                         'last_seen': now, 'missed': 0})
                det['track_id'] = nid
                det['is_new_track'] = True
        for i in sorted(unmatched, reverse=True):
            self._car_tracks[i]['missed'] += 1
            if self._car_tracks[i]['missed'] > CAR_TRACK_MAX_MISS:
                self._car_tracks.pop(i)

    # ===================== DETECTION STATE RESET =====================
    def _reset_detection_state(self):
        self.detected_cars              = []
        self.last_detection_time        = 0.0
        self.detection_fps              = 0.0
        self._detection_frame_count     = 0
        self._detection_fps_last_time   = time.time()
        self._car_tracks                = []
        self._car_track_next_id         = 1
        self._track_to_car_id           = {}

    def _update_detection_fps(self, now):
        self._detection_frame_count += 1
        elapsed = now - self._detection_fps_last_time
        if elapsed >= 1.0:
            self.detection_fps            = self._detection_frame_count / elapsed
            self._detection_frame_count   = 0
            self._detection_fps_last_time = now

    # ===================== START / STOP (API-compat names) =====================
    def start_person_detection(self):
        """Start car detection. Name kept for server.py compat."""
        if (self.person_thread and self.person_thread.is_alive()
                and not self._person_stop_event.is_set()):
            print("⚠️ Car detection already running")
            return
        self._reset_detection_state()
        self._person_stop_event = threading.Event()
        self.person_running = True
        self.person_thread  = threading.Thread(
            target=self._car_detection_loop,
            args=(self._person_stop_event,),
            daemon=True)
        self.person_thread.start()
        print("✅ Car detection started")

    def stop_person_detection(self):
        self.person_running = False
        self._person_stop_event.set()
        if self.person_thread:
            self.person_thread.join(timeout=2.0)
            self.person_thread = None
        self._reset_detection_state()
        print("Car detection stopped")

    # ===================== DETECTION LOOP =====================
    def _car_detection_loop(self, stop_event=None):
        """YOLOv8n car detection — counts unique cars during reconnaissance."""
        stop_event = stop_event or self._person_stop_event
        if self._yolo_model is None:
            print("❌ YOLO model not loaded")
            return

        NEW_COLOR  = (0, 165, 255)   # orange — new unique car
        SEEN_COLOR = (0, 220,  60)   # green  — already counted

        while not stop_event.is_set():
            try:
                now = time.time()
                if now - self.last_detection_time < self.detection_interval:
                    time.sleep(0.01)
                    continue

                frame_jpeg = get_lastest_frame()
                if frame_jpeg is None:
                    time.sleep(0.01)
                    continue

                nparr    = np.frombuffer(frame_jpeg, np.uint8)
                cv_image = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
                if cv_image is None:
                    time.sleep(0.01)
                    continue

                h, w = cv_image.shape[:2]

                # YOLO inference
                results = self._yolo_model.predict(
                    cv_image,
                    conf=YOLO_CONF,
                    classes=list(CAR_CLASS_IDS),
                    verbose=False,
                )[0]

                car_detections = []
                for box in results.boxes:
                    cls_id = int(box.cls[0])
                    if cls_id not in CAR_CLASS_IDS:
                        continue
                    x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
                    car_detections.append({
                        'bbox':       [x1, y1, x2, y2],
                        'conf':       float(box.conf[0]),
                        'class_name': CAR_CLASS_NAMES.get(cls_id, 'car'),
                        'track_id':   None,
                        'car_id':     None,
                        'is_new':     False,
                        'lat':        None,
                        'lon':        None,
                    })

                # IOU tracking
                self._update_car_tracks(car_detections, now)

                # GPS estimation + counting (count immediately on first sighting of a track)
                drone_lat, drone_lon, drone_alt, drone_heading = self._get_drone_pose()
                new_unique_cars = []

                for det in car_detections:
                    bbox = det['bbox']
                    cx   = (bbox[0] + bbox[2]) // 2
                    cy   = (bbox[1] + bbox[3]) // 2

                    car_lat = car_lon = None
                    if drone_lat and drone_lon:
                        car_lat, car_lon = self._estimate_car_gps(
                            cx, cy, w, h,
                            drone_lat, drone_lon, drone_alt, drone_heading)
                        det['lat'] = car_lat
                        det['lon'] = car_lon

                    if det['is_new_track']:
                        y1b = max(0, bbox[1]);  y2b = min(h, bbox[3])
                        x1b = max(0, bbox[0]);  x2b = min(w, bbox[2])
                        crop = cv_image[y1b:y2b, x1b:x2b]
                        car_id = self._register_new_car(
                            det['track_id'], car_lat, car_lon, crop, now)
                        det['car_id'] = car_id
                        det['is_new'] = True
                        with self._unique_car_lock:
                            info = next(
                                (c for c in self.unique_cars if c['id'] == car_id), None)
                        if info:
                            new_unique_cars.append(info)
                    else:
                        det['car_id'] = self._track_to_car_id.get(det['track_id'])
                        det['is_new'] = False

                # Draw debug overlay
                with self._unique_car_lock:
                    total = len(self.unique_cars)

                for det in car_detections:
                    x1, y1, x2, y2 = det['bbox']
                    color = NEW_COLOR if det.get('is_new') else SEEN_COLOR
                    cv2.rectangle(cv_image, (x1, y1), (x2, y2), color, 2)
                    cid = det.get('car_id')
                    tid = det.get('track_id', '?')
                    lbl = (f"Car#{cid} T{tid} {det['conf']:.2f}"
                           if cid else f"Car T{tid} {det['conf']:.2f}")
                    cv2.putText(cv_image, lbl, (x1, y1-10),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)
                    if det.get('lat') and det.get('lon'):
                        cv2.putText(cv_image,
                            f"{det['lat']:.5f},{det['lon']:.5f}",
                            (x1, y2+16), cv2.FONT_HERSHEY_SIMPLEX, 0.38, color, 1)

                cv2.putText(cv_image,
                    f"Unique:{total}  Frame:{len(car_detections)}  FPS:{self.detection_fps:.1f}",
                    (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)

                try:
                    cv2.imshow("CAR DETECTION", cv_image)
                    cv2.waitKey(1)
                except Exception:
                    pass

                self.detected_cars   = car_detections
                self.last_detection_time = now
                self._update_detection_fps(now)

                # Send new unique cars to Flask server
                for car_info in new_unique_cars:
                    threading.Thread(
                        target=self._send_car_to_server,
                        args=(car_info,),
                        daemon=True).start()

            except Exception as e:
                import traceback
                print(f"Car detection error: {e}")
                traceback.print_exc()
                time.sleep(0.1)

    def _send_car_to_server(self, car_info):
        try:
            with self._unique_car_lock:
                total = len(self.unique_cars)
            requests.post('http://127.0.0.1:5000/update_car_detection',
                          json={
                              'car_id':            car_info['id'],
                              'lat':               car_info['lat'],
                              'lon':               car_info['lon'],
                              'crop_filename':     car_info.get('crop_filename'),
                              'timestamp':         car_info['timestamp'],
                              'total_unique_cars': total,
                          }, timeout=2)
        except Exception as e:
            print(f"Error sending car to server: {e}")

    # ===================== DRONE FLIGHT CONTROL =====================
    def set_speed(self, speed):
        if not self.vehicle:
            return
        msg = self.vehicle.message_factory.command_long_encode(
            0, 0, mavutil.mavlink.MAV_CMD_DO_CHANGE_SPEED,
            0, 1, speed, -1, 0, 0, 0, 0)
        self.vehicle.send_mavlink(msg)
        self.vehicle.flush()
        print(f"✅ Speed set to {speed} m/s")

    def arm_and_takeoff(self, targetHeight):
        if not self.vehicle:
            return
        while not self.vehicle.is_armable:
            print('Waiting for vehicle to become armable')
            time.sleep(1)
        while not self.vehicle.armed:
            print('Arming...')
            time.sleep(2)
        while self.vehicle.mode.name != 'GUIDED':
            print('Waiting for GUIDED mode...')
            time.sleep(1)
        self.vehicle.simple_takeoff(targetHeight)
        while True:
            alt = self.vehicle.location.global_relative_frame.alt
            print(f'Altitude: {alt:.2f}' if alt else 'Altitude: 0.00')
            if alt and alt >= 0.85 * targetHeight:
                break
            time.sleep(1)
        print("✅ Reached takeoff altitude")

    def arm_drone(self):
        if not self.vehicle:
            return False
        while self.vehicle.mode.name != 'GUIDED':
            self.vehicle.mode = VehicleMode("GUIDED")
            time.sleep(1)
        self.vehicle.armed = True
        while not self.vehicle.armed:
            print('Arming...')
            time.sleep(1)
        print("✅ Drone armed")
        return True

    def get_distance_meters(self, targetLocation, currentLocation):
        dLat = targetLocation.lat - currentLocation.lat
        dLon = targetLocation.lon - currentLocation.lon
        return math.sqrt(dLon**2 + dLat**2) * 1.113195e5

    def goto(self, targetLocation, tolerance=0.7, timeout=60, speed=0.7):
        if not self.vehicle:
            return False
        if speed < 0.1 or speed > 5.0:
            speed = 0.7
        self._current_goto_target = targetLocation
        self._current_goto_speed  = speed
        dist_total = self.get_distance_meters(
            targetLocation, self.vehicle.location.global_relative_frame)
        self.set_speed(speed)
        self.vehicle.simple_goto(targetLocation, groundspeed=speed)

        start_time = time.time()
        while self.vehicle.mode.name == "GUIDED" and self.vehicle.armed:
            if time.time() - start_time > timeout:
                break
            cur_dist = self.get_distance_meters(
                targetLocation, self.vehicle.location.global_relative_frame)
            pos = self.vehicle.location.global_relative_frame
            if pos.lat and pos.lon:
                self.flown_path.append([pos.lat, pos.lon])
            if cur_dist < max(tolerance, dist_total * 0.01):
                print("Reached waypoint")
                self._current_goto_target = None
                return True
            time.sleep(0.1)
        print("Waypoint timeout")
        self._current_goto_target = None
        return False

    def land(self):
        if not self.vehicle:
            return
        self.vehicle.mode = VehicleMode("LAND")
        while self.vehicle.armed:
            print("Landing...")
            time.sleep(1)
        print("✅ Landed")

    def fly_and_precision_land_with_waypoints(self, waypoints, takeoff_height=4):
        if not self.vehicle or not waypoints or len(waypoints) < 2:
            return
        self.flown_path = []
        self.arm_and_takeoff(takeoff_height)
        time.sleep(1)
        self.start_person_detection()
        for wp in waypoints[1:-1]:
            self.goto(LocationGlobalRelative(wp['lat'], wp['lon'], takeoff_height),
                      speed=wp.get('speed', 0.7))
        goal = waypoints[-1]
        self.goto(LocationGlobalRelative(goal['lat'], goal['lon'], takeoff_height),
                  speed=goal.get('speed', 0.7))
        self.stop_person_detection()
        self.land()
        while self.vehicle.armed:
            time.sleep(1)
        print("Mission complete")

    # Stub kept for import compat
    def get_pause_info(self):
        return {"mission_paused": False, "pause_reason": None,
                "pause_elapsed": 0.0, "visual_servo": {}}


# ===================== SINGLETON =====================
_controller = None


def get_controller(connection_str='/dev/ttyAMA0', takeoff_height=5):
    global _controller
    if _controller is None:
        _controller = DroneController(
            connection_str=connection_str,
            takeoff_height=takeoff_height)
    return _controller


def cleanup():
    global _controller
    if _controller:
        _controller.stop_person_detection()
        _controller.stop_image_stream()
    stop_camera()


import atexit
atexit.register(cleanup)
