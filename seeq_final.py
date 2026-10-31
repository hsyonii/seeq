"""SEEQ: Ultralytics-free TFLite detection + WebSocket JSON notifications.

Install on Raspberry Pi: pip install numpy opencv-python websockets tflite-runtime
(or use a Python environment with tensorflow or ai_edge_litert).

REQUIRED: classes.txt exported from the SAME trained model (17 class names,
in exact class-index order for the new SEEQ v41-derived model).

Run: python3 seeq_v41_int8.py --model best_int8.tflite --classes classes.txt
Optional: --display (desktop only), --backend opencv (USB camera), --threads 2.
IMPORTANT: This script sends the same JSON fields and event/message values
over a WebSocket text frame (ws://<Pi_AP_IP>:5000).
"""
import argparse
import json
import math
import threading
import time
from pathlib import Path

import cv2
import numpy as np

HOST = '0.0.0.0'
PORT = 5000
CONF_THRESHOLD = 0.5
NMS_THRESHOLD = 0.4
LEVEL1_CLASS = {'car', 'scooter', 'bicycle', 'motocycle', 'motorcycle', 'person'}
LEVEL2_CLASS = {'bollard', 'pole', 'traffic_cone', 'obstacle', 'bench', 'hydrant', 'stair', 'tree', 'braille_block'}


def make_interpreter(path, threads=2):
    try:
        from tflite_runtime.interpreter import Interpreter
    except ImportError:
        try:
            from ai_edge_litert.interpreter import Interpreter
        except ImportError:
            try:
                from tensorflow.lite import Interpreter
            except ImportError as exc:
                raise RuntimeError('TFLite 런타임이 없습니다: tflite-runtime / ai-edge-litert / tensorflow 중 하나를 설치하세요.') from exc
    interpreter = Interpreter(model_path=str(path), num_threads=threads)
    interpreter.allocate_tensors()
    return interpreter


def load_classes(path, expected):
    if not path.is_file():
        raise RuntimeError(
            f'클래스 파일이 없습니다: {path}\n'
            f'모델의 실제 클래스 이름을 순서대로 {expected}줄로 작성해 주세요. '
            '반드시 방금 학습한 best.pt에서 추출한 classes.txt를 사용하세요.'
        )
    names = [s.strip() for s in path.read_text(encoding='utf-8-sig').splitlines() if s.strip() and not s.lstrip().startswith('#')]
    if len(names) != expected or len(set(names)) != expected or any(name.startswith('class_') for name in names):
        raise RuntimeError(f'클래스 설정 오류: 모델은 {expected}개인데 유효한 클래스 이름 {len(names)}개를 찾았습니다. 중복/임시 이름도 허용하지 않습니다.')
    return names


def quantize(array, info):
    dtype = info['dtype']
    if np.issubdtype(dtype, np.integer):
        scale, zero = info['quantization']
        if scale <= 0:
            raise RuntimeError('입력 양자화 scale이 유효하지 않습니다.')
        bounds = np.iinfo(dtype)
        return np.clip(np.round(array / scale + zero), bounds.min, bounds.max).astype(dtype)
    return array.astype(dtype)


def dequantize(array, info):
    if np.issubdtype(array.dtype, np.integer):
        scale, zero = info['quantization']
        if scale <= 0:
            raise RuntimeError('출력 양자화 scale이 유효하지 않습니다.')
        return (array.astype(np.float32) - zero) * scale
    return array.astype(np.float32)


def preprocess(frame, size):
    """Aspect ratio preserved, RGB letterbox, model input is normalized [0,1]."""
    input_h, input_w = size
    h, w = frame.shape[:2]
    ratio = min(input_w / w, input_h / h)
    new_w, new_h = max(1, round(w * ratio)), max(1, round(h * ratio))
    resized = cv2.resize(frame, (new_w, new_h))
    pad_x, pad_y = (input_w - new_w) // 2, (input_h - new_h) // 2
    canvas = np.full((input_h, input_w, 3), 114, dtype=np.uint8)
    canvas[pad_y:pad_y + new_h, pad_x:pad_x + new_w] = resized
    rgb = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB)
    return np.expand_dims(rgb.astype(np.float32) / 255., 0), ratio, pad_x, pad_y


def decode_output(raw, num_classes, model_w, model_h, frame_w, frame_h, ratio, pad_x, pad_y):
    """YOLO detect export without embedded NMS, [1,4+C,N] or [1,N,4+C]."""
    output = np.squeeze(raw)
    if output.ndim != 2:
        raise RuntimeError(f'지원하지 않는 출력 차원: {raw.shape}')
    channels = num_classes + 4
    if output.shape[0] == channels:
        output = output.T
    elif output.shape[1] != channels:
        raise RuntimeError(f'모델 출력 {raw.shape}이 YOLO (4+classes) 형식이 아닙니다.')

    boxes, scores, class_ids = [], [], []
    for row in output:
        if not np.all(np.isfinite(row)):
            continue
        scores_for_classes = row[4:]
        cls_id = int(np.argmax(scores_for_classes))
        conf = float(scores_for_classes[cls_id])
        if conf < CONF_THRESHOLD:
            continue
        cx, cy, bw, bh = map(float, row[:4])
        # Standard YOLO TFLite export uses input-image pixel coordinates.
        # Some custom exports return 0..1 normalized positions instead.
        if max(abs(cx), abs(cy), abs(bw), abs(bh)) <= 2.0:
            cx *= model_w
            bw *= model_w
            cy *= model_h
            bh *= model_h
        if bw <= 0 or bh <= 0:
            continue
        x1 = max(0, min(frame_w - 1, int((cx - bw / 2 - pad_x) / ratio)))
        y1 = max(0, min(frame_h - 1, int((cy - bh / 2 - pad_y) / ratio)))
        x2 = max(0, min(frame_w, int((cx + bw / 2 - pad_x) / ratio)))
        y2 = max(0, min(frame_h, int((cy + bh / 2 - pad_y) / ratio)))
        if x2 <= x1 or y2 <= y1:
            continue
        boxes.append([x1, y1, x2 - x1, y2 - y1])
        scores.append(conf)
        class_ids.append(cls_id)

    detections = []
    # NMS per class avoids removing two different classes at the same location.
    for class_id in sorted(set(class_ids)):
        positions = [j for j, c in enumerate(class_ids) if c == class_id]
        selected = cv2.dnn.NMSBoxes([boxes[j] for j in positions],
                                   [scores[j] for j in positions], CONF_THRESHOLD, NMS_THRESHOLD)
        for k in np.asarray(selected, dtype=np.int32).reshape(-1):
            j = positions[int(k)]
            detections.append({'cls_id': class_id, 'box': boxes[j], 'confidence': scores[j]})
    return detections


def iou(a, b):
    x1 = max(a[0], b[0]); y1 = max(a[1], b[1])
    x2 = min(a[0] + a[2], b[0] + b[2]); y2 = min(a[1] + a[3], b[1] + b[3])
    intersection = max(0, x2 - x1) * max(0, y2 - y1)
    union = a[2] * a[3] + b[2] * b[3] - intersection
    return intersection / union if union > 0 else 0.


class SimpleTracker:
    """Greedy same-class IoU/center association. No external tracking library."""
    def __init__(self):
        self.tracks = {}
        self.next_id = 1

    def update(self, detections, now, frame_size):
        used_tracks = set()
        for det in sorted(detections, key=lambda d: d['confidence'], reverse=True):
            x, y, w, h = det['box']
            cx, cy = x + w / 2, y + h / 2
            best_id, best_score = None, -1.
            for tid, old in self.tracks.items():
                if tid in used_tracks or old['cls_id'] != det['cls_id'] or now - old['time'] > 0.8:
                    continue
                overlap = iou(det['box'], old['box'])
                dx = (cx - old['center'][0]) / max(1., frame_size[0])
                dy = (cy - old['center'][1]) / max(1., frame_size[1])
                distance = math.hypot(dx, dy)
                if overlap < 0.12 and distance > 0.08:
                    continue
                score = overlap - distance
                if score > best_score:
                    best_score, best_id = score, tid
            area = float(w * h)
            det['ttc'] = None
            det['motion'] = None
            if best_id is None:
                best_id = self.next_id
                self.next_id += 1
                self.tracks[best_id] = {'cls_id': det['cls_id'], 'box': det['box'],
                                        'center': (cx, cy), 'area': area, 'time': now}
            else:
                old = self.tracks[best_id]
                dt = now - old['time']
                if dt > 0:
                    det['motion'] = math.hypot(cx - old['center'][0], cy - old['center'][1])
                    # Area ratio TTC is only an approximate proximity heuristic.
                    if area > old['area'] * 1.03 and old['area'] > 0:
                        rate = (math.sqrt(area) - math.sqrt(old['area'])) / dt
                        if rate > 0:
                            det['ttc'] = math.sqrt(area) / rate
                self.tracks[best_id] = {'cls_id': det['cls_id'], 'box': det['box'],
                                        'center': (cx, cy), 'area': area, 'time': now}
            det['track_id'] = best_id
            used_tracks.add(best_id)
        self.tracks = {k: v for k, v in self.tracks.items() if now - v['time'] < 1.5}
        return detections


class AppServer:
    """WebSocket server on port 5000. The JSON payload remains unchanged."""
    def __init__(self):
        try:
            from websockets.sync.server import serve
        except ImportError as exc:
            raise RuntimeError(
                'WebSocket 서버 라이브러리가 없습니다. 해당 가상환경에서 '
                'python -m pip install "websockets>=12,<17" 를 실행하세요.'
            ) from exc
        self._lock = threading.Lock()
        self._client = None
        self._connection_generation = 0
        self._polled_generation = 0
        self.connected_new = False
        self.server = serve(self._handle_client, HOST, PORT, ping_interval=20, ping_timeout=20)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        print(f'[SERVER] WebSocket 연결 대기: ws://{HOST}:{PORT} (AP 접속 시 Pi IP 사용)')

    def _handle_client(self, client):
        with self._lock:
            previous = self._client
            self._client = client
            self._connection_generation += 1
        if previous is not None:
            try:
                previous.close(code=1000, reason='Replaced by new connection')
            except Exception:
                pass
        print(f'[SERVER] WebSocket 앱 연결됨: {client.remote_address}')
        try:
            # Read loop detects client disconnects; no app messages required.
            for _ in client:
                pass
        except Exception as exc:
            print(f'[SERVER] 연결 종료: {exc}')
        finally:
            with self._lock:
                if self._client is client:
                    self._client = None
            print('[SERVER] WebSocket 앱 연결 해제')

    def poll(self):
        with self._lock:
            generation = self._connection_generation
        self.connected_new = generation != self._polled_generation
        self._polled_generation = generation

    def send_signal_to_app(self, event_type, message, ttc=None):
        """Keep original event, message, ttc and timestamp values; use WS text."""
        data = {
            'event': event_type,
            'message': message,
            'ttc': round(ttc, 1) if ttc else None,
            'timestamp': time.time()
        }
        with self._lock:
            client = self._client
        if client is None:
            return False
        try:
            client.send(json.dumps(data, ensure_ascii=True))
            return True
        except Exception as exc:
            print(f'[COMM ERROR] WebSocket 송신 실패: {exc}')
            with self._lock:
                if self._client is client:
                    self._client = None
            try:
                client.close()
            except Exception:
                pass
            return False

    def close(self):
        with self._lock:
            client = self._client
            self._client = None
        if client is not None:
            try:
                client.close()
            except Exception:
                pass
        self.server.shutdown()
        self.thread.join(timeout=3)


class PiCameraSource:
    """CSI camera through libcamera/Picamera2; return OpenCV-compatible BGR frames."""
    def __init__(self):
        try:
            from picamera2 import Picamera2
        except ImportError as exc:
            raise RuntimeError(
                'Picamera2가 없습니다. Raspberry Pi OS에서 python3-picamera2를 설치하고 '
                '해당 패키지가 보이는 Python 환경을 사용하세요.'
            ) from exc
        self.camera = Picamera2()
        # RGB888 Picamera2 images are arranged for OpenCV BGR consumption.
        config = self.camera.create_video_configuration(
            main={'size': (640, 480), 'format': 'RGB888'},
            buffer_count=3,
            queue=False,
        )
        self.camera.configure(config)
        self.camera.start()
        print('[CAMERA] Picamera2 CSI 카메라 시작 (640x480)')

    def read(self):
        try:
            frame = self.camera.capture_array('main')
            return True, frame
        except Exception as exc:
            print(f'[CAMERA ERROR] 프레임 수신 실패: {exc}')
            return False, None

    def release(self):
        self.camera.stop()
        self.camera.close()


def open_camera(backend, camera_index):
    if backend in ('auto', 'picamera2'):
        try:
            return PiCameraSource()
        except Exception as exc:
            if backend == 'picamera2':
                raise
            print(f'[CAMERA] Picamera2 사용 불가: {exc}')
            print('[CAMERA] OpenCV VideoCapture로 대체합니다.')
    cap = cv2.VideoCapture(camera_index)
    if not cap.isOpened():
        raise RuntimeError('카메라 장치를 열 수 없습니다. CSI 카메라라면 --backend picamera2를 사용하세요.')
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    print(f'[CAMERA] OpenCV 카메라 시작 (index={camera_index})')
    return cap


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', default='best_int8.tflite')
    parser.add_argument('--classes', default='classes.txt')
    parser.add_argument('--camera', type=int, default=0)
    parser.add_argument('--display', action='store_true')
    parser.add_argument('--backend', choices=['auto', 'picamera2', 'opencv'], default='auto')
    parser.add_argument('--threads', type=int, default=2)
    args = parser.parse_args()
    if args.threads < 1:
        parser.error('--threads must be at least 1')
    if not Path(args.model).is_file():
        parser.error(f'모델 파일이 없습니다: {args.model}')
    interpreter = make_interpreter(args.model, threads=args.threads)
    input_info = interpreter.get_input_details()[0]
    output_info = interpreter.get_output_details()[0]
    input_shape = list(map(int, input_info['shape']))
    if len(input_shape) != 4 or input_shape[0] != 1 or input_shape[3] != 3:
        raise RuntimeError(f'NHWC 컬러 입력 모델이 아닙니다: {input_shape}')
    input_h, input_w = input_shape[1:3]
    out_shape = list(map(int, output_info['shape']))
    if len(out_shape) != 3:
        raise RuntimeError(f'예상하지 못한 출력 형태: {out_shape}')
    # YOLO11 detect nms=False: [1, 4+C, N] or [1, N, 4+C].
    # For SEEQ's 17 classes this is typically [1, 21, 2100] at 320x320.
    num_classes = min(out_shape[1], out_shape[2]) - 4
    if num_classes <= 0:
        raise RuntimeError(f'출력 클래스 개수 계산 실패: {out_shape}')
    names = load_classes(Path(args.classes), num_classes)
    print(f'[MODEL] 입력 {input_shape} {input_info["dtype"]}, 출력 {out_shape} {output_info["dtype"]}, 클래스 {len(names)}개')
    print(f'[MODEL] 클래스 순서: {names}')
    if (input_h, input_w) != (320, 320):
        print(f'[MODEL WARNING] 320x320 모델이 아닙니다: {input_w}x{input_h}')
    if num_classes != 17:
        print(f'[MODEL WARNING] 17개 클래스 모델이 아닙니다: {num_classes}개')
    cv2.setUseOptimized(True)
    cap = open_camera(args.backend, args.camera)
    server = None
    tracker = SimpleTracker()
    last_level1_send = last_level2_send = 0.
    last_crosswalk_state = None
    crosswalk_missing_since = None
    crosswalk_waiting = False
    red_streak = green_streak = 0
    try:
        server = AppServer()
        print('[SYSTEM] TFLite 실시간 감지 시작 (Ctrl+C 종료)')
        while True:
            server.poll()
            if server.connected_new:
                # A new subscriber should get the current state, not stale cooldowns.
                last_level1_send = last_level2_send = 0.
                last_crosswalk_state = None
            ret, frame = cap.read()
            if not ret:
                print('[ERROR] 카메라 프레임을 읽을 수 없습니다.')
                break
            height, width = frame.shape[:2]
            input_array, ratio, pad_x, pad_y = preprocess(frame, (input_h, input_w))
            interpreter.set_tensor(input_info['index'], quantize(input_array, input_info))
            interpreter.invoke()
            output = dequantize(interpreter.get_tensor(output_info['index']), output_info)
            detections = decode_output(output, len(names), input_w, input_h,
                                       width, height, ratio, pad_x, pad_y)
            now = time.monotonic()
            detections = tracker.update(detections, now, (width, height))
            lane_x1, lane_x2 = width * .30, width * .70
            lane_y1 = height * .35
            danger_objects, static_objects = [], []
            crosswalk_detected = red_light_detected = green_light_detected = False
            for det in detections:
                x, y, w, h = det['box']
                x2, y2 = x + w, y + h
                cx, cy = x + w / 2, y + h / 2
                label = names[det['cls_id']]
                if label == 'crosswalk' and y2 > height * .90:
                    crosswalk_detected = True
                elif label == 'red_light':
                    red_light_detected = True
                elif label == 'green_light':
                    green_light_detected = True
                inside_lane = lane_x1 < cx < lane_x2 and lane_y1 < cy < height
                if inside_lane:
                    if label in LEVEL1_CLASS:
                        if det['ttc'] is not None and 0 < det['ttc'] < 4 and det['motion'] is not None and det['motion'] > 5:
                            danger_objects.append(det)
                        elif y2 > height * .85:
                            static_objects.append(det)
                    elif label in LEVEL2_CLASS and y2 > height * .85:
                        static_objects.append(det)
                if args.display:
                    cv2.rectangle(frame, (x, y), (x2, y2), (0, 255, 0), 2)
                    cv2.putText(frame, f'{label} {det["confidence"]:.2f}', (x, max(15, y - 5)),
                                cv2.FONT_HERSHEY_SIMPLEX, .5, (0, 255, 0), 1)

            # All detection states are evaluated independently; only transmission is prioritized.
            red_streak = min(red_streak + 1, 10) if crosswalk_detected and red_light_detected else 0
            green_streak = min(green_streak + 1, 10) if crosswalk_detected and green_light_detected and not red_light_detected else 0
            if crosswalk_detected:
                crosswalk_missing_since = None
                if red_streak >= 2:
                    crosswalk_waiting = True
            else:
                if crosswalk_missing_since is None:
                    crosswalk_missing_since = now
                if now - crosswalk_missing_since > 1.5:
                    last_crosswalk_state = None
                    crosswalk_waiting = False
                    red_streak = green_streak = 0

            min_ttc = min((x['ttc'] for x in danger_objects), default=None)
            sent_priority = False
            if min_ttc is not None and now - last_level1_send >= .5:
                if server.send_signal_to_app('LEVEL1', '전방 위험물 접근중! 즉시 정지하세요.', min_ttc):
                    last_level1_send = now
                sent_priority = True
            elif static_objects and now - last_level2_send >= 2.0:
                if server.send_signal_to_app('LEVEL2', '전방에 장애물이 있습니다.'):
                    last_level2_send = now
                sent_priority = True

            if crosswalk_detected:
                state = 'RED' if red_streak >= 2 else ('GREEN' if green_streak >= 2 else 'ONLY')
                if state != last_crosswalk_state and not sent_priority:
                    messages = {'ONLY': '전방에 횡단보도입니다.',
                                'RED': '전방에 횡단보도. 빨간불입니다.',
                                'GREEN': '전방에 횡단보도. 초록불입니다.'}
                    if server.send_signal_to_app('CROSSWALK', messages[state]):
                        last_crosswalk_state = state

            # Never issue GO merely because a red signal disappeared.
            # This is an observed-signal notification, NOT a guarantee of crossing safety.
            if crosswalk_waiting and green_streak >= 3 and crosswalk_detected and not red_light_detected and not danger_objects and not static_objects:
                if server.send_signal_to_app('GO', '안전이 확보되었습니다. 출발하세요.'):
                    crosswalk_waiting = False

            if args.display:
                cv2.rectangle(frame, (int(lane_x1), int(lane_y1)), (int(lane_x2), height - 1), (255, 200, 0), 1)
                cv2.imshow('SEEQ Pi Node (TFLite)', frame)
                if cv2.waitKey(1) & 0xFF == 27:
                    break
    except KeyboardInterrupt:
        print('\n[SYSTEM] 종료 요청')
    finally:
        cap.release()
        if server is not None:
            server.close()
        if args.display:
            cv2.destroyAllWindows()


if __name__ == '__main__':
    main()
