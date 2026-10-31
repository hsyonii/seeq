"""SEEQ: Ultralytics-free TFLite detection + TCP JSON notifications.

Install on Raspberry Pi: pip install numpy opencv-python tflite-runtime
(or use a Python environment with tensorflow or ai_edge_litert).

REQUIRED: classes.txt with exactly one correct model class name per line,
ordered by class index. The supplied model has 15 classes; the original
seeq.py listed 17, so class order cannot be safely inferred.

Run: python3 seeq_fixed.py --model best_int8.tflite --classes classes.txt
Add --display if using a desktop session, not a headless Raspberry Pi.
"""
import argparse
import json
import math
import os
import socket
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


def make_interpreter(path):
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
    interpreter = Interpreter(model_path=str(path), num_threads=4)
    interpreter.allocate_tensors()
    return interpreter


def load_classes(path, expected):
    if not path.is_file():
        raise RuntimeError(
            f'클래스 파일이 없습니다: {path}\n'
            f'모델의 실제 클래스 이름을 순서대로 {expected}줄로 작성해 주세요. '
            '기존 코드의 17개 이름을 그대로 쓰면 잘못된 객체 알림이 발생할 수 있습니다.'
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
    def __init__(self):
        self.server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self.server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self.server.bind((HOST, PORT))
        self.server.listen(1)
        self.server.setblocking(False)
        self.client = None
        self.connected_new = False
        print(f'[SERVER] 앱 연결 대기 중: {HOST}:{PORT}')

    def poll(self):
        self.connected_new = False
        if self.client is not None:
            return
        try:
            client, address = self.server.accept()
            client.settimeout(0.25)
            self.client = client
            self.connected_new = True
            print(f'[SERVER] 앱 연결: {address}')
        except BlockingIOError:
            pass

    def send_signal_to_app(self, event_type, message, ttc=None):
        """Preserves original newline-delimited JSON wire protocol exactly."""
        if self.client is None:
            return False
        data = {
            'event': event_type,
            'message': message,
            'ttc': round(ttc, 1) if ttc else None,
            'timestamp': time.time()
        }
        try:
            self.client.sendall((json.dumps(data) + '\n').encode('utf-8'))
            return True
        except (OSError, socket.timeout) as exc:
            print(f'[COMM ERROR] 연결 종료: {exc}')
            self.client.close()
            self.client = None
            return False

    def close(self):
        if self.client:
            self.client.close()
        self.server.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', default='best_int8.tflite')
    parser.add_argument('--classes', default='classes.txt')
    parser.add_argument('--camera', type=int, default=0)
    parser.add_argument('--display', action='store_true')
    args = parser.parse_args()
    interpreter = make_interpreter(args.model)
    input_info = interpreter.get_input_details()[0]
    output_info = interpreter.get_output_details()[0]
    input_shape = list(map(int, input_info['shape']))
    if len(input_shape) != 4 or input_shape[0] != 1 or input_shape[3] != 3:
        raise RuntimeError(f'NHWC 컬러 입력 모델이 아닙니다: {input_shape}')
    input_h, input_w = input_shape[1:3]
    out_shape = list(map(int, output_info['shape']))
    if len(out_shape) != 3:
        raise RuntimeError(f'예상하지 못한 출력 형태: {out_shape}')
    # For the supplied export, shape is [1, 19, 8400] -> 15 classes.
    if out_shape[1] <= out_shape[2]:
        num_classes = out_shape[1] - 4
    else:
        num_classes = out_shape[2] - 4
    if num_classes <= 0:
        raise RuntimeError(f'출력 클래스 개수 계산 실패: {out_shape}')
    names = load_classes(Path(args.classes), num_classes)
    print(f'[MODEL] 입력 {input_shape} {input_info["dtype"]}, 출력 {out_shape} {output_info["dtype"]}, 클래스 {len(names)}개')
    print(f'[MODEL] 클래스 순서: {names}')
    cv2.setUseOptimized(True)
    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        raise RuntimeError('카메라 장치를 열 수 없습니다.')
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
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
