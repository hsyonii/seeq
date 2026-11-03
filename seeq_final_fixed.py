"""SEEQ: Ultralytics-free TFLite detection + WebSocket JSON notifications.

Install on Raspberry Pi: pip install numpy opencv-python websockets tflite-runtime
(or use a Python environment with tensorflow or ai_edge_litert).

REQUIRED: classes.txt exported from the SAME trained model (17 class names,
in exact class-index order for the new SEEQ v41-derived model).

Run: python3 seeq_final_fixed.py --model best_int8.tflite --classes classes.txt
Optional: --display (desktop only), --backend opencv (USB camera), --threads 2.
IMPORTANT: This script sends the same JSON fields and event/message values
over a WebSocket text frame (ws://<Pi_AP_IP>:5000).
"""
import argparse
import csv
import queue
from datetime import datetime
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
LEVEL1_CLASS = {'car', 'scooter', 'bicycle', 'motocycle', 'motorcycle'}
LEVEL2_CLASS = {'bollard', 'pole', 'traffic_cone', 'obstacle', 'bench', 'hydrant', 'stair', 'tree', 'person'}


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
        self.last_update = None

    def update(self, detections, now, frame_size):
        used_tracks = set()
        for det in sorted(detections, key=lambda d: d['confidence'], reverse=True):
            x, y, w, h = det['box']
            cx, cy = x + w / 2, y + h / 2
            best_id, best_score = None, -1.
            for tid, old in self.tracks.items():
                if tid in used_tracks or old['cls_id'] != det['cls_id'] or now - old['time'] > 2.5:
                    continue
                overlap = iou(det['box'], old['box'])
                dt_match = now - old['time']
                vx_old, vy_old = old.get('velocity', (0., 0.))
                predicted_x = old['center'][0] + vx_old * dt_match
                predicted_y = old['center'][1] + vy_old * dt_match
                dx = (cx - predicted_x) / max(1., frame_size[0])
                dy = (cy - predicted_y) / max(1., frame_size[1])
                distance = math.hypot(dx, dy)
                size_ratio = (w * h) / max(1., old['area'])
                # Allow fast lateral travel, but reject implausible size/vertical jumps.
                gate = min(0.25, 0.10 + 0.4 * dt_match)
                if not 0.4 <= size_ratio <= 2.5:
                    continue
                if overlap < 0.12 and (distance > gate or abs(dy) > 0.12):
                    continue
                score = overlap - distance
                if score > best_score:
                    best_score, best_id = score, tid
            area = float(w * h)
            det['ttc'] = None
            det['motion'] = None
            det['velocity'] = None
            if best_id is None:
                best_id = self.next_id
                self.next_id += 1
                self.tracks[best_id] = {'cls_id': det['cls_id'], 'box': det['box'],
                                        'center': (cx, cy), 'area': area, 'time': now,
                                        'history': [(now, math.sqrt(area))]}
            else:
                old = self.tracks[best_id]
                dt = now - old['time']
                if dt > 0:
                    det['motion'] = math.hypot(cx - old['center'][0], cy - old['center'][1])
                    if self.last_update is not None and old['time'] == self.last_update:
                        measured = ((cx - old['center'][0]) / dt,
                                    (cy - old['center'][1]) / dt)
                        previous = old.get('velocity')
                        det['velocity'] = (measured if previous is None else
                                           tuple(0.7 * v + 0.3 * p for v, p in zip(measured, previous)))
                # Fit apparent size over several frames rather than one noisy box.
                history = [(t, s) for t, s in old['history'] if now - t <= 3.0]
                if self.last_update is not None and old['time'] < self.last_update:
                    history = []  # object was absent in an intervening processed frame
                history.append((now, math.sqrt(area)))
                if len(history) >= 2 and now - history[0][0] >= 0.15:
                    times = [t - now for t, _ in history]
                    sizes = [s for _, s in history]
                    mt, ms = sum(times) / len(times), sum(sizes) / len(sizes)
                    denominator = sum((t - mt) ** 2 for t in times)
                    rate = (sum((t - mt) * (s - ms) for t, s in zip(times, sizes)) / denominator
                            if denominator > 1e-9 else 0.0)
                    if rate > 0 and sizes[-1] > sizes[0] * 1.03 and sizes[-1] > sizes[-2]:
                        det['ttc'] = math.sqrt(area) / rate
                self.tracks[best_id] = {'cls_id': det['cls_id'], 'box': det['box'],
                                        'center': (cx, cy), 'area': area, 'time': now,
                                        'history': history}
                if det['velocity'] is not None:
                    self.tracks[best_id]['velocity'] = det['velocity']
            det['track_id'] = best_id
            used_tracks.add(best_id)
        self.tracks = {k: v for k, v in self.tracks.items() if now - v['time'] < 3.0}
        self.last_update = now
        return detections


def crossing_time(det, frame_size, horizon=1.5):
    """Estimated time to overlap the walking corridor; not physical collision TTC."""
    velocity = det.get('velocity')
    if velocity is None:
        return None
    width, height = frame_size
    x, y, w, h = det['box']
    vx, vy = velocity
    # Exclude distant/small objects and slow box jitter.
    if (y + h < height * .60 or max(w / width, h / height) < .10
            or abs(vx) < width * .12):
        return None
    left, right = width * .30, width * .70
    if vx > 0:
        enter, leave = (left - x - w) / vx, (right - x) / vx
    else:
        enter, leave = (right - x) / vx, (left - x - w) / vx
    enter = max(0., enter)
    if enter > min(horizon, leave):
        return None
    # Retain the near-ground criterion at the predicted entry time as well.
    if y + h + vy * enter < height * .60:
        return None
    return enter


class SignalState:
    """Time-based confirmation; missing/ambiguous observations never authorize GO."""
    def __init__(self):
        self.state = 'ONLY'
        self.candidate = None
        self.since = 0.0
        self.last_seen = None
        self.samples = 0

    def update(self, observed, now):
        if self.last_seen is not None and now - self.last_seen > 3.0:
            self.state = 'ONLY'
            self.candidate = None
            self.samples = 0
        if observed != self.candidate or self.samples == 0:
            self.candidate, self.since = observed, now
            self.samples = 0
        self.samples += 1
        self.last_seen = now
        # Keep brief missing observations from producing repeated ONLY announcements.
        # A contradictory colour invalidates the previous colour immediately.
        if observed is not None and observed != self.state:
            self.state = 'ONLY'
        if observed is None:
            if now - self.since >= 0.5:
                self.state = 'ONLY'
        elif self.samples >= 2 and now - self.since >= (0.3 if observed == 'RED' else 0.6):
            self.state = observed
        return self.state

    def confirmed(self, observed, now):
        return (observed is not None and observed == self.state == self.candidate
                and self.samples >= 2
                and now - self.since >= (0.3 if observed == 'RED' else 0.6))


class EventLogger:
    """Non-blocking local CSV history; never writes files on the inference thread."""
    FIELDS = ('time', 'event', 'message', 'ttc', 'timestamp', 'status', 'objects')

    def __init__(self, directory):
        self.directory = Path(directory).expanduser()
        self.directory.mkdir(parents=True, exist_ok=True)
        self.pending = queue.Queue(maxsize=256)
        self.dropped = 0
        self.thread = threading.Thread(target=self._write_loop, daemon=True)
        self.thread.start()
        print(f'[LOG] 경고 기록 폴더: {self.directory.resolve()}')

    def record(self, data, status, objects=''):
        record = {
            'time': datetime.now().astimezone().isoformat(timespec='seconds'),
            'event': data['event'], 'message': data['message'],
            'ttc': data['ttc'], 'timestamp': data['timestamp'],
            'status': status, 'objects': objects,
        }
        try:
            self.pending.put_nowait(record)
        except queue.Full:
            self.dropped += 1
            if self.dropped % 100 == 1:
                print(f'[LOG WARNING] 기록 대기열 가득 참: {self.dropped}건 누락')

    def _write_loop(self):
        while True:
            item = self.pending.get()
            if item is None:
                self.pending.task_done()
                return
            try:
                filename = self.directory / (item['time'][:10] + '.csv')
                is_new = not filename.exists() or filename.stat().st_size == 0
                with filename.open('a', newline='', encoding='utf-8-sig') as f:
                    writer = csv.DictWriter(f, fieldnames=self.FIELDS)
                    if is_new:
                        writer.writeheader()
                    writer.writerow(item)
            except OSError as exc:
                print(f'[LOG ERROR] 저장 실패: {exc}')
            finally:
                self.pending.task_done()

    def close(self):
        # Allow the writer to drain before exiting; do not block indefinitely.
        self.thread.join(timeout=0.1) if self.pending.empty() else None
        try:
            self.pending.put(None, timeout=1)
        except queue.Full:
            print('[LOG WARNING] 종료 중 기록 대기열이 가득 찼습니다.')
            return
        self.thread.join(timeout=5)


class AppServer:
    """WebSocket port 5000; asynchronous sending to avoid blocking model inference."""
    def __init__(self, logger):
        import inspect
        try:
            from websockets.sync.server import serve
        except ImportError as exc:
            raise RuntimeError(
                'WebSocket 서버 라이브러리가 없습니다. 해당 가상환경에서 '
                'python -m pip install "websockets>=12,<17" 를 실행하세요.'
            ) from exc
        self.logger = logger
        self._lock = threading.Lock()
        self._time_sync_anchor = None
        self._client = None
        self._connection_generation = 0
        self._polled_generation = 0
        self.connected_new = False
        self.pending = queue.Queue(maxsize=12)
        self.urgent_pending = queue.Queue(maxsize=4)
        self._queued_alerts = set()
        self._last_sent_alert = {}
        self._last_urgent_at = -1e9
        self._scene_version = 0
        self._camera_generation = 0
        self._scene = None
        self._stopping = threading.Event()
        # Older sync servers (including 12.x) don't accept keepalive keywords.
        options = {'close_timeout': 2}
        supported = inspect.signature(serve).parameters
        if 'ping_interval' in supported and 'ping_timeout' in supported:
            options.update(ping_interval=5, ping_timeout=5)
        try:
            self.server = serve(self._handle_client, HOST, PORT, **options)
        except Exception as exc:
            raise RuntimeError(
                f'WebSocket 서버 시작 실패 ({HOST}:{PORT}): {exc}'
            ) from exc
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.sender_thread = threading.Thread(target=self._send_loop, daemon=True)
        self.thread.start()
        self.sender_thread.start()
        print(f'[SERVER] WebSocket 연결 대기: ws://{HOST}:{PORT} (Pi AP IP로 접속)')
        print('[TIME SYNC] 앱 연결 후 TIME_SYNC 수신 전까지 이벤트 전송을 보류합니다.')

    def _handle_client(self, client):
        with self._lock:
            previous = self._client
            self._client = client
            self._connection_generation += 1
            # Every new app connection must establish its own time-sync anchor.
            self._time_sync_anchor = None
            self._time_sync_notice_printed = False
        if previous is not None:
            try:
                previous.close(code=1000, reason='Replaced by new connection')
            except Exception:
                pass
        print(f'[SERVER] 앱 연결됨: {client.remote_address}')
        try:
            for message in client:
                received_at = time.monotonic()
                try:
                    data = json.loads(message)
                except (ValueError, TypeError, UnicodeDecodeError):
                    continue
                if not isinstance(data, dict) or data.get('event') != 'TIME_SYNC':
                    continue
                timestamp = data.get('timestamp')
                # Unix seconds only; reject booleans, NaN, infinity and milliseconds.
                if (type(timestamp) not in (int, float)
                        or not math.isfinite(timestamp)
                        or not 0 < timestamp < 100_000_000_000):
                    continue
                with self._lock:
                    if self._client is not client:
                        continue
                    self._time_sync_anchor = (timestamp, received_at)
                print('[TIME SYNC] 앱 시간으로 timestamp 동기화 완료')
        except Exception as exc:
            print(f'[SERVER] 연결 종료: {exc}')
        finally:
            with self._lock:
                if self._client is client:
                    self._client = None
            print('[SERVER] 앱 연결 해제')

    def poll(self):
        with self._lock:
            generation = self._connection_generation
        self.connected_new = generation != self._polled_generation
        self._polled_generation = generation

    def update_scene(self, state, danger, obstacle, go_allowed):
        """Invalidate queued speech whenever the observed scene changes."""
        scene = (state, bool(danger), bool(obstacle), bool(go_allowed))
        with self._lock:
            if scene != self._scene:
                self._scene = scene
                self._scene_version += 1

    def was_sent(self, event, message, since):
        with self._lock:
            return self._last_sent_alert.get((event, message), -1e9) >= since

    def invalidate_camera(self):
        """Invalidate all queued events, including urgent ones, on capture failure."""
        with self._lock:
            self._camera_generation += 1
            self._scene_version += 1
            self._scene = None
            self._last_sent_alert.clear()
            self._last_urgent_at = -1e9

    def is_time_synced(self):
        """Return True only after the currently connected app has sent TIME_SYNC."""
        with self._lock:
            return self._client is not None and self._time_sync_anchor is not None

    def _timestamp(self):
        """Return app-aligned Unix time; use system time only as a fallback."""
        with self._lock:
            anchor = self._time_sync_anchor
        if anchor is None:
            return time.time()
        return anchor[0] + (time.monotonic() - anchor[1])

    def send_signal_to_app(self, event_type, message, ttc=None, objects=''):
        """Queue events only after app time sync; True means queued, not phone-received."""
        with self._lock:
            client = self._client
            generation = self._connection_generation
            anchor = self._time_sync_anchor

        data = {
            'event': event_type,
            'message': message,
            'ttc': round(ttc, 1) if ttc is not None else None,
            'timestamp': (
                anchor[0] + (time.monotonic() - anchor[1])
                if anchor is not None else time.time()
            )
        }

        if client is None:
            self.logger.record(data, 'DISCONNECTED', objects)
            return False

        # Do not send events with a Pi-local timestamp before the phone syncs.
        # The notice is printed once per connection to avoid flooding the console.
        if anchor is None:
            with self._lock:
                if self._client is client and not self._time_sync_notice_printed:
                    self._time_sync_notice_printed = True
                    print('[TIME SYNC] 앱 시간 동기화 대기 중: 이벤트 전송을 보류합니다.')
            return False
        now = time.monotonic()
        key = (event_type, message)
        # Preserve original payload, but avoid piling up repeated speech prompts.
        intervals = {'LEVEL1': 1.5, 'LEVEL2': 3.0, 'CROSSWALK': 2.0, 'GO': 3.0}
        with self._lock:
            if key in self._queued_alerts or now - self._last_sent_alert.get(key, -1e9) < intervals.get(event_type, 2.0):
                return False
            # A recent urgent warning takes precedence over non-urgent speech.
            if event_type != 'LEVEL1' and (now - self._last_urgent_at < 2.0 or
                                           any(k[0] == 'LEVEL1' for k in self._queued_alerts)):
                return False
            self._queued_alerts.add(key)
        with self._lock:
            version = self._scene_version
            camera_generation = self._camera_generation
        task = (client, generation, data, objects, now, version, camera_generation)
        try:
            (self.urgent_pending if event_type == 'LEVEL1' else self.pending).put_nowait(task)
            return True
        except queue.Full:
            with self._lock:
                self._queued_alerts.discard(key)
            self.logger.record(data, 'QUEUE_FULL', objects)
            print('[COMM WARNING] 경고 전송 대기열 가득 참 (지연 방지 위해 폐기)')
            return False

    def _send_loop(self):
        while not self._stopping.is_set():
            try:
                task_queue = self.urgent_pending
                try:
                    task = task_queue.get_nowait()
                except queue.Empty:
                    task_queue = self.pending
                    task = task_queue.get(timeout=0.1)
                client, generation, data, objects, queued_at, version, camera_generation = task
            except queue.Empty:
                continue
            try:
                with self._lock:
                    current = self._client is client and self._connection_generation == generation
                    current = current and camera_generation == self._camera_generation
                    # Scene changes invalidate ordinary prompts, but not urgent warnings
                    # from an otherwise live connection (they expire by age).
                    if data['event'] != 'LEVEL1':
                        current = current and version == self._scene_version
                    if data['event'] != 'LEVEL1' and (time.monotonic() - self._last_urgent_at < 2.0 or
                                                      not self.urgent_pending.empty()):
                        current = False
                # Don't deliver old warnings after a disconnect/reconnect.
                if not current or time.monotonic() - queued_at > 1.5:
                    self.logger.record(data, 'STALE_DROPPED', objects)
                    continue
                diagnostic_now = self._timestamp()
                print(
                    f"[WS TIME] event={data['event']} "
                    f"timestamp={data['timestamp']:.3f} "
                    f"now={diagnostic_now:.3f} "
                    f"age={diagnostic_now - data['timestamp']:.3f}s",
                    flush=True,
                )
                client.send(json.dumps(data, ensure_ascii=True))
                with self._lock:
                    sent_at = time.monotonic()
                    self._last_sent_alert[(data['event'], data['message'])] = sent_at
                    if data['event'] == 'LEVEL1':
                        self._last_urgent_at = sent_at
                self.logger.record(data, 'SENT', objects)
            except Exception as exc:
                self.logger.record(data, 'SEND_FAILED', objects)
                print(f'[COMM ERROR] WebSocket 송신 실패: {exc}')
                with self._lock:
                    if self._client is client:
                        self._client = None
                try:
                    client.close()
                except Exception:
                    pass
            finally:
                with self._lock:
                    self._queued_alerts.discard((data['event'], data['message']))
                task_queue.task_done()

    def close(self):
        self._stopping.set()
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
        self.sender_thread.join(timeout=3)

class PiCameraSource:
    """Capture continuously and use only the freshest frame for inference.

    A one-frame mailbox avoids applying expensive YOLO inference to old video.
    It cannot fix a physically disconnected or timed-out CSI camera.
    """
    def __init__(self):
        try:
            from picamera2 import Picamera2
        except ImportError as exc:
            raise RuntimeError('Picamera2가 없습니다. python3-picamera2 설치를 확인하세요.') from exc
        self.camera = Picamera2()
        config = self.camera.create_video_configuration(
            main={'size': (640, 480), 'format': 'RGB888'},
            buffer_count=3,
            queue=False,
        )
        self.camera.configure(config)
        self._lock = threading.Condition()
        self._stop = threading.Event()
        self._frame = None
        self._frame_at = 0.0
        self._seq = 0
        self._last_read_seq = 0
        self._error = None
        self.camera.start()
        self._thread = threading.Thread(target=self._capture_loop, daemon=True)
        self._thread.start()
        print('[CAMERA] 최신 프레임 전용 Picamera2 파이프라인 시작 (640x480)')

    def _capture_loop(self):
        while not self._stop.is_set():
            try:
                frame = self.camera.capture_array('main')
            except Exception as exc:
                if not self._stop.is_set():
                    self._error = exc
                    print(f'[CAMERA ERROR] 카메라 프레임 수신 실패: {exc}')
                with self._lock:
                    self._lock.notify_all()
                return
            with self._lock:
                self._frame = frame  # overwritten rather than queued
                self._frame_at = time.monotonic()
                self._seq += 1
                self._lock.notify_all()

    def read(self):
        deadline = time.monotonic() + 3.0
        with self._lock:
            while self._seq == self._last_read_seq and self._error is None and not self._stop.is_set():
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    print('[CAMERA ERROR] 새 프레임을 3초간 받지 못했습니다.')
                    return False, None
                self._lock.wait(timeout=remaining)
            if self._error is not None or self._stop.is_set():
                return False, None
            self._last_read_seq = self._seq
            if time.monotonic() - self._frame_at > 1.0:
                print('[CAMERA WARNING] 지나치게 오래된 프레임 폐기')
                return False, None
            # Consumer owns this snapshot; avoid unexpected overwrite.
            return True, self._frame.copy()

    def release(self):
        self._stop.set()
        with self._lock:
            self._lock.notify_all()
        try:
            self.camera.stop()
        finally:
            self._thread.join(timeout=2)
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
    parser.add_argument('--log-dir', default='warning_history', help='CSV 경고 이력 폴더')
    parser.add_argument('--stats-interval', type=float, default=10.0, help='속도 통계 출력 주기(초)')
    args = parser.parse_args()
    if args.threads < 1:
        parser.error('--threads must be at least 1')
    if not Path(args.model).is_file():
        parser.error(f'모델 파일이 없습니다: {args.model}')
    interpreter = make_interpreter(args.model, threads=args.threads)
    input_info = interpreter.get_input_details()[0]
    output_info = interpreter.get_output_details()[0]
    input_shape = list(map(int, input_info['shape']))

    if len(input_shape) != 4 or input_shape[0] != 1:
        raise RuntimeError(f'Unsupported input shape: {input_shape}')

    if input_shape[1] == 3:
        input_format = "NCHW"
        input_h, input_w = input_shape[2], input_shape[3]
    elif input_shape[3] == 3:
        input_format = "NHWC"
        input_h, input_w = input_shape[1], input_shape[2]
    else:
        raise RuntimeError(f'Unsupported input shape: {input_shape}')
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
    logger = EventLogger(args.log_dir)
    stats_start = time.monotonic()
    stats_frames = 0
    stats_inference = 0.0
    tracker = SimpleTracker()
    last_level1_send = last_level2_send = 0.
    last_crosswalk_state = None
    crosswalk_missing_since = None
    crosswalk_waiting = False
    signal = SignalState()
    state_since = time.monotonic()
    go_since = None
    camera_restarts = 0
    try:
        server = AppServer(logger)
        print('[SYSTEM] TFLite 실시간 감지 시작 (Ctrl+C 종료)')
        while True:
            server.poll()
            if server.connected_new:
                # A new subscriber should get the current state, not stale cooldowns.
                last_level1_send = last_level2_send = 0.
                last_crosswalk_state = None
                state_since = time.monotonic()
                go_since = None
            capture_start = time.monotonic()
            ret, frame = cap.read()
            capture_seconds = time.monotonic() - capture_start
            if capture_seconds > 1.0:
                print(f'[LATENCY] 카메라 프레임 대기 {capture_seconds:.2f}초')
            if not ret:
                server.invalidate_camera()
                if camera_restarts >= 1:
                    print('[ERROR] 카메라 재시작 후에도 영상 수신 실패. 안전을 위해 탐지 중지.')
                    break
                camera_restarts += 1
                print('[CAMERA] 영상 수신 실패. 카메라 재시작을 1회 시도합니다.')
                try:
                    cap.release()
                    time.sleep(0.5)
                    cap = open_camera(args.backend, args.camera)
                    tracker = SimpleTracker()  # 이전 카메라의 추적 이력 폐기
                    signal = SignalState()
                    crosswalk_waiting = False
                    last_crosswalk_state = None
                    state_since = time.monotonic()
                    crosswalk_missing_since = None
                    last_level1_send = last_level2_send = 0.
                    go_since = None
                    continue
                except Exception as exc:
                    print(f'[CAMERA ERROR] 카메라 재시작 실패: {exc}')
                    break
            height, width = frame.shape[:2]
            input_array, ratio, pad_x, pad_y = preprocess(frame, (input_h, input_w))

            if input_format == "NCHW":
                input_array = np.transpose(input_array, (0, 3, 1, 2))

            interpreter.set_tensor(
                input_info['index'],
                quantize(input_array, input_info)
            )
            inference_start = time.monotonic()
            interpreter.invoke()
            inference_seconds = time.monotonic() - inference_start
            stats_frames += 1
            stats_inference += inference_seconds
            if inference_seconds > 1.0:
                print(f'[LATENCY] 추론 {inference_seconds:.2f}초 (CPU 성능 확인 필요)')
            output = dequantize(interpreter.get_tensor(output_info['index']), output_info)
            detections = decode_output(output, len(names), input_w, input_h,
                                       width, height, ratio, pad_x, pad_y)
            now = time.monotonic()
            if args.stats_interval > 0 and now - stats_start >= args.stats_interval:
                elapsed = now - stats_start
                print(f'[PERF] 처리 FPS {stats_frames / elapsed:.2f}, 평균 추론 '
                      f'{stats_inference / max(1, stats_frames):.2f}초, '
                      f'WS 전송대기 {server.pending.qsize()}건, 기록대기 {logger.pending.qsize()}건')
                stats_start = now
                stats_frames = 0
                stats_inference = 0.0
            detections = tracker.update(detections, now, (width, height))
            lane_x1, lane_x2 = width * .30, width * .70
            lane_y1 = height * .35
            danger_objects, static_objects = [], []
            crosswalk_detected = red_light_detected = green_light_detected = False
            crosswalks = [d for d in detections if names[d['cls_id']] == 'crosswalk'
                          and sum(d['box'][1::2]) > height * .90
                          and d['box'][0] < lane_x2 and d['box'][0] + d['box'][2] > lane_x1]
            # Geometric filtering is conservative; it cannot identify pedestrian signals.
            lights = []
            if len(crosswalks) == 1:
                wx, wy, ww, wh = crosswalks[0]['box']
                lights = [d for d in detections if names[d['cls_id']] in ('red_light', 'green_light')
                          and max(0, wx - width * .1) < d['box'][0] + d['box'][2] / 2 < min(width, wx + ww + width * .1)
                          and d['box'][1] + d['box'][3] < wy + wh / 2]
            crosswalk_detected = bool(crosswalks)
            red_light_detected = any(names[d['cls_id']] == 'red_light' for d in lights)
            green_light_detected = len(lights) == 1 and names[lights[0]['cls_id']] == 'green_light'
            for det in detections:
                x, y, w, h = det['box']
                x2, y2 = x + w, y + h
                cx, cy = x + w / 2, y + h / 2
                label = names[det['cls_id']]
                inside_lane = x < lane_x2 and x2 > lane_x1 and y2 > lane_y1
                lateral_time = crossing_time(det, (width, height)) if label in LEVEL1_CLASS else None
                if lateral_time is not None:
                    # Keep this distinct from optical expansion TTC.
                    det['risk_time'] = lateral_time
                    danger_objects.append(det)
                elif inside_lane:
                    if label in LEVEL1_CLASS:
                        if det['ttc'] is not None and 0 < det['ttc'] < 4:
                            det['risk_time'] = det['ttc']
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
            observed = 'RED' if red_light_detected else ('GREEN' if green_light_detected else None)
            previous_state = signal.state
            state = signal.update(observed if crosswalk_detected else None, now)
            if state != previous_state:
                state_since = now
                last_crosswalk_state = None
            if crosswalk_detected:
                crosswalk_missing_since = None
                if state == 'RED' and observed == 'RED':
                    crosswalk_waiting = True
            else:
                if crosswalk_missing_since is None:
                    crosswalk_missing_since = now
                if now - crosswalk_missing_since > 1.5:
                    last_crosswalk_state = None
                    crosswalk_waiting = False
                    signal = SignalState()
                    state = 'ONLY'

            # Retained display state must never turn a fresh/ambiguous sample into GO.
            green_confirmed = observed == 'GREEN' and signal.confirmed(observed, now)
            go_allowed = (crosswalk_waiting and green_confirmed
                          and crosswalk_detected and not danger_objects and not static_objects)
            server.update_scene((state, observed) if crosswalk_detected else None, danger_objects, static_objects,
                                go_allowed)
            if go_allowed:
                if go_since is None:
                    go_since = now
            else:
                go_since = None

            # Legacy ttc field also carries estimated corridor-entry time for cross traffic.
            min_ttc = min((x['risk_time'] for x in danger_objects), default=None)
            sent_priority = False
            if min_ttc is not None and now - last_level1_send >= .5:
                if server.send_signal_to_app('LEVEL1', '즉시 정지!', min_ttc, ','.join(sorted({names[x['cls_id']] for x in danger_objects}))):
                    last_level1_send = now
                sent_priority = True
            elif static_objects and now - last_level2_send >= 2.0:
                if server.send_signal_to_app('LEVEL2', '전방에 장애물이 있습니다.', objects=','.join(sorted({names[x['cls_id']] for x in static_objects}))):
                    last_level2_send = now
                sent_priority = True

            if crosswalk_detected:
                if (state != last_crosswalk_state and not sent_priority
                        and (state == 'ONLY' or signal.confirmed(observed, now))):
                    messages = {'ONLY': '전방에 횡단보도입니다.',
                                'RED': '전방에 횡단보도. 빨간불입니다.',
                                'GREEN': '전방에 횡단보도. 초록불입니다.'}
                    if server.was_sent('CROSSWALK', messages[state], state_since):
                        last_crosswalk_state = state
                    else:
                        server.send_signal_to_app('CROSSWALK', messages[state], objects='crosswalk,' + state.lower())

            # Never issue GO merely because a red signal disappeared.
            # This is an observed-signal notification, NOT a guarantee of crossing safety.
            if go_allowed:
                if server.was_sent('GO', '초록불입니다. 주변안전을 확인하세요.', go_since):
                    crosswalk_waiting = False
                else:
                    server.send_signal_to_app('GO', '초록불입니다. 주변안전을 확인하세요.', objects='crosswalk,green_light')

            if args.display:
                cv2.rectangle(frame, (int(lane_x1), int(lane_y1)), (int(lane_x2), height - 1), (255, 200, 0), 1)
                cv2.imshow('SEEQ Pi Node (TFLite)', frame)
                if cv2.waitKey(1) & 0xFF == 27:
                    break
    except KeyboardInterrupt:
        print('\n[SYSTEM] 종료 요청')
    finally:
        try:
            cap.release()
        except Exception as exc:
            print(f'[CAMERA WARNING] 종료 중 카메라 해제 오류: {exc}')
        if server is not None:
            server.close()
        logger.close()
        if args.display:
            cv2.destroyAllWindows()


if __name__ == '__main__':
    main()
