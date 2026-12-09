# 실시간 위험 경고 전송 로직 리뷰 요청

라즈베리파이에서 카메라 영상으로 차량과 장애물을 탐지하고, WebSocket으로 모바일 앱에 경고를 보냅니다. 앱은 경고를 음성으로 안내합니다. 백엔드 개발자 포트폴리오에 담을 수 있도록, 아래 코드의 전송 문제를 재현하고 실제로 수정할 수 있는 방안을 리뷰해 주세요.

## 해결하고 싶은 문제

네트워크가 느려도 영상 탐지는 계속되어야 합니다. 송신을 별도 스레드로 분리했지만, 전송이 밀리면 긴급 경고도 큐가 꽉 차거나 1.5초가 지나 폐기될 수 있습니다. 차량이 계속 접근 중이라면 최신 관측을 기준으로 다시 경고하고 싶습니다. 차량이 이미 지나갔다면 네트워크가 회복된 뒤 지난 경고가 재생되는 것을 막고 싶습니다.

## 리뷰 질문

1. 현재 코드를 기준으로 송신 지연, 큐 포화, 연결 끊김과 재접속에서 긴급 경고가 각각 언제 누락되는지 시간 순서대로 설명해 주세요. 위험이 잠깐만 감지되는 경우와 계속 감지되는 경우를 비교해 주세요. 메인 루프의 0.5초 간격, 큐에 있는 동일 메시지의 중복 제한, 송신 후 제한, 재접속 후 시간 동기화가 재시도에 어떤 영향을 주는지도 확인해 주세요.
2. 오래된 큐 항목을 최신 경고로 교체하는 방식과, 최신 위험 상태를 별도로 저장해 송신 직전에 검사하는 방식을 비교해 주세요. 이 프로젝트에 맞는 방식 하나를 골라 주세요. 송신 중 상황이 바뀌거나 일반 안내 송신이 길어지는 경우도 고려해 주세요.
3. 추천 방식의 최소 수정안을 함수 단위의 코드나 diff로 제시해 주세요. 상태를 갱신하고 해제하는 시점, 여러 스레드가 상태를 읽고 쓰는 방식, 재접속 후 처리, 중복 음성 안내 제한을 설명해 주세요. 서버의 큐 등록 성공과 WebSocket 송신 성공, 앱 수신과 음성 재생을 각각 어떻게 확인할 수 있는지 설명하고, 앱의 수신 확인(ACK)이 필요한 범위를 짚어 주세요.
4. 송신 지연과 연결 끊김을 인위적으로 재현하는 테스트를 제안해 주세요. 위험이 계속된 경우, 위험이 끝난 경우, 끊긴 동안에만 잠깐 감지된 경우의 기대 결과를 각각 적어 주세요. 개선 전후의 탐지 FPS, 경고 지연, 누락 또는 폐기 건수를 어떤 로그와 기준점으로 비교할지도 알려 주세요.
5. 개선 뒤에도 남는 한계를 설명해 주세요. 실제 포트폴리오에는 재현과 수정 후 측정으로 확인한 내용만 쓰려고 합니다. 코드에서 확인 가능한 동작과 테스트가 필요한 예상 결과를 구분해 주세요.

## 현재 코드 발췌

같은 파일에서 관련 구간을 발췌했습니다. 메인 루프는 원본 들여쓰기를 유지했습니다.

### 로그 기록과 WebSocket 서버

```python
URGENT_EVENTS = {'LEVEL1', 'CROSSWALK'}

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
            # LEVEL1 and CROSSWALK share the urgent queue; both outrank ordinary prompts.
            if event_type not in URGENT_EVENTS and (now - self._last_urgent_at < 2.0 or
                                                    any(k[0] in URGENT_EVENTS for k in self._queued_alerts)):
                return False
            self._queued_alerts.add(key)
        with self._lock:
            version = self._scene_version
            camera_generation = self._camera_generation
        task = (client, generation, data, objects, now, version, camera_generation)
        try:
            (self.urgent_pending if event_type in URGENT_EVENTS else self.pending).put_nowait(task)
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
                    # Scene changes invalidate ordinary prompts, not urgent alerts.
                    if data['event'] not in URGENT_EVENTS:
                        current = current and version == self._scene_version
                    if data['event'] not in URGENT_EVENTS and (
                            time.monotonic() - self._last_urgent_at < 2.0
                            or not self.urgent_pending.empty()):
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
                    if data['event'] in URGENT_EVENTS:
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
```

### 메인 루프의 초기화, 재접속 및 카메라 복구

```python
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

```

### 위험 판단과 경고 등록

```python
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
            if min_ttc is not None and now - last_level1_send >= .5:
                if server.send_signal_to_app('LEVEL1', '정지! 정지!', min_ttc, ','.join(sorted({names[x['cls_id']] for x in danger_objects}))):
                    last_level1_send = now
            elif static_objects and now - last_level2_send >= 2.0:
                if server.send_signal_to_app('LEVEL2', '전방에 장애물 탐지.', objects=','.join(sorted({names[x['cls_id']] for x in static_objects}))):
                    last_level2_send = now

            if crosswalk_detected:
                if (state != last_crosswalk_state
                        and (state == 'ONLY' or signal.confirmed(observed, now))):
                    messages = {'ONLY': '전방에 횡단보도 탐지.',
                                'RED': '전방에 횡단보도. 빨간불입니다.',
                                'GREEN': '전방에 횡단보도. 초록불입니다.'}
                    if server.was_sent('CROSSWALK', messages[state], state_since):
                        last_crosswalk_state = state
                    else:
                        server.send_signal_to_app('LEVEL1', '정지! 정지!')
                        server.send_signal_to_app('CROSSWALK', messages[state], objects='crosswalk,' + state.lower())

            # Never issue GO merely because a red signal disappeared.
            # This is an observed-signal notification, NOT a guarantee of crossing safety.
            if go_allowed:
                if server.was_sent('GO', '초록불입니다. 주변안전을 확인하세요.', go_since):
                    crosswalk_waiting = False
                else:
```
