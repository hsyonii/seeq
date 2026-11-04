"""Offline video preview of the current SEEQ TFLite detection and alert logic."""
import argparse
from collections import deque
import queue
import subprocess
import threading
from pathlib import Path

import cv2
import numpy as np

from seeq_final_fixed import (
    LEVEL1_CLASS,
    LEVEL2_CLASS,
    URGENT_EVENTS,
    SignalState,
    SimpleTracker,
    crossing_time,
    decode_output,
    dequantize,
    load_classes,
    make_interpreter,
    preprocess,
    quantize,
)


class FfmpegVideoReader:
    def __init__(self, path, width, height, fps):
        try:
            import imageio_ffmpeg
        except ImportError as exc:
            raise RuntimeError(
                'AV1 영상 재생에는 imageio-ffmpeg가 필요합니다: '
                'python -m pip install imageio-ffmpeg'
            ) from exc

        self.width = width
        self.height = height
        self.frame_bytes = width * height * 3
        command = [
            imageio_ffmpeg.get_ffmpeg_exe(),
            '-hide_banner', '-loglevel', 'error', '-i', str(path),
            '-an', '-vf', f'fps={fps},scale={width}:{height}:flags=fast_bilinear',
            '-f', 'rawvideo', '-pix_fmt', 'bgr24', 'pipe:1',
        ]
        self.process = subprocess.Popen(
            command, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL
        )

    def read(self):
        data = self.process.stdout.read(self.frame_bytes)
        if len(data) == 0:
            if self.process.poll() is None:
                self.process.wait()
            if self.process.returncode:
                raise RuntimeError(
                    f'FFmpeg 영상 디코딩 실패 (exit code {self.process.returncode})'
                )
            return None
        if len(data) != self.frame_bytes:
            raise RuntimeError('영상의 마지막 프레임 데이터가 잘렸습니다.')
        return np.frombuffer(data, dtype=np.uint8).reshape(
            self.height, self.width, 3
        )

    def close(self):
        if self.process.stdout is not None:
            self.process.stdout.close()
        if self.process.poll() is None:
            self.process.terminate()
        self.process.wait(timeout=5)


class PreviewAlerts:
    """Simulate AppServer throttling and priority without sending network events."""
    INTERVALS = {'LEVEL1': 1.5, 'LEVEL2': 3.0, 'CROSSWALK': 2.0, 'GO': 3.0}

    def __init__(self):
        self.last_sent = {}
        self.last_urgent_at = -1e9
        self.queued = set()
        self.history = deque(maxlen=6)
        self.current_time = 0.0

    def set_time(self, now):
        self.current_time = now

    def send_signal_to_app(self, event_type, message, ttc=None, objects=''):
        now = self.current_time
        key = (event_type, message)
        if key in self.queued or now - self.last_sent.get(key, -1e9) < self.INTERVALS.get(event_type, 2.0):
            return False
        if event_type not in URGENT_EVENTS and now - self.last_urgent_at < 2.0:
            return False

        self.queued.add(key)
        self.last_sent[key] = now
        if event_type in URGENT_EVENTS:
            self.last_urgent_at = now
        self.history.append((now, event_type, message, ttc, objects))
        self.queued.discard(key)
        print(f'[PREVIEW ALERT] {event_type}: {message}')
        return True

    def was_sent(self, event, message, since):
        return self.last_sent.get((event, message), -1e9) >= since

    def update_scene(self, state, danger, obstacle, go_allowed):
        pass


class SpeechOutput:
    def __init__(self):
        self.messages = queue.Queue()
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def say(self, message):
        self.messages.put(message)

    def _run(self):
        try:
            import pyttsx3
        except ImportError as exc:
            print(f'[VOICE ERROR] pyttsx3를 불러올 수 없습니다: {exc}')
            return
        engine = pyttsx3.init()
        engine.setProperty('rate', 180)
        while True:
            message = self.messages.get()
            try:
                if message is None:
                    return
                engine.say(message)
                engine.runAndWait()
            except Exception as exc:
                print(f'[VOICE ERROR] 음성 출력 실패: {exc}')
            finally:
                self.messages.task_done()

    def close(self):
        self.messages.put(None)
        self.thread.join(timeout=5)


def draw_text(frame, text, origin, color=(255, 255, 255), scale=0.55, thickness=1):
    cv2.putText(frame, text, origin, cv2.FONT_HERSHEY_SIMPLEX, scale, color, thickness, cv2.LINE_AA)


def main():
    parser = argparse.ArgumentParser(
        description='Preview current SEEQ detection and alerts against a video file.'
    )
    parser.add_argument('--video', default='seongsu.mp4')
    parser.add_argument('--model', default='best_int8.tflite')
    parser.add_argument('--classes', default='classes.txt')
    parser.add_argument('--output', default='seongsu_preview.mp4')
    parser.add_argument('--fps', type=float, default=10.0, help='Video sampling and output FPS')
    parser.add_argument('--threads', type=int, default=2)
    parser.add_argument('--speak', action='store_true', help='Speak simulated alerts on this PC')
    parser.add_argument('--no-display', action='store_true', help='Only save the annotated video')
    parser.add_argument('--max-frames', type=int, default=0, help='Stop after N sampled frames; 0 means all')
    args = parser.parse_args()

    for path in (args.video, args.model, args.classes):
        if not Path(path).is_file():
            parser.error(f'파일이 없습니다: {path}')
    if args.fps <= 0 or args.threads < 1 or args.max_frames < 0:
        parser.error('--fps and --threads must be positive; --max-frames cannot be negative')

    interpreter = make_interpreter(args.model, threads=args.threads)
    input_info = interpreter.get_input_details()[0]
    output_info = interpreter.get_output_details()[0]
    input_shape = list(map(int, input_info['shape']))
    if len(input_shape) != 4 or input_shape[0] != 1:
        raise RuntimeError(f'Unsupported input shape: {input_shape}')
    if input_shape[1] == 3:
        input_format = 'NCHW'
        input_h, input_w = input_shape[2], input_shape[3]
    elif input_shape[3] == 3:
        input_format = 'NHWC'
        input_h, input_w = input_shape[1], input_shape[2]
    else:
        raise RuntimeError(f'Unsupported input shape: {input_shape}')

    output_shape = list(map(int, output_info['shape']))
    if len(output_shape) != 3:
        raise RuntimeError(f'Unexpected model output shape: {output_shape}')
    num_classes = min(output_shape[1], output_shape[2]) - 4
    names = load_classes(Path(args.classes), num_classes)
    print(f'[MODEL] {input_shape} -> {output_shape}; classes={len(names)}')
    print('[PREVIEW] Alerts are simulated locally; no WebSocket/app messages are sent.')

    width, height = 960, 540
    reader = FfmpegVideoReader(args.video, width, height, args.fps)
    writer = cv2.VideoWriter(
        args.output, cv2.VideoWriter_fourcc(*'mp4v'), args.fps, (width, height)
    )
    if not writer.isOpened():
        reader.close()
        raise RuntimeError(f'Cannot create preview video: {args.output}')

    alerts = PreviewAlerts()
    speech = SpeechOutput() if args.speak else None
    tracker = SimpleTracker()
    signal = SignalState()
    last_level1_send = last_level2_send = 0.0
    last_crosswalk_state = None
    crosswalk_missing_since = None
    crosswalk_waiting = False
    state_since = 0.0
    go_since = None
    frame_index = 0
    window_name = 'SEEQ current-logic preview (ESC to stop)'

    try:
        while args.max_frames == 0 or frame_index < args.max_frames:
            frame = reader.read()
            if frame is None:
                break
            now = frame_index / args.fps
            frame_index += 1
            alerts.set_time(now)
            frame_height, frame_width = frame.shape[:2]

            input_array, ratio, pad_x, pad_y = preprocess(frame, (input_h, input_w))
            if input_format == 'NCHW':
                input_array = np.transpose(input_array, (0, 3, 1, 2))
            interpreter.set_tensor(input_info['index'], quantize(input_array, input_info))
            interpreter.invoke()
            output = dequantize(interpreter.get_tensor(output_info['index']), output_info)
            detections = decode_output(
                output, len(names), input_w, input_h, frame_width, frame_height,
                ratio, pad_x, pad_y
            )
            detections = tracker.update(detections, now, (frame_width, frame_height))

            lane_x1, lane_x2 = frame_width * .30, frame_width * .70
            lane_y1 = frame_height * .35
            danger_objects, static_objects = [], []
            crosswalks = [
                det for det in detections
                if names[det['cls_id']] == 'crosswalk'
                and sum(det['box'][1::2]) > frame_height * .90
                and det['box'][0] < lane_x2
                and det['box'][0] + det['box'][2] > lane_x1
            ]
            lights = []
            if len(crosswalks) == 1:
                wx, wy, ww, wh = crosswalks[0]['box']
                lights = [
                    det for det in detections
                    if names[det['cls_id']] in ('red_light', 'green_light')
                    and max(0, wx - frame_width * .1)
                    < det['box'][0] + det['box'][2] / 2
                    < min(frame_width, wx + ww + frame_width * .1)
                    and det['box'][1] + det['box'][3] < wy + wh / 2
                ]
            crosswalk_detected = bool(crosswalks)
            red_light_detected = any(names[det['cls_id']] == 'red_light' for det in lights)
            green_light_detected = (
                len(lights) == 1 and names[lights[0]['cls_id']] == 'green_light'
            )

            danger_ids, static_ids = set(), set()
            for det in detections:
                x, y, w, h = det['box']
                x2, y2 = x + w, y + h
                label = names[det['cls_id']]
                inside_lane = x < lane_x2 and x2 > lane_x1 and y2 > lane_y1
                lateral_time = crossing_time(det, (frame_width, frame_height)) if label in LEVEL1_CLASS else None
                if lateral_time is not None:
                    det['risk_time'] = lateral_time
                    danger_objects.append(det)
                    danger_ids.add(det['track_id'])
                elif inside_lane:
                    if label in LEVEL1_CLASS:
                        if det['ttc'] is not None and 0 < det['ttc'] < 4:
                            det['risk_time'] = det['ttc']
                            danger_objects.append(det)
                            danger_ids.add(det['track_id'])
                        elif y2 > frame_height * .85:
                            static_objects.append(det)
                            static_ids.add(det['track_id'])
                    elif label in LEVEL2_CLASS and y2 > frame_height * .85:
                        static_objects.append(det)
                        static_ids.add(det['track_id'])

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

            green_confirmed = observed == 'GREEN' and signal.confirmed(observed, now)
            go_allowed = (
                crosswalk_waiting and green_confirmed and crosswalk_detected
                and not danger_objects and not static_objects
            )
            alerts.update_scene(
                (state, observed) if crosswalk_detected else None,
                danger_objects, static_objects, go_allowed
            )
            if go_allowed:
                if go_since is None:
                    go_since = now
            else:
                go_since = None

            min_ttc = min((det['risk_time'] for det in danger_objects), default=None)
            if min_ttc is not None and now - last_level1_send >= .5:
                if alerts.send_signal_to_app(
                    'LEVEL1', '정지! 정지!', min_ttc,
                    ','.join(sorted({names[det['cls_id']] for det in danger_objects}))
                ):
                    last_level1_send = now
                    if speech:
                        speech.say('정지! 정지!')
            elif static_objects and now - last_level2_send >= 2.0:
                if alerts.send_signal_to_app(
                    'LEVEL2', '전방에 장애물 탐지.',
                    objects=','.join(sorted({names[det['cls_id']] for det in static_objects}))
                ):
                    last_level2_send = now
                    if speech:
                        speech.say('전방에 장애물 탐지.')

            if crosswalk_detected and (
                state != last_crosswalk_state
                and (state == 'ONLY' or signal.confirmed(observed, now))
            ):
                messages = {
                    'ONLY': '전방에 횡단보도 탐지.',
                    'RED': '전방에 횡단보도. 빨간불입니다.',
                    'GREEN': '전방에 횡단보도. 초록불입니다.',
                }
                message = messages[state]
                if alerts.was_sent('CROSSWALK', message, state_since):
                    last_crosswalk_state = state
                else:
                    if alerts.send_signal_to_app('LEVEL1', '정지! 정지!'):
                        if speech:
                            speech.say('정지! 정지!')
                    if alerts.send_signal_to_app(
                        'CROSSWALK', message, objects='crosswalk,' + state.lower()
                    ):
                        if speech:
                            speech.say(message)

            if go_allowed:
                go_message = '초록불입니다. 주변안전을 확인하세요.'
                if alerts.was_sent('GO', go_message, go_since):
                    crosswalk_waiting = False
                elif alerts.send_signal_to_app('GO', go_message, objects='crosswalk,green_light'):
                    if speech:
                        speech.say(go_message)

            lane_overlay = frame.copy()
            cv2.rectangle(
                lane_overlay, (int(lane_x1), int(lane_y1)),
                (int(lane_x2), frame_height - 1), (255, 200, 0), 2
            )
            frame = cv2.addWeighted(lane_overlay, .18, frame, .82, 0)
            for det in detections:
                x, y, w, h = det['box']
                label = names[det['cls_id']]
                if det['track_id'] in danger_ids:
                    color = (0, 0, 255)
                    risk = det.get('risk_time')
                    suffix = f' RISK:{risk:.1f}s' if risk is not None else ''
                elif det['track_id'] in static_ids:
                    color = (0, 200, 255)
                    suffix = ' LEVEL2'
                elif label in ('crosswalk', 'red_light', 'green_light'):
                    color = (255, 255, 0)
                    suffix = ''
                else:
                    color = (0, 255, 0)
                    suffix = ''
                cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
                draw_text(
                    frame, f'{label} {det["confidence"]:.2f}{suffix}',
                    (x, max(18, y - 5)), color, .48, 1
                )

            if danger_objects:
                status, status_color = 'LEVEL1 / STOP', (0, 0, 255)
            elif static_objects:
                status, status_color = 'LEVEL2 / OBSTACLE', (0, 200, 255)
            elif crosswalk_detected:
                status, status_color = f'CROSSWALK / {state}', (255, 255, 0)
            else:
                status, status_color = 'SAFE', (0, 255, 0)
            cv2.rectangle(frame, (0, 0), (width, 52), (20, 20, 20), -1)
            draw_text(frame, status, (12, 22), status_color, .65, 2)
            draw_text(
                frame, 'SIMULATION ONLY - no app/WebSocket messages sent',
                (12, 44), (220, 220, 220), .42, 1
            )
            recent = [item for item in alerts.history if now - item[0] <= 5.0]
            for index, (_, event, message, _, _) in enumerate(recent[-4:]):
                color = (0, 0, 255) if event == 'LEVEL1' else (
                    (255, 255, 0) if event == 'CROSSWALK' else (0, 200, 255)
                )
                draw_text(frame, f'{event}: {message}', (12, 75 + index * 23), color, .5, 1)
            draw_text(
                frame, f'Video time: {now:.1f}s  Frame: {frame_index}',
                (width - 275, height - 12), (255, 255, 255), .45, 1
            )

            writer.write(frame)
            if not args.no_display:
                cv2.imshow(window_name, frame)
                if cv2.waitKey(1) & 0xFF == 27:
                    break
    finally:
        reader.close()
        writer.release()
        if speech:
            speech.close()
        if not args.no_display:
            cv2.destroyAllWindows()
    print(f'[PREVIEW] Annotated video saved: {args.output}')


if __name__ == '__main__':
    main()
