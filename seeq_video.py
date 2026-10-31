from ultralytics import YOLO
import cv2
import numpy as np
import time
import winsound
import pyttsx3
import threading  # 오디오 병목(프레임 끊김) 해결을 위한 스레드 모듈

# =============================
# 모델 로드
# =============================
model = YOLO('best.pt')

# 메인 루프 멈춤(Blocking)을 방지하는 백그라운드 TTS 함수 정의
def speak_background(text):
    def _speak():
        engine = pyttsx3.init()
        engine.setProperty('rate', 180)
        engine.say(text)
        engine.runAndWait()
    
    t = threading.Thread(target=_speak, daemon=True)
    t.start()

# =============================
# 전역 변수 초기화
# =============================
ttc_area = {}
ttc_time = {}
prev_center = {}
announced_ids = set()

last_level1_beep = 0
last_level2_beep = 0
last_stop_voice = 0
last_obstacle_voice = 0
last_crosswalk_voice = 0

last_crosswalk_state = None
crosswalk_waiting = False

# =============================
# 클래스 분류 정의
# =============================
LEVEL1_CLASS = {
    'bicycle',
    'scooter',
    'motocycle',
    'car'
}

LEVEL2_CLASS = {
    'person',
    'bollard',
    'pole',
    'traffic_cone',
    'obstacle'
}

# =============================
# 영상 소스 및 비디오 라이터 세팅 (라즈베리캠 원본 스펙 자동 연동)
# =============================
cap = cv2.VideoCapture('day.mp4')

# OpenCV 가속 최적화 활성화
cv2.setUseOptimized(True)
cv2.setNumThreads(4)

# 원본 해상도 그대로 사용
width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
fps = cap.get(cv2.CAP_PROP_FPS)

fourcc = cv2.VideoWriter_fourcc(*'mp4v')
out = cv2.VideoWriter('DayResult.mp4', fourcc, fps, (width, height))

# 보행 경로 가이드라인 영역 (ROI) 비율 설정 (슬림 너비 반영)
lane_x1 = int(width * 0.30)
lane_x2 = int(width * 0.70)
lane_y1 = int(height * 0.35)
lane_y2 = height

# =============================
# 탐지 및 저장 구간 설정 (2:02 ~ 3:10 초 변환 반영)
# =============================
start_frame = int(fps * 124)  # 2분 02초 지점 (122초)부터 시작
end_frame = int(fps * 250)    # 3분 10초 지점 (190초)까지만 저장
current_frame_count = 0       # 현재 프레임 카운터 초기화

# =============================
# 메인 루프 start
# =============================
while True:
    ret, frame = cap.read()
    if not ret:
        break

    # =============================
    # ★ [복구 완료] 현재 프레임 번호 증가 및 구간 인덱싱 제어
    # =============================
    current_frame_count += 1

    # 설정한 시작 프레임(2분 02초) 전이라면 연산을 건너뜁니다.
    if current_frame_count < start_frame:
        continue

    # 설정한 종료 프레임(3분 10초)을 넘어가면 루프를 탈출하고 저장을 마칩니다.
    if current_frame_count > end_frame:
        break

    # YOLOv8 추적(Track) 활성화 (imgsz=320 속도 튜닝 유지)
    results = model.track(frame, persist=True, verbose=False, imgsz=320)
    result = results[0]

    danger_objects = []
    static_objects = []

    crosswalk_detected = False
    red_light_detected = False
    green_light_detected = False

    # 안전 가이드라인 반투명 시각화 overlay 처리
    overlay = frame.copy()
    cv2.rectangle(overlay, (lane_x1, lane_y1), (lane_x2, lane_y2), (255, 200, 0), -1)
    alpha = 0.15
    frame = cv2.addWeighted(overlay, alpha, frame, 1 - alpha, 0)

    for box in result.boxes:
        if box.id is None:
            continue

        track_id = int(box.id[0])
        cls_id = int(box.cls[0])
        cls_name = model.names[cls_id]
        conf = float(box.conf[0])

        if conf < 0.5:
            continue

        x1, y1, x2, y2 = map(int, box.xyxy[0])
        cx = int((x1 + x2) / 2)
        cy = int((y1 + y2) / 2)
        area = (x2 - x1) * (y2 - y1)

        # -------------------------
        # 신호등 / 횡단보도 검출 지점 (90% 하단 진입 규칙 적용)
        # -------------------------
        if cls_name == 'crosswalk':
            if y2 > int(height * 0.90):
                crosswalk_detected = True
        elif cls_name == 'red_light':
            red_light_detected = True
        elif cls_name == 'green_light':
            green_light_detected = True

        # -------------------------
        # TTC 계산 (면적 변화율 기반)
        # -------------------------
        current_time = time.time()
        ttc = None

        if track_id in ttc_area:
            dt = current_time - ttc_time[track_id]
            if dt > 0:
                area_change = area - ttc_area[track_id]
                if area_change > area * 0.02:
                    growth_rate = area_change / dt
                    if growth_rate > 0:
                        ttc = area / growth_rate

        ttc_area[track_id] = area
        ttc_time[track_id] = current_time

        # -------------------------
        # 객체 이동량 검출
        # -------------------------
        motion = 999
        if track_id in prev_center:
            dx = cx - prev_center[track_id][0]
            dy = cy - prev_center[track_id][1]
            motion = np.sqrt(dx * dx + dy * dy)
        prev_center[track_id] = (cx, cy)

        # -------------------------
        # 보행 경로(Danger Zone) 내부 판정
        # -------------------------
        inside_lane = (lane_x1 < cx < lane_x2 and lane_y1 < cy < lane_y2)
        if not inside_lane:
            continue

        color = (255, 0, 0)
        level_text = ''

        # -------------------------
        # LEVEL 1 역동적 위험 객체 판정 (멈춘 차량도 하단 85% 규칙 적용)
        # -------------------------
        if cls_name in LEVEL1_CLASS:
            moving_object = motion > 5
            if moving_object and ttc is not None and 0 < ttc < 4:
                danger_objects.append((cls_name, area, ttc, track_id))
                level_text = 'LEVEL1'

                if ttc < 1:
                    color = (0, 0, 255)       # 빨간색
                elif ttc < 2:
                    color = (0, 165, 255)     # 주황색
                else:
                    color = (0, 255, 255)     # 노란색

                if track_id not in announced_ids:
                    voice_map = {
                        'car': '전방에 차량 접근중',
                        'scooter': '전방에 킥보드 접근중',
                        'bicycle': '전방에 자전거 접근중',
                        'motocycle': '전방에 오토바이 접근중'
                    }
                    speak_background(voice_map.get(cls_name, '전방에 위험물 접근중'))
                    announced_ids.add(track_id)
            else:
                if y2 > int(height * 0.85):
                    static_objects.append((cls_name, area))
                    level_text = 'LEVEL2'
                    color = (0, 255, 255)
                else:
                    level_text = 'FAR_OBJ'
                    color = (0, 255, 0)

        # -------------------------
        # LEVEL 2 정적 장애물 판정 (화면 하단 85% 맞닿음 규칙 적용)
        # -------------------------
        elif cls_name in LEVEL2_CLASS:
            if y2 > int(height * 0.85):
                static_objects.append((cls_name, area))
                level_text = 'LEVEL2'
                color = (0, 255, 255)
            else:
                level_text = 'FAR_OBJ'
                color = (0, 255, 0)

        # -------------------------
        # 개별 객체 실시간 시각화 라벨링
        # -------------------------
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 1)
        cv2.putText(frame, cls_name, (x1, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1)

        if level_text:
            cv2.putText(frame, level_text, (x1, y2 + 15), cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1)

        if ttc is not None:
            cv2.putText(frame, f'TTC:{ttc:.1f}s', (x1, y1 - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1)

    # =============================
    # 종합 위험도 판단 및 오디오/비프 피드백 제어
    # =============================
    status = 'SAFE'
    current_time = time.time()

    if len(danger_objects) > 0:
        status = 'LEVEL1'
        min_ttc = min([obj[2] for obj in danger_objects])

        if min_ttc < 0.7:
            interval = 0.1
        elif min_ttc < 1.5:
            interval = 0.3
        elif min_ttc < 3:
            interval = 0.6
        else:
            interval = 1.0

        if current_time - last_level1_beep > interval:
            if min_ttc < 0.7:
                winsound.Beep(2500, 300)
            else:
                winsound.Beep(2500, 100)
            last_level1_beep = current_time

        if current_time - last_stop_voice > 5:
            speak_background('즉시 정지')
            last_stop_voice = current_time

    elif len(static_objects) > 0:
        status = 'LEVEL2'
        if current_time - last_level2_beep > 2:
            winsound.Beep(1200, 250)
            time.sleep(0.05)
            winsound.Beep(1200, 100)
            last_level2_beep = current_time

        if current_time - last_obstacle_voice > 8:
            speak_background('전방에 장애물이 있습니다')
            last_obstacle_voice = current_time

    elif crosswalk_detected:
        status = 'CROSSWALK'
        current_state = 'ONLY'

        if red_light_detected:
            current_state = 'RED'
            crosswalk_waiting = True  
        elif green_light_detected:
            current_state = 'GREEN'

        if current_state != last_crosswalk_state:
            if current_state == 'ONLY':
                winsound.Beep(2000, 150)
                winsound.Beep(2000, 150)
                speak_background('전방에 횡단보도입니다')
            elif current_state == 'GREEN':
                speak_background('전방에 횡단보도. 초록불입니다')
            elif current_state == 'RED':
                winsound.Beep(2000, 150)
                winsound.Beep(2000, 150)
                speak_background('전방에 횡단보도. 빨간불입니다')

        last_crosswalk_state = current_state

    # -------------------------
    # 횡단보도 신호 대기 탈출(출발) 판정 논리
    # -------------------------
    if crosswalk_waiting:
        safe_now = (len(danger_objects) == 0 and not red_light_detected)
        if safe_now:
            winsound.Beep(1200, 150)
            winsound.Beep(1800, 150)
            speak_background('출발')
            crosswalk_waiting = False
            last_crosswalk_state = None  

    # -------------------------
    # 화면 왼쪽 상단 전체 상태 디스플레이 오버레이
    # -------------------------
    status_color = (0, 255, 0)
    if status == 'LEVEL1':
        status_color = (0, 0, 255)
    elif status == 'LEVEL2':
        status_color = (0, 255, 255)
    elif 'CROSSWALK' in status:
        status_color = (255, 255, 0)

    cv2.putText(
        frame,
        status,
        (20, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        status_color,
        2
    )

    # 비디오 파일 프레임 저장 및 윈도우 송출
    out.write(frame)
    
    cv2.namedWindow('SEEQ', cv2.WINDOW_NORMAL)
    cv2.imshow('SEEQ', frame)

    if cv2.waitKey(10) & 0xFF == 27:  # ESC 키 누르면 중단
        break

# 자원 해제
cap.release()
out.release()
cv2.destroyAllWindows()

print('완료 : DayResult.mp4 저장')