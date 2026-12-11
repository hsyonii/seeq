<div align="center">

<img src="seeq_py/docs/seeq-header.svg" alt="SeeQ — AI-powered walking assistance" width="100%"/>

### 시각장애인을 위한 실시간 AI 보행 보조 HW & APP

**2026.03 — 2026.10**

![Python](https://img.shields.io/badge/Python-151A15?style=flat-square&logo=python&logoColor=A6EE00)
![YOLO](https://img.shields.io/badge/YOLO-151A15?style=flat-square&logo=ultralytics&logoColor=A6EE00)
![TFLite](https://img.shields.io/badge/TFLite-151A15?style=flat-square&logo=tensorflow&logoColor=A6EE00)
![Raspberry Pi](https://img.shields.io/badge/Raspberry%20Pi-151A15?style=flat-square&logo=raspberrypi&logoColor=A6EE00)
![WebSocket](https://img.shields.io/badge/WebSocket-A6EE00?style=flat-square&logoColor=151A15)
![React Native](https://img.shields.io/badge/React%20Native-151A15?style=flat-square&logo=react&logoColor=A6EE00)
![Firebase](https://img.shields.io/badge/Firebase-151A15?style=flat-square&logo=firebase&logoColor=A6EE00)

</div>

## Overview

SeeQ는 기존 보행 보조기기의 크기와 비용 부담을 줄이기 위해 개발한 경량 HW 및 모바일 APP 기반의 보행 보조 시스템입니다. 전방 영상의 객체 탐지 결과를 위험 상황별로 분류하고, 우선순위에 따라 모바일 앱으로 경고를 전달합니다.

**핵심은 제한된 Edge 환경에서 실시간 데이터 처리, 위험 판단 로직, 비동기 메시지 전달을 하나의 시스템으로 연결하는 것입니다.**

| 핵심 설계 | 적용 방식 |
| --- | --- |
| Edge AI | YOLO Fine-tuning 및 INT8 TFLite 모델을 활용한 기기 내 추론 |
| Risk Engine | 객체 추적, 이동 방향, 충돌 예상 시간(TTC) 기반 위험 분류 |
| Real-time Communication | Wi-Fi AP 기반 1:1 WebSocket JSON 통신 |
| Reliability | 긴급 경고 우선 처리, 중복 제한, 메시지 만료 및 연결 상태 검증 |

## My Role — 황소연 (hsyonii)

**팀 리더 · AI 모델 Fine-tuning · Python 위험도 판단 로직 · HW 제작**

- 보행 환경에 맞춘 YOLO 모델 Fine-tuning
- 객체의 위치 및 시간에 따른 변화량을 활용한 위험도 분류 로직 구현
- 차량 접근, 전방 장애물 및 횡단보도 상황별 안내 조건 설계
- 하드웨어 제작 및 팀 프로젝트 진행 관리

## System Architecture

```mermaid
flowchart LR
    subgraph EDGE["Raspberry Pi · Edge AI"]
        A["CSI Camera"] --> B["Latest Frame"]
        B --> C["YOLO / TFLite"]
        C --> D["Tracking & Risk Engine"]
        D --> E["Priority Queue"]
        E --> F["WebSocket Sender"]
        D --> L["CSV Event Log"]
    end
    F <-->|"Wi-Fi AP / JSON"| G["React Native APP"]
    G --> H["음성 · 진동 안내"]
    G -.-> I["길 찾기 · 보호자 연동"]
    classDef edge fill:#e9f6d3,stroke:#70a800,color:#182610
    class D,E,F edge
```

Raspberry Pi가 AP 역할을 수행하며, 위험 판단과 경고 전송은 외부 인터넷 연결이나 중앙 서버에 의존하지 않습니다. 카메라 프레임 처리와 메시지 송신을 분리해 송신 대기가 추론 루프에 직접 영향을 주는 것을 줄이도록 설계했습니다. 길 찾기 및 보호자 연동은 앱 측 기능이며 외부 서비스 연결이 필요할 수 있습니다.

## Core Engineering

### 01. 객체 탐지 결과를 위험 판단 데이터로 변환

단순히 객체의 존재를 알리는 것이 아니라, 보행 경로와 객체의 이동 특성을 함께 판단합니다.

| 판단 대상 | 처리 방식 |
| --- | --- |
| 측면 접근 차량 | 객체 중심의 이동 방향 및 보행 영역 진입 예상 시간 계산 |
| 정면 접근 차량 | 추적된 Bounding Box 크기 변화 기반 TTC 추정 |
| 전방 장애물 | 보행 영역과 객체 위치를 기준으로 경고 필요 여부 판단 |
| 횡단보도 및 신호등 | 신호 상태의 지속 시간과 위험 객체 유무를 함께 검사 |

객체 추적에는 IoU 및 중심 위치 정보를 활용합니다. 신호등은 최소 2회 관측과 시간 조건(적색 0.3초, 녹색 0.6초)을 충족해야 확정하며, 녹색 신호만으로 안전한 횡단을 보장하지 않도록 추가 조건을 적용합니다.

**Source:** [seeq_final_fixed.py](seeq_py/seeq_final_fixed.py)

### 02. 비동기 경고 처리 및 데이터 유효성 관리

| 이벤트 | 용도 |
| --- | --- |
| LEVEL1 | 긴급 정지 경고 |
| LEVEL2 | 전방 장애물 안내 |
| CROSSWALK | 횡단보도 상태 안내 |
| GO | 녹색 신호 및 주변 안전 확인 안내 |

- **Priority Queue:** 긴급 큐(4개)와 일반 큐(12개)를 분리하고 긴급 이벤트를 우선 처리
- **Non-blocking enqueue:** 추론 루프에서 송신 작업을 별도 스레드에 전달
- **Deduplication & cooldown:** 동일 이벤트의 중복 적재 및 과도한 반복 송신 제한
- **TTL:** 큐 적재 후 1.5초가 지난 경고를 폐기하고, 연결·카메라 세대 및 일반 경고의 장면 상태를 검사
- **TIME_SYNC:** 앱 시간 동기화가 완료된 연결에만 경고 송신
- **Event Logging:** 경고 유형, 시간, TTC 및 처리 상태를 CSV에 기록

## Troubleshooting — 위험 정보의 최신성 확보

| AS-IS | TO-BE (개선 프로토타입) |
| --- | --- |
| 동일 긴급 경고가 큐에 남아 있는 동안 최신 관측값 반영 제한 | 차량 긴급 위험을 최신 상태로 갱신 |
| TTL 이내라면 위험 해제 후에도 과거 긴급 경고가 송신될 가능성 | 송신 직전 위험 유지 여부와 데이터 유효성 재검사 |
| 연결 복구 후 새로운 경고 등록 시점에 의존 | 연결 및 시간 동기화 이후 최신 유효 상태 확인 |

개선 방향은 차량 LEVEL1 경고에 대해 Queue 기반 적재 대신 최신 위험 상태를 공유하고, 송신 직전 검증을 수행하는 구조입니다. 이는 별도 가상 환경에서 검토한 프로토타입이며 현재 저장소의 실제 HW 통합 구현과 구분합니다.

## Validation

저장소에는 다음 검증 코드가 포함되어 있습니다.

| 테스트 | 검증 대상 |
| --- | --- |
| [test_seeq_logic.py](seeq_py/test_seeq_logic.py) | 접근 객체 판단, 신호 확정 및 관측 누락, 큐 유효성, 카메라 장애, 로깅 |
| [test_seeq_websocket.py](seeq_py/test_seeq_websocket.py) | WebSocket 연결, TIME_SYNC 및 메시지 형식 |
| [test_seeq_fixed.py](seeq_py/test_seeq_fixed.py) | 추가 검증 코드 |

실제 보행 환경에서의 안전성과 종단 간 경고 지연은 별도 실측이 필요합니다. 이 프로젝트는 기존 보행 보조 수단을 대체하지 않는 보조 시스템입니다.

## Repository & Run

| 파일 | 설명 |
| --- | --- |
| [seeq_final_fixed.py](seeq_py/seeq_final_fixed.py) | Raspberry Pi용 TFLite 추론 및 위험 판단·통신 코드 |
| [best_int8.tflite](seeq_py/best_int8.tflite) | INT8 TFLite 모델 |
| [classes.txt](seeq_py/classes.txt) | 객체 클래스 정의 |

Raspberry Pi에서 Picamera2 및 호환 TFLite 런타임을 준비하고, AP 네트워크를 설정한 뒤 실행합니다.

```bash
cd seeq_py
python3 seeq_final_fixed.py --model best_int8.tflite --classes classes.txt
```

모바일 앱 기능을 포함한 전체 시스템 설명과 별개로, 이 저장소는 Raspberry Pi 측 코드와 모델을 중심으로 구성되어 있습니다.

## Retrospective & Roadmap

현재 구조의 외부 인터넷 비의존성을 유지하면서, 모델 관리와 데이터 활용을 위한 Python 기반 중앙 서버 도입을 향후 목표로 설정했습니다.

- 사용자 동의 기반 실사용 데이터 수집 및 비식별화
- 데이터 정제·라벨링 및 재학습 파이프라인 구축
- 모델 버전 관리, 성능 검증, OTA 배포 및 롤백
- 인터넷 연결 가능 시 서버 연동, 보행 중 위험 판단은 Edge에서 독립적으로 수행

<div align="center">

**SeeQ · Edge Intelligence for Accessible Mobility**

</div>
