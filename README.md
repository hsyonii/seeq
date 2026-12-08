# SeeQ

> 시각장애인 AI 보행 보조 HW & APP

**개발 기간** · 2026.03 ~ 2026.10

## 프로젝트 개요

SeeQ는 기존 시각장애인 보행 보조기기의 크기와 비용 부담을 줄이기 위해 기획한 경량 하드웨어 및 모바일 애플리케이션 기반 보행 보조 서비스입니다. 전방 영상에서 위험도를 분류하고 사용자에게 진동과 안내음으로 정보를 전달합니다.

## 주요 기능

| 기능 | 설명 |
| --- | --- |
| 전방 촬영 | 별도의 하드웨어를 통해 보행 환경 영상 수집 |
| AI 위험도 분류 | YOLO 기반 객체 탐지 및 Python 위험도 분류 로직 |
| 사용자 안내 | 앱을 통한 진동 및 안내음 제공 |
| 길 찾기 | 모바일 앱 기반 길 찾기 기능 |
| 보호자 연동 | 사용자와 보호자 간 연동 기능 |

## 시스템 동작 흐름

```mermaid
flowchart LR
    A[전방 영상 촬영] --> B[AI 객체 탐지]
    B --> C[위험도 분류]
    C --> D[모바일 앱]
    D --> E[진동 및 안내음]
```

## 기술 스택

![YOLO](https://img.shields.io/badge/YOLO-EDE7F9?style=flat-square&logo=ultralytics&logoColor=68538D)
![Python](https://img.shields.io/badge/Python-EDE7F9?style=flat-square&logo=python&logoColor=68538D)
![Raspberry Pi](https://img.shields.io/badge/Raspberry%20Pi-EDE7F9?style=flat-square&logo=raspberrypi&logoColor=68538D)
![React Native](https://img.shields.io/badge/React%20Native-EDE7F9?style=flat-square&logo=react&logoColor=68538D)

## 담당 역할 — 황소연

- YOLO 모델 Fine-tuning
- Python 기반 위험도 분류 로직 구현
- 보행 보조 하드웨어 제작 참여
- 팀 리더

## 프로젝트 목표

소형화와 저가화를 통해 보행 보조기기의 진입장벽을 낮추고, 사용자가 주변 위험 정보를 보다 쉽게 전달받을 수 있는 보조 환경을 제공하는 것을 목표로 합니다.
