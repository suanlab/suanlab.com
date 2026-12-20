---
provenance:
  method: ai-assisted
  generatedAt: "2026-12-20T12:48:38+00:00"
  review:
    status: pending
  source:
    kind: arxiv
    identifier: "2607.13285"
    url: "https://arxiv.org/abs/2607.13285"
    title: "Harness Handbook: Making Evolving Agent Harnesses Readable, Navigable, and Editable"
    authors:
      - "Ruhan Wang"
      - "Yucheng Shi"
      - "Zongxia Li"
      - "Zhongzhi Li"
      - "Yue Yu"
      - "Junyao Yang"
      - "Kishan Panaganti"
      - "Haitao Mi"
      - "Dongruo Zhou"
      - " Leoweiliang"
    sha256: 3736b3e1dc3aa7e9b964db90a1e08f4cb2b8ef9bef95643f41e0ecde506c1336
title: "[논문 리뷰] Harness Handbook: Making Evolving Agent Harnesses Readable, Navigable, and Editable"
subtitle: "에이전트의 행동 하나를 고치려면 어느 파일부터 볼까"
date: "2026-12-20"
excerpt: "Harness Handbook은 사용자가 설명하는 행동을 실제 구현 위치와 연결합니다. 여러 파일에 흩어진 동작을 수정할 때 계획 단계에서 관련 코드를 얼마나 잘 찾는지 평가한 연구입니다."
category: Paper Review
tags:
  - "Paper Review"
  - "cs.AI"
  - "cs.SE"
  - "코드 탐색"
  - "소프트웨어 공학"
thumbnail: /assets/images/blog/20261220-paper-2607-13285-harness-handbook-making-evolvi.jpg
---
# [논문 리뷰] Harness Handbook: Making Evolving Agent Harnesses Readable, Navigable, and Editable

## TL;DR

Harness Handbook은 사용자가 설명하는 행동을 실제 구현 위치와 연결합니다. 여러 파일에 흩어진 동작을 수정할 때 계획 단계에서 관련 코드를 얼마나 잘 찾는지 평가한 연구입니다.

## 연구 배경

“도구 호출이 시간 초과되면 한 번만 재시도하고 사용자에게 알려 줘.” 이 요청을 받은 개발자는 어디부터 찾아야 할까요? 타이머는 실행기, 재시도 횟수는 정책 설정, 안내 문구는 화면 코드에 있을 수 있습니다. 저장소에서 ‘시간 초과’라는 단어 하나로 검색하면 세 위치를 모두 찾기 어렵습니다.

## 제안 방법론

연구팀은 정적 분석으로 함수 간 관계 등 소스 정보를 수집하고, 언어 모델을 이용해 사용자가 체감하는 행동 단위로 묶었습니다. 이렇게 만든 안내서에서 점차 세부 구현으로 내려가는 탐색 방법을 BGPD라고 부릅니다.

앞의 예에서는 ‘도구 실행 실패’ 항목을 먼저 찾습니다. 그 아래에서 복구 정책과 사용자 알림을 따라간 뒤 현재 코드에 해당 함수와 분기가 실제로 남아 있는지 확인합니다. 안내서가 만들어진 뒤 코드가 바뀌었을 때 마지막 단계가 중요합니다.

## 실험 결과 분석

Codex와 Terminus 두 하네스에서 계획을 비교했습니다. 표 1의 Codex 파일 단위 평가에서 기준 계획을 어느 모델이 만들었느냐에 따라 효과의 크기가 달랐습니다.

| 기준 계획 | 기본 F1 | 안내서 사용 F1 |
|---|---:|---:|
| Opus 4.8 | 46.6 | 61.8 |
| GPT-5.5 | 47.3 | 52.3 |

F1은 필요한 파일을 얼마나 빠짐없이 찾았는지와 지목한 파일이 얼마나 적절했는지를 함께 반영합니다. 불필요한 파일을 전부 후보로 넣는 방식으로 점수를 높이기 어렵습니다.

## 비판적 평가

기준 계획은 다른 모델이 작성했습니다. 동작을 올바르게 바꾸는 여러 구현이 존재할 수 있어 기준과 겹치는 정도에 한계가 있습니다. 실제 저장소에서 검증하려면 과거 수정 직전의 코드를 준비하고, 제안한 위치를 고친 뒤 당시 회귀 테스트를 통과하는지도 확인해야 합니다.

## 참고 자료

- Ruhan Wang 외 9인 (2026). [Harness Handbook: Making Evolving Agent Harnesses Readable, Navigable, and Editable](https://arxiv.org/abs/2607.13285). arXiv:2607.13285.
- [리뷰에 사용한 원문 PDF · 2607.13285v1 · 표 1의 수정 위치 탐색 평가](https://arxiv.org/pdf/2607.13285v1#page=9)
