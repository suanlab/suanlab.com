---
provenance:
  method: ai-assisted
  generatedAt: "2026-12-20T12:48:38+00:00"
  review:
    status: pending
  source:
    kind: arxiv
    identifier: "2609.05364"
    url: "https://arxiv.org/abs/2609.05364"
    title: "Design Docs Are All You Need: An AI-native Machine-Learning Performance Tool"
    authors:
      - "Samuel Kushnir"
      - "Kimia Noorbakhsh"
      - "Kavya Sreedhar"
      - "Liqun Cheng"
      - "Ming Liu"
      - "Parthasarathy Ranganathan"
      - "Mohammad Alizadeh"
      - "Fred Kjolstad"
      - "Suvinay Subramanian"
    sha256: 98010c2ff6a519a021af8f80a2909eaa0b8751b2656231ae32cc8eed9f8e5f9a
title: "[논문 리뷰] Design Docs Are All You Need: An AI-native Machine-Learning Performance Tool"
subtitle: "설계 문서만으로 AI 시스템의 성능 모델을 다시 만들 수 있을까"
date: "2026-12-20"
excerpt: "SMART는 기계학습 시스템의 계산·통신 비용을 예측하는 라이브러리입니다. 연구팀은 설계 문서에 단계별 계산 예를 넣고, 문서 사이의 의존 관계를 따라 코딩 에이전트가 구현을 다시 만들도록 했습니다."
category: Paper Review
tags:
  - "Paper Review"
  - "cs.PL"
  - "cs.AI"
  - "성능 모델링"
  - "코딩 에이전트"
thumbnail: /assets/images/blog/20261220-paper-2609-05364-design-docs-are-all-you-need-a.jpg
---
# [논문 리뷰] Design Docs Are All You Need: An AI-native Machine-Learning Performance Tool

## TL;DR

SMART는 기계학습 시스템의 계산·통신 비용을 예측하는 라이브러리입니다. 연구팀은 설계 문서에 단계별 계산 예를 넣고, 문서 사이의 의존 관계를 따라 코딩 에이전트가 구현을 다시 만들도록 했습니다.

## 연구 배경

행렬곱을 여러 장치로 분할하면 각 장치가 할 계산은 줄어듭니다. 반면 장치 사이에 결과를 모으는 시간이 필요합니다. 이 비용을 예측하는 프로그램에 새 하드웨어나 새로운 모델 구조가 추가되면, 기존 코드에 숨어 있던 통신 가정부터 찾아야 합니다.

## 제안 방법론

SMART의 설계 문서는 서로 어떤 정의에 의존하는지 방향이 있는 비순환 그래프로 연결됩니다. 연산은 작은 하위 연산들로 표현하고 비용은 SymPy 기호식으로 남깁니다. 장치 수나 텐서 크기를 나중에 바꿔도 같은 식을 평가할 수 있습니다.

처리 시간이 각각 6ms와 4ms인 계산과 통신을 가정해 봅시다.

| 실행 조건 | 이상적인 소요 시간 |
|---|---:|
| 계산 후 통신 | $6+4=10$ms |
| 두 작업이 완전히 겹침 | $\max(6,4)=6$ms |

설계 문서에 ‘통신 시간을 반영한다’고만 적으면 어느 계산도 가능합니다. 예제에 예상값과 의존 관계를 명시하면 구현자가 전제를 확인할 수 있습니다.

## 검증 결과

논문은 약 9,000줄의 설계 문서 50개를 설명합니다. 많은 설정을 훑는 빠른 분석 방식과 반복 작업의 세부 배치를 계산하는 스케줄링 방식을 두었습니다. 연구팀은 TPU에서의 DeepSeek-V3 서빙을 포함해 사람이 점검한 참조 모델과 재생성한 구현의 결과가 반올림 오차 수준에서 일치했다고 보고했습니다.

## 비판적 평가와 적용

참조 모델과 같다는 검증은 명세의 재현성을 다룹니다. 실제 장비의 대기 시간까지 맞는지 알아내려면 별도의 측정이 필요합니다. 처음 적용할 때는 한 연산의 입력 크기, 분할 방식, 중간 계산값, 실측 시간을 한 표에 두면 구현 오류와 모델 가정의 오차를 구별하기 쉽습니다.

## 참고 자료

- Samuel Kushnir 외 8인 (2026). [Design Docs Are All You Need: An AI-native Machine-Learning Performance Tool](https://arxiv.org/abs/2609.05364). arXiv:2609.05364.
- [리뷰에 사용한 원문 PDF · 2609.05364v1 · 연산 비용 집계와 SMART의 구성](https://arxiv.org/pdf/2609.05364v1#page=4)
