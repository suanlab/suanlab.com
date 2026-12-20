---
provenance:
  method: ai-assisted
  generatedAt: "2026-12-20T12:48:38+00:00"
  review:
    status: pending
  source:
    kind: arxiv
    identifier: "2604.25917"
    url: "https://arxiv.org/abs/2604.25917"
    title: "Recursive Multi-Agent Systems"
    authors:
      - "Jiaru Zou"
      - "Rui Pan"
      - "Ruizhong Qiu"
      - "Pan Lu"
      - "Shizhe Diao"
      - "Jindong Jiang"
      - "Hanghang Tong"
      - "Tong Zhang"
      - "Markus J. Buehler"
      - "Jingrui He"
      - "James Zou"
    sha256: 465fa33e185f2bf2b9338878359035c5ef5b3d993d024e61f29547c27cbc6098
title: "[논문 리뷰] Recursive Multi-Agent Systems"
subtitle: "에이전트끼리 긴 답변을 주고받는 비용을 줄이는 방법"
date: "2026-12-20"
excerpt: "RecursiveMAS는 여러 언어 모델이 풀이를 주고받을 때 중간 정보를 벡터로 전달합니다. 협업을 한 번 더 반복할 때마다 늘어나는 문장 생성 비용을 줄이기 위한 설계입니다."
category: Paper Review
tags:
  - "Paper Review"
  - "cs.AI"
  - "cs.CL"
  - "멀티 에이전트"
  - "잠재 표현"
thumbnail: /assets/images/blog/20261220-paper-2604-25917-recursive-multi-agent-systems.jpg
---
# [논문 리뷰] Recursive Multi-Agent Systems

## TL;DR

RecursiveMAS는 여러 언어 모델이 풀이를 주고받을 때 중간 정보를 벡터로 전달합니다. 협업을 한 번 더 반복할 때마다 늘어나는 문장 생성 비용을 줄이기 위한 설계입니다.

## 연구 배경

수학 문제를 푸는 모델과 계산을 점검하는 모델이 있다고 합시다. 풀이 모델은 검토자가 읽을 설명을 한 토큰씩 만들고, 검토자는 같은 문장을 다시 해석합니다. 수정 요청이 돌아올 때마다 두 과정이 반복됩니다. 두 모델의 내부 표현을 바로 연결할 수 있다면 이 왕복 비용은 얼마나 줄어들까요?

## 제안 방법론

서로 다른 모델은 같은 의미를 서로 다른 좌표에 표현할 수 있습니다. RecursiveLink는 한 모델이 만든 잠재 상태를 다음 모델이 받아들일 수 있는 형태로 바꾸는 작은 학습 모듈입니다. 연구팀은 에이전트 내부의 계산과 시스템 전체의 반복을 연결해 최종 결과에 대한 학습 신호가 앞선 전달 과정에도 닿도록 했습니다.

문제의 답이 잘못됐다면 마지막 계산만 틀렸을 수도 있고 첫 번째 전달에서 조건 하나가 빠졌을 수도 있습니다. 여러 차례의 전달을 함께 학습시키는 동기입니다.

## 실험 설정과 결과

네 가지 협업 방식과 아홉 개 벤치마크를 다룹니다. 논문 표 2의 Math500 경량 설정에서 반복 횟수를 1로 고정하면 다음과 같습니다.

| 방식 | 정확도 | 표에 보고된 토큰 수 |
|---|---:|---:|
| 텍스트 전달 | 71.9% | 1,185 |
| RecursiveMAS | 75.8% | 523 |

이 조건에서 토큰 수는 절반 아래로 줄고 정확도는 3.9%포인트 높아졌습니다. 벡터를 만들고 변환하는 계산도 필요하므로 절약한 토큰 수가 곧 속도 향상률은 아닙니다.

## 한계와 실무 적용

외부 API가 생성된 글만 돌려주면 내부 상태를 연결하기 어렵습니다. 또 문장으로 남겼다면 쉽게 찾을 수 있는 누락을 벡터에서 추적하기도 어렵습니다. 검토가 중요한 서비스에서는 중간 상태를 전달하면서도 마지막 답의 근거와 핵심 조건은 사람이 읽을 수 있게 출력하는 실험이 필요합니다.

## 참고 자료

- Jiaru Zou 외 10인 (2026). [Recursive Multi-Agent Systems](https://arxiv.org/abs/2604.25917). arXiv:2604.25917.
- [리뷰에 사용한 원문 PDF · 2604.25917v2 · 표 2의 반복 횟수별 비교](https://arxiv.org/pdf/2604.25917v2#page=9)
