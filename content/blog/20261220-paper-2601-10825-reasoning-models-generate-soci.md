---
provenance:
  method: ai-assisted
  generatedAt: "2026-12-20T12:48:37+00:00"
  review:
    status: pending
  source:
    kind: arxiv
    identifier: "2601.10825"
    url: "https://arxiv.org/abs/2601.10825"
    title: "Reasoning Models Generate Societies of Thought"
    authors:
      - "Junsol Kim"
      - "Shiyang Lai"
      - "Nino Scherrer"
      - "Blaise Agüera y Arcas"
      - "James Evans"
    sha256: ac2fce53f3c08fececb5d73cf9f0e11fd83fd37fc48c06e7c2a11a5849dc55db
title: "[논문 리뷰] Reasoning Models Generate Societies of Thought"
subtitle: "혼자 푸는 모델의 풀이에 여러 목소리가 나타나는 이유"
date: "2026-12-20"
excerpt: "DeepSeek-R1과 QwQ-32B의 풀이에는 스스로 질문하고 반론을 제기하는 대목이 자주 나옵니다. 이 연구는 정답에만 보상을 줘도 이런 대화 행동이 늘어날 수 있음을 보였습니다."
category: Paper Review
tags:
  - "Paper Review"
  - "cs.CL"
  - "cs.CY"
  - "추론 모델"
  - "강화학습"
thumbnail: /assets/images/blog/20261220-paper-2601-10825-reasoning-models-generate-soci.jpg
---
# [논문 리뷰] Reasoning Models Generate Societies of Thought

## TL;DR

DeepSeek-R1과 QwQ-32B의 풀이에는 스스로 질문하고 반론을 제기하는 대목이 자주 나옵니다. 이 연구는 정답에만 보상을 줘도 이런 대화 행동이 늘어날 수 있음을 보였습니다.

## 연구 배경과 질문

숫자 2, 3, 4를 한 번씩 써서 14를 만들어 봅시다. 처음에 $(2+3)\times4$를 생각하면 20이 됩니다. 이때 “곱셈을 마지막에 하면 정말 14를 만들 수 있을까?”라고 되묻는 순간 탐색 순서가 달라집니다. $3\times4$부터 계산하면 $2+12=14$가 됩니다. 이 예에서 질문은 계산을 잠시 멈추고 경로를 바꾸는 신호입니다.

그렇다면 추론 모델은 긴 풀이를 어디에 쓸까요? Kim 연구팀은 풀이에 등장하는 질문과 응답, 관점 전환, 충돌하는 의견의 조정을 구분했습니다.

## 제안 방법과 실험

같은 문제를 여러 모델에 풀게 한 뒤 문제마다 달라지는 난이도를 통계적으로 통제했습니다. 이어 모델 내부의 특정 특징을 조절하는 실험과 산술 퍼즐인 Countdown, 허위 정보 식별 과제에서의 강화학습 실험을 진행했습니다. 대화를 많이 한다는 관찰과 학습을 통해 대화가 늘어나는 현상을 따로 살핀 것입니다.

## 결과를 읽는 법

논문 6쪽에서 DeepSeek-R1의 문답 행동에 대한 선형확률모형의 계수는 0.345입니다. 비교 대상과의 차이가 약 34.5%포인트라는 뜻입니다. 이 수치는 **풀이에서 문답이 관찰될 확률**에 해당합니다. 연구진은 대화 형태의 풀이를 미리 학습한 모델에서 추론 성능이 더 빨리 개선되는 현상도 보고했습니다.

## 비판적 평가와 적용

문장 속 관점은 관찰 가능한 행동입니다. 한 모델 안에서 독립된 인격들이 실제로 협상하는지까지 이 분석으로 판별할 수는 없습니다. 수업에서 실험한다면 같은 토큰 예산으로 ‘다시 계산하기’와 ‘첫 가정에 반례 찾기’를 비교해 보세요. 처음에 틀렸다가 맞힌 횟수와 맞았다가 틀린 횟수를 함께 세면 관점 전환의 순효과가 보입니다.

## 참고 자료

- Junsol Kim 외 4인 (2026). [Reasoning Models Generate Societies of Thought](https://arxiv.org/abs/2601.10825). arXiv:2601.10825.
- [리뷰에 사용한 원문 PDF · 2601.10825v1 · 질문과 답변 행동의 비교](https://arxiv.org/pdf/2601.10825v1#page=6)
