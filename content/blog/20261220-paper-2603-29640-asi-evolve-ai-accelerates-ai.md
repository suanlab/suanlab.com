---
provenance:
  method: ai-assisted
  generatedAt: "2026-12-20T12:48:38+00:00"
  review:
    status: pending
  source:
    kind: arxiv
    identifier: "2603.29640"
    url: "https://arxiv.org/abs/2603.29640"
    title: "ASI-Evolve: AI Accelerates AI"
    authors:
      - "Weixian Xu"
      - "Tiantian Mi"
      - "Yixiu Liu"
      - "Yang Nan"
      - "Zhimeng Zhou"
      - "Lyumanshan Ye"
      - "Lin Zhang"
      - "Yu Qiao"
      - "Pengfei Liu"
    sha256: 455a5216319b932edb1d7dd64599aa4e896ce6069124b47fd7ff97f16c78c803
title: "[논문 리뷰] ASI-Evolve: AI Accelerates AI"
subtitle: "AI가 다음 실험을 설계할 때 실패 기록은 어떻게 쓰일까"
date: "2026-12-20"
excerpt: "ASI-Evolve는 실험에서 무엇이 잘됐고 무엇을 놓쳤는지 분석해 다음 후보 설계에 사용합니다. 데이터 정제 실험을 따라가면 중간 평가에서 좋은 점수를 받는 일과 최종 모델의 성능을 높이는 일이 어떻게 연결되는지 볼 수 있습니다."
category: Paper Review
tags:
  - "Paper Review"
  - "cs.AI"
  - "연구 자동화"
  - "데이터 정제"
thumbnail: /assets/images/blog/20261220-paper-2603-29640-asi-evolve-ai-accelerates-ai.jpg
---
# [논문 리뷰] ASI-Evolve: AI Accelerates AI

## TL;DR

ASI-Evolve는 실험에서 무엇이 잘됐고 무엇을 놓쳤는지 분석해 다음 후보 설계에 사용합니다. 데이터 정제 실험을 따라가면 중간 평가에서 좋은 점수를 받는 일과 최종 모델의 성능을 높이는 일이 어떻게 연결되는지 볼 수 있습니다.

## 연구 배경

웹 문서에서 기호를 지우는 규칙을 만들면 광고용 장식 문자는 깔끔하게 사라집니다. 동시에 수식의 부등호까지 사라지면 학습 자료는 오히려 망가집니다. 정제된 문서에 하나의 점수만 매기면 다음 실험에서 어떤 규칙을 보완해야 할지 알기 어렵습니다.

## 제안 방법론

ASI-Evolve는 사람의 선행 지식과 앞선 실험에서 발견한 문제를 지식 저장소에 기록합니다. 연구자 역할이 가설을 만들고 엔지니어 역할이 구현하면 분석자가 결과를 해석합니다. 논문 4.2절에서는 후보 규칙을 문서 500개에 적용한 뒤 무작위로 고른 원문과 정제본 50쌍을 평가했습니다. 분석자는 빠뜨린 문제와 지시의 실행 가능성도 기록했습니다.

## 실험 결과 분석

표 2는 30억 파라미터 모델을 5,000억 토큰씩 학습한 비교입니다. Nemotron-CC 원본과 논문에서 ASI+로 표기한 조건을 골라 보면 변화의 방향이 일정하지 않습니다.

| 평가 항목 | 원본 | ASI+ |
|---|---:|---:|
| MMLU | 27.49 | 46.13 |
| HellaSwag | 65.32 | 62.21 |
| 전체 평균 | 40.17 | 44.13 |

평균은 3.96점 올랐지만 상식적 맥락을 이어 가는 HellaSwag에서는 3.11점 내려갔습니다. 정제 후에 어떤 종류의 지식과 문체가 더 많이 남았는지 살펴볼 이유가 생깁니다.

## 비판적 평가와 후속 실험

이 시스템은 선형 어텐션과 강화학습 알고리즘도 탐색합니다. 영역마다 빠르게 계산할 수 있는 중간 점수와 최종 평가의 관계가 달라집니다. 작은 표본에서 높은 점수를 받은 규칙과 중간 순위의 규칙을 모두 학습해 순위가 얼마나 유지되는지 확인하면, 분석자에게 얼마만큼의 선택권을 줄지 판단할 수 있습니다.

## 참고 자료

- Weixian Xu 외 8인 (2026). [ASI-Evolve: AI Accelerates AI](https://arxiv.org/abs/2603.29640). arXiv:2603.29640.
- [리뷰에 사용한 원문 PDF · 2603.29640v1 · 표 2의 사전학습 데이터 비교](https://arxiv.org/pdf/2603.29640v1#page=8)
