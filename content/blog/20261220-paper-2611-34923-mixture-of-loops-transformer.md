---
provenance:
  method: ai-assisted
  generatedAt: "2026-12-20T12:48:38+00:00"
  review:
    status: pending
  source:
    kind: arxiv
    identifier: "2611.34923"
    url: "https://arxiv.org/abs/2611.34923"
    title: "Mixture-of-Loops Transformer"
    authors:
      - "Lianghui Zhu"
      - "Shijie Wang"
      - "Xinggang Wang"
      - "Jinze Bai"
      - "Bo Wang"
      - "Xiang Bai"
    sha256: f9e4c2511760fff533c1db92aa51a955c36c21b3b9a4d4ca3a1d2e2000ca230b
title: "[논문 리뷰] Mixture-of-Loops Transformer"
subtitle: "같은 트랜스포머 층을 돌려 쓸 때 다음 반복에 무엇을 넘길까"
date: "2026-12-20"
excerpt: "Mixture-of-Loops Transformer는 반복 사이에 전달할 정보를 구분합니다. 이전 계산의 키와 값을 선택적으로 다시 읽도록 설계해 반복 모델의 표현력과 토큰 생성 비용 사이의 균형을 찾습니다."
category: Paper Review
tags:
  - "Paper Review"
  - "cs.LG"
  - "cs.CL"
  - "트랜스포머"
  - "반복 계산"
thumbnail: /assets/images/blog/20261220-paper-2611-34923-mixture-of-loops-transformer.jpg
---
# [논문 리뷰] Mixture-of-Loops Transformer

## TL;DR

Mixture-of-Loops Transformer는 반복 사이에 전달할 정보를 구분합니다. 이전 계산의 키와 값을 선택적으로 다시 읽도록 설계해 반복 모델의 표현력과 토큰 생성 비용 사이의 균형을 찾습니다.

## 연구 배경

원고를 두 번 읽고 요약한다고 생각해 봅시다. 두 번째 읽기에서 첫 번째 초안 전체를 고쳐 쓸 수도 있고 원문으로 돌아가 필요한 메모만 꺼낼 수도 있습니다. 전자는 직전 초안이 완성돼야 시작할 수 있습니다. 후자는 어떤 메모까지 필요한지에 따라 기다리는 시간이 달라집니다.

## 제안 방법론

어텐션의 키는 어떤 과거 정보를 참고할지 고르는 단서이고 값은 실제로 가져올 내용입니다. MoLA는 이 키와 값의 쌍(KV)을 반복과 깊이를 가로질러 읽을 수 있게 합니다.

| 설계 | 다음 반복에서 사용하는 정보 |
|---|---|
| MoLT-R | 잔차 흐름을 이어 가며 다른 반복의 KV를 참고 |
| MoLT-KV | 임베딩에서 다시 시작하고 이전 반복에서는 앞선 위치의 기억을 참고 |
| U-MoLT | 기억을 만드는 부분과 예측을 읽어 내는 부분을 분리 |

MoLT-KV가 현재 위치의 직전 반복 결과를 기다리지 않아도 되는 점이 중요합니다. U-MoLT에서는 중간 예측을 사용하지 않는 경우 그 예측을 위한 계산을 건너뛸 수 있습니다.

## 실험 결과 분석

4,000억 토큰 사전학습 실험에서 연구진은 30억 파라미터 전문가 혼합 모델의 10개 과제 정확도가 OLMo3 대비 2.1%포인트 높았다고 보고했습니다. 지연 시간 실험은 별도의 약 1억 1,300만 파라미터 모델에서 진행했습니다. 입력 4,096토큰과 생성 64단계 조건에서 U-MoLT의 MoL-Hybrid-2는 996.6ms, 비교 모델은 1,000.6ms였습니다.

## 비판적 평가

두 지연 시간의 차이는 약 0.4%입니다. 이 실험에서 주목할 점은 반복 계산을 쓰면서 비슷한 지연 시간에 도달했다는 사실입니다. 더 큰 모델과 긴 문맥에서는 KV를 읽는 양도 커지므로 같은 규모에서 메모리와 지연 시간을 다시 측정해야 합니다.

## 참고 자료

- Lianghui Zhu 외 5인 (2026). [Mixture-of-Loops Transformer](https://arxiv.org/abs/2611.34923). arXiv:2611.34923.
- [리뷰에 사용한 원문 PDF · 2611.34923v1 · 모델 규모별 결과와 지연 시간](https://arxiv.org/pdf/2611.34923v1#page=3)
