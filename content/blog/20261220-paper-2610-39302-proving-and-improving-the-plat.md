---
provenance:
  method: ai-assisted
  generatedAt: "2026-12-20T12:48:38+00:00"
  review:
    status: pending
  source:
    kind: arxiv
    identifier: "2610.39302"
    url: "https://arxiv.org/abs/2610.39302"
    title: "Proving and Improving the Platonic Representation Hypothesis with JEPAs"
    authors:
      - "Randall Balestriero"
      - "Yann LeCun"
    sha256: 083cc4228dffbf946af1a82d9f5817633eb4bb2a38d923b8320478453a3a6838
title: "[논문 리뷰] Proving and Improving the Platonic Representation Hypothesis with JEPAs"
subtitle: "같은 장면을 다르게 묘사한 문장들이 이미지와 닮아 가는 과정"
date: "2026-12-20"
excerpt: "이미지만 본 모델과 글만 본 모델이 대상을 비슷한 위치 관계로 표현할 수 있을까요? 이 논문은 학습 중 어떤 두 관측을 한 쌍으로 연결하는지가 표현 공간의 정렬을 좌우하는 조건을 제시합니다."
category: Paper Review
tags:
  - "Paper Review"
  - "cs.AI"
  - "cs.CV"
  - "JEPA"
  - "표현 학습"
thumbnail: /assets/images/blog/20261220-paper-2610-39302-proving-and-improving-the-plat.jpg
---
# [논문 리뷰] Proving and Improving the Platonic Representation Hypothesis with JEPAs

## TL;DR

이미지만 본 모델과 글만 본 모델이 대상을 비슷한 위치 관계로 표현할 수 있을까요? 이 논문은 학습 중 어떤 두 관측을 한 쌍으로 연결하는지가 표현 공간의 정렬을 좌우하는 조건을 제시합니다.

## 연구 배경

사진에 빨간 공 옆에서 잠든 개가 있습니다. 한 사람은 “공 옆에 누운 강아지”라고 쓰고 다른 사람은 “빨간 장난감을 곁에 두고 자는 개”라고 씁니다. 두 문장의 공통점을 잡으려면 장면의 내용을 읽어야 합니다. 첫 문장을 두 번 복사하고 단어를 조금씩 가린다면 어순과 표현 습관만으로도 두 문장을 연결할 단서가 생깁니다.

## 제안 방법과 이론

JEPA는 한 관측으로 다른 관측의 내부 표현을 예측하도록 학습합니다. 저자들은 같은 장면에서 별도로 얻은 관측 쌍이 어떤 역할을 하는지 분석합니다. 유한한 세계의 상태가 각 관측에서 구별되고, 두 양식이 세계 상태에 대해 같은 양성 쌍 분포를 공유하며, 최적해가 직교변환을 제외하고 유일하다고 가정합니다.

이 조건에서 두 모델의 최적 표현은 하나의 직교행렬 $Q$로 맞출 수 있습니다. $Q^\top Q=I$이므로 회전하거나 반사해도 점 사이의 거리가 유지됩니다. 따라서 첫 번째 좌표의 값은 달라도 가까운 이웃의 순서는 같을 수 있습니다.

## 실험 결과 분석

논문은 같은 말뭉치에서 다음 토큰 예측과 장면별 관측을 짝지은 학습을 비교합니다. 저자들의 정렬 성능 곡선에서 같은 수준에 도달하는 데 좋은 관측 쌍을 쓴 모델은 약 42분의 1의 학습 표본을 사용했습니다. 이 배수는 **표현 정렬**에 관한 값입니다. 문장 생성 정확도나 전체 학습 비용으로 바로 환산할 수는 없습니다.

## 비판적 평가와 활용

실제 사진에는 글에서 빠진 정보가 많습니다. 특히 서로 다른 장면에 똑같은 설명이 붙으면 관측으로 원래 상태를 구별한다는 가정이 흔들립니다. 직접 실험할 때는 한 장면에 독립적으로 붙인 설명과 한 문장의 단순 변형을 같은 수만큼 준비하고, 새 장면에서 두 모델의 최근접 이웃이 얼마나 겹치는지 비교해 볼 수 있습니다.

## 참고 자료

- Randall Balestriero, Yann LeCun (2026). [Proving and Improving the Platonic Representation Hypothesis with JEPAs](https://arxiv.org/abs/2610.39302). arXiv:2610.39302.
- [리뷰에 사용한 원문 PDF · 2610.39302v1 · 정리 1의 가정과 결론](https://arxiv.org/pdf/2610.39302v1#page=3)
