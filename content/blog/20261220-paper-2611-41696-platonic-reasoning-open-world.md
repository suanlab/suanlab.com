---
provenance:
  method: ai-assisted
  generatedAt: "2026-12-20T12:48:38+00:00"
  review:
    status: pending
  source:
    kind: arxiv
    identifier: "2611.41696"
    url: "https://arxiv.org/abs/2611.41696"
    title: "Platonic Reasoning: Open-World Multimodal Reasoning Without Training on Paired Data"
    authors:
      - "Randall Balestriero"
      - "Yann LeCun"
    sha256: 944ec2d94188b3b87731ad1cbcb9a65db32cfeb19dcfa8ac804302bd914e4917
title: "[논문 리뷰] Platonic Reasoning: Open-World Multimodal Reasoning Without Training on Paired Data"
subtitle: "물리 시뮬레이션 열 개에 설명을 붙이면 언어 모델이 무엇을 읽을까"
date: "2026-12-20"
excerpt: "Platonic Reasoning은 물리 시뮬레이션이나 뇌파를 처리하는 인코더와 텍스트 인코더를 각각 준비합니다. 소수의 대응 사례로 두 표현을 연결하고 그 결과를 언어 모델이 읽도록 합니다."
category: Paper Review
tags:
  - "Paper Review"
  - "cs.AI"
  - "cs.CL"
  - "멀티모달"
  - "JEPA"
thumbnail: /assets/images/blog/20261220-paper-2611-41696-platonic-reasoning-open-world.jpg
---
# [논문 리뷰] Platonic Reasoning: Open-World Multimodal Reasoning Without Training on Paired Data

## TL;DR

Platonic Reasoning은 물리 시뮬레이션이나 뇌파를 처리하는 인코더와 텍스트 인코더를 각각 준비합니다. 소수의 대응 사례로 두 표현을 연결하고 그 결과를 언어 모델이 읽도록 합니다.

## 연구 배경

유체 시뮬레이션은 수천 번 돌릴 수 있어도 각 결과에 전문가의 해설을 붙이는 일은 비쌉니다. 한편 유체가 회전하거나 대류가 일어나는 과정을 설명하는 글은 이미 많습니다. 특정 시뮬레이션과 짝지어지지 않은 글도 활용할 수 있을까요?

## 제안 방법론

연구진은 입력을 벡터로 바꾸는 기존 인코더를 고정하고 이를 기준점으로 삼습니다. 텍스트 쪽에서는 같은 현상을 다르게 서술한 문장들을 어떻게 짝지어야 할지 탐색합니다. 이 문장들로 JEPA를 학습한 뒤 소수의 실제 입력과 설명 쌍을 이용해 두 좌표계를 잇는 선형 변환을 맞춥니다.

이렇게 연결하면 새 시뮬레이션과 가까운 설명을 검색해 언어 모델에 보여 줄 수 있습니다. 제목의 ‘짝지은 데이터로 학습하지 않는다’는 표현은 신경망 학습에 관한 말입니다. **좌표계를 연결할 때는 대응 사례를 사용합니다.**

## 실험 결과 분석

표 7에서 10쌍을 세 번 표집한 평균을 살펴보겠습니다. 두 채점 모델이 주관식 답변을 0~10점으로 평가하고, 평균에 10을 곱한 점수입니다.

| 시뮬레이션 질문 | 미세조정한 시각·언어 모델 | 제안 방식으로 설명 5개 검색 |
|---|---:|---:|
| 일반 표집 | 51.3 | 66.2 |
| 기준 인코더로 사례 선택 | 54.5 | 75.9 |

## 한계와 후속 질문

일반 표집에서는 다른 텍스트 인코더인 gte-base를 쓴 대조군도 69.0점을 기록합니다. 검색을 통한 연결의 효과와 특정 인코더의 기여를 구분할 필요가 있습니다. 또 시뮬레이션 종류만 알아도 답할 수 있는 질문과 한 실행의 시간 변화를 읽어야 풀리는 질문은 난도가 다릅니다. 후자에서 제안 방식의 일반 표집 점수는 43.7점으로 낮아집니다.

## 참고 자료

- Randall Balestriero, Yann LeCun (2026). [Platonic Reasoning: Open-World Multimodal Reasoning Without Training on Paired Data](https://arxiv.org/abs/2611.41696). arXiv:2611.41696.
- [리뷰에 사용한 원문 PDF · 2611.41696v1 · 표 7의 주관식 문답 평가](https://arxiv.org/pdf/2611.41696v1#page=15)
