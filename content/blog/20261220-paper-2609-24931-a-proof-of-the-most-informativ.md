---
provenance:
  method: ai-assisted
  generatedAt: "2026-12-20T12:48:38+00:00"
  review:
    status: pending
  source:
    kind: arxiv
    identifier: "2609.24931"
    url: "https://arxiv.org/abs/2609.24931"
    title: "A Proof of the Most Informative Boolean Function Conjecture"
    authors:
      - "Zijie Chen"
      - "Amin Gohari"
      - "Adel Javanmard"
      - "Honghao Lin"
      - "Vahab Mirrokni"
      - "Chandra Nair"
      - "David P. Woodruff"
    sha256: 68733d28dc57d8c4240abab53da660c298980ae67981adaa5dd4a6a6697bfa97
title: "[논문 리뷰] A Proof of the Most Informative Boolean Function Conjecture"
subtitle: "잡음이 섞인 여러 비트에서 가장 많은 정보를 남기는 한 비트"
date: "2026-12-20"
excerpt: "독립적인 동전 던지기 결과를 한 비트로 요약합니다. 나중에 각 결과가 일정 확률로 뒤집힌 기록을 받는다면 어떤 요약을 가장 잘 알아낼 수 있을까요? 논문은 좌표 하나를 그대로 선택하는 방법이 상호정보량의 최댓값을 달성한다고 보입니다."
category: Paper Review
tags:
  - "Paper Review"
  - "cs.DS"
  - "cs.IT"
  - "정보 이론"
  - "불리언 함수"
thumbnail: /assets/images/blog/20261220-paper-2609-24931-a-proof-of-the-most-informativ.jpg
---
# [논문 리뷰] A Proof of the Most Informative Boolean Function Conjecture

## TL;DR

독립적인 동전 던지기 결과를 한 비트로 요약합니다. 나중에 각 결과가 일정 확률로 뒤집힌 기록을 받는다면 어떤 요약을 가장 잘 알아낼 수 있을까요? 논문은 좌표 하나를 그대로 선택하는 방법이 상호정보량의 최댓값을 달성한다고 보입니다.

## 연구 배경

잡음이 있으면 여러 번 측정해서 다수결을 취하는 것이 자연스럽습니다. 그런데 동일한 신호를 여러 번 읽는 상황과 서로 독립인 신호들을 한 번씩 읽는 상황은 다릅니다. 이 문제에서는 원래 입력 $X$가 모든 부호 벡터 중 균등하게 선택됩니다. 관측 $Y$는 각 자리를 독립적으로 확률 $p$로 뒤집은 결과입니다.

## 핵심 정리

한 비트를 출력하는 임의의 함수 $g$에 대해 저자들이 보이는 상한은 다음과 같습니다.

$$
I(g(X);Y)\le 1-H_2(p),\qquad
H_2(p)=-p\log_2p-(1-p)\log_2(1-p).
$$

왼쪽은 관측 전체를 본 뒤 요약값에 관한 불확실성이 평균적으로 얼마나 줄었는지 나타냅니다. 첫 번째 입력만 읽는 함수는 등호를 달성합니다.

## 두 비트로 검산하기

각 비트가 10% 확률로 뒤집힌다고 합시다. 첫 비트만 택하면 $1-H_2(0.1)\approx0.531$비트가 남습니다. 두 입력의 값이 서로 다른지를 요약하면 정확히 하나가 뒤집혔을 때 답이 바뀝니다. 그 확률은 $2(0.1)(0.9)=0.18$이므로 남는 정보량은 약 0.320비트입니다.

## 증명 전략과 해석

논문은 잡음의 세기를 연속적으로 바꿀 때 엔트로피의 변화율을 이웃한 입력 사이의 비용으로 표현합니다. 이 비용에 대한 국소 부등식을 통해 입력 차원에 의존하지 않는 상한을 얻습니다. 저자들은 수치 인증을 포함한 Lean 형식 검증도 보고합니다. 위 계산은 두 함수의 비교이며, 모든 차원의 모든 함수를 다루는 부분이 논문의 핵심입니다. 입력끼리 상관이 있거나 오류가 함께 발생하는 통신 환경에는 가정을 다시 따져야 합니다.

## 참고 자료

- Zijie Chen 외 6인 (2026). [A Proof of the Most Informative Boolean Function Conjecture](https://arxiv.org/abs/2609.24931). arXiv:2609.24931.
- [리뷰에 사용한 원문 PDF · 2609.24931v2 · 정리 1.1의 정보량 상한](https://arxiv.org/pdf/2609.24931v2#page=4)
