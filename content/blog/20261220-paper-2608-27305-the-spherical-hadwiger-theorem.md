---
provenance:
  method: ai-assisted
  generatedAt: "2026-12-20T12:48:38+00:00"
  review:
    status: pending
  source:
    kind: arxiv
    identifier: "2608.27305"
    url: "https://arxiv.org/abs/2608.27305"
    title: "The Spherical Hadwiger Theorem"
    authors:
      - "Suijie Wang"
      - "Shengguo Wu"
    sha256: 84b1ce803a4fe6f11c4065ecfae8c3a0514c867c3beb6a90bcef21005d878a8d
title: "[논문 리뷰] The Spherical Hadwiger Theorem"
subtitle: "구면 위 도형을 재는 방법에는 몇 가지가 있을까"
date: "2026-12-20"
excerpt: "구면 위의 볼록한 도형에 수를 매기는 규칙을 생각해 봅시다. 회전해도 값이 같고, 모양의 작은 변화에 연속적으로 반응하며, 겹침을 보정해 더할 수 있다면 가능한 규칙의 수는 제한됩니다."
category: Paper Review
tags:
  - "Paper Review"
  - "math.MG"
  - "볼록기하"
  - "구면기하"
thumbnail: /assets/images/blog/20261220-paper-2608-27305-the-spherical-hadwiger-theorem.jpg
---
# [논문 리뷰] The Spherical Hadwiger Theorem

## TL;DR

구면 위의 볼록한 도형에 수를 매기는 규칙을 생각해 봅시다. 회전해도 값이 같고, 모양의 작은 변화에 연속적으로 반응하며, 겹침을 보정해 더할 수 있다면 가능한 규칙의 수는 제한됩니다.

## 연구 배경과 정의

지구본에 두 지역 $A,B$를 그렸다고 합시다. 두 넓이를 더할 때 겹치는 부분은 두 번 세게 됩니다. 한 번 빼 주면 합집합의 넓이가 나옵니다. 이 성질을 일반화한 함수가 **가법적 평가 함수**입니다. 합집합도 다루는 도형의 범위에 속할 때 다음이 성립합니다.

$$
\mu(A\cup B)+\mu(A\cap B)=\mu(A)+\mu(B).
$$

원 위에서 길이 40도와 30도인 두 호가 10도 겹치면 합집합의 길이는 60도입니다. 한편 비어 있지 않은 볼록한 호에 항상 1을 주는 규칙도 이 예에서 $1+1=1+1$을 만족합니다. 길이가 잡지 못하는 성질도 같은 식으로 다룰 수 있습니다.

## 핵심 정리와 증명 전략

Wang과 Wu는 단위 구면 $\mathbb S^n$의 닫힌 구면 볼록집합을 대상으로 연속이고 회전에 불변인 평가 함수가 구면 내재 부피 $V_0,\ldots,V_n$의 선형결합으로 유일하게 표현된다고 보입니다. 따라서 보통의 지구본 표면인 $\mathbb S^2$에서는 계수 세 개가 필요합니다.

저자들은 먼저 낮은 차원의 도형에 0을 주는 경우를 분류합니다. 이후 낮은 차원에서 이미 결정한 성분을 활용해 일반적인 경우를 차원별로 복원합니다.

## 의미와 한계

회전에 대한 불변성만 가정해도 이 조건 아래에서는 거울 반사에 대한 불변성까지 따라옵니다. 반면 특정 기준점과 도형 사이의 거리처럼 북극을 고정해야 정의되는 값은 회전 조건부터 만족시키기 어렵습니다. 새로운 측정량에 정리를 적용할 때는 어떤 변환을 허용하는지, 합집합이 여전히 볼록한지를 먼저 확인해야 합니다.

## 참고 자료

- Suijie Wang, Shengguo Wu (2026). [The Spherical Hadwiger Theorem](https://arxiv.org/abs/2608.27305). arXiv:2608.27305.
- [리뷰에 사용한 원문 PDF · 2608.27305v4 · 정리 1.1](https://arxiv.org/pdf/2608.27305v4#page=2)
