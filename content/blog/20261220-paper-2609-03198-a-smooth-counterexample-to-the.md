---
provenance:
  method: ai-assisted
  generatedAt: "2026-12-20T12:48:38+00:00"
  review:
    status: pending
  source:
    kind: arxiv
    identifier: "2609.03198"
    url: "https://arxiv.org/abs/2609.03198"
    title: "A Smooth Counterexample to the Trautman Conjecture"
    authors:
      - "Sean N. Curry"
    sha256: 8e8418d87fc1fe5b9340843b3391bd44dfa1d106d46bb3d8b71a045930efe2c9
title: "[논문 리뷰] A Smooth Counterexample to the Trautman Conjecture"
subtitle: "국소 좌표를 만들 수 없게 하는 매끄러운 변형"
date: "2026-12-20"
excerpt: "3차원 CR 다양체 위에 특별한 미분형식이 존재하면 그 공간을 복소 좌표 두 개로 나타낼 수 있을까요? Curry는 형식의 조건을 보존하면서도 좌표로 쓸 함수들의 미분이 한 점에서 모두 사라지는 예를 만듭니다."
category: Paper Review
tags:
  - "Paper Review"
  - "math.CV"
  - "math.DG"
  - "복소기하"
  - "CR 다양체"
thumbnail: /assets/images/blog/20261220-paper-2609-03198-a-smooth-counterexample-to-the.jpg
---
# [논문 리뷰] A Smooth Counterexample to the Trautman Conjecture

## TL;DR

3차원 CR 다양체 위에 특별한 미분형식이 존재하면 그 공간을 복소 좌표 두 개로 나타낼 수 있을까요? Curry는 형식의 조건을 보존하면서도 좌표로 쓸 함수들의 미분이 한 점에서 모두 사라지는 예를 만듭니다.

## 연구 배경

지도를 그릴 때 두 위치가 가까우면 지도에서도 가까워야 합니다. 점 근처의 방향까지 충실히 옮기려면 좌표 함수가 그 방향으로 얼마나 변하는지도 중요합니다. 예를 들어 실수 함수 $f(x)=x^3$은 서로 다른 입력을 구별하지만 원점에서 $f'(0)=0$입니다. 이 지점에서는 미분을 통해 작은 움직임을 복원하기 어렵습니다.

CR 구조는 복소미분방정식을 통해 좌표 후보가 될 수 있는 함수들을 제한합니다. 트라우트만 추측은 표준다발에 어디서도 사라지지 않는 닫힌 단면이 있으면 국소적으로 $\mathbb C^2$에 매장할 수 있다고 예상했습니다.

## 반례를 만드는 방법

저자는 잘 알려진 하이젠베르크 구조에서 시작합니다. 원점 주변의 아주 작은 영역에서 매끄러운 함수를 이용해 복소 방향을 바꿉니다. 이때 단면을 나타내는 2차 미분형식에 완전미분 항을 더하는 형태가 나타납니다. 외미분을 두 번 적용하면 $d^2=0$이므로 닫혀 있다는 성질을 유지할 수 있습니다.

## 핵심 결과

정리 1.1의 예는 강한 의사볼록성을 유지합니다. 동시에 원점 근방에서 정의한 모든 $C^1$급 CR 함수 $h$에 대해 $dh(0)=0$입니다. 두 함수 $h_1,h_2$로 매장을 시도해도 두 미분이 모두 사라지므로 원점의 접공간을 충실히 옮길 수 없습니다.

## 결과의 범위

처음의 세제곱 함수 예에서는 잘못 고른 좌표 하나만 실패했습니다. 여기서는 허용되는 모든 좌표 후보가 동시에 막힙니다. 논문에서 매끄러움과 실해석성을 구분해 읽어야 합니다. 원점에서 모든 차수의 미분이 사라져도 근방에서 0이 아닌 매끄러운 변형이 구성의 중요한 재료이기 때문입니다.

## 참고 자료

- Sean N. Curry (2026). [A Smooth Counterexample to the Trautman Conjecture](https://arxiv.org/abs/2609.03198). arXiv:2609.03198.
- [리뷰에 사용한 원문 PDF · 2609.03198v1 · 정리 1.1의 두 번째와 세 번째 성질](https://arxiv.org/pdf/2609.03198v1#page=3)
