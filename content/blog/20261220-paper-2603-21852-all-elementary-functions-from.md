---
provenance:
  method: ai-assisted
  generatedAt: "2026-12-20T12:48:38+00:00"
  review:
    status: pending
  source:
    kind: arxiv
    identifier: "2603.21852"
    url: "https://arxiv.org/abs/2603.21852"
    title: "All elementary functions from a single binary operator"
    authors:
      - "Andrzej Odrzywołek"
    sha256: 3e0393a77ec2378797f62fa3c9242a7724ca4319a2b9b7b6db2cdb502516b7df
title: "[논문 리뷰] All elementary functions from a single binary operator"
subtitle: "지수와 로그를 합친 연산 하나로 계산기를 만드는 법"
date: "2026-12-20"
excerpt: "두 수를 받아 첫 수의 지수에서 둘째 수의 로그를 빼는 연산을 반복하면 어떤 함수를 만들 수 있을까요? Odrzywołek은 상수 1과 이 연산으로 과학용 계산기의 여러 기능을 구성하는 과정을 보입니다."
category: Paper Review
tags:
  - "Paper Review"
  - "cs.SC"
  - "cs.LG"
  - "기호 회귀"
  - "초등함수"
thumbnail: /assets/images/blog/20261220-paper-2603-21852-all-elementary-functions-from.jpg
---
# [논문 리뷰] All elementary functions from a single binary operator

## TL;DR

두 수를 받아 첫 수의 지수에서 둘째 수의 로그를 빼는 연산을 반복하면 어떤 함수를 만들 수 있을까요? Odrzywołek은 상수 1과 이 연산으로 과학용 계산기의 여러 기능을 구성하는 과정을 보입니다.

## 연구 배경

회로에서 NAND 게이트 하나를 여러 번 연결하면 다양한 논리식을 구현할 수 있습니다. 연속적인 값을 다루는 수학에서도 연산의 종류를 이렇게 줄일 수 있을까요? 저자가 탐색으로 찾아낸 후보는 다음과 같습니다.

$$
E(x,y)=\exp(x)-\ln(y).
$$

## 제안 방법을 손으로 따라가기

먼저 $E(x,1)=e^x$입니다. $\ln 1=0$이기 때문입니다. 로그는 조금 더 재미있습니다. $x>0$일 때 아래 순서대로 같은 연산을 세 번 호출해 봅시다.

| 단계 | 계산 | 결과 |
|---|---|---|
| 첫째 | $a=E(1,x)$ | $e-\ln x$ |
| 둘째 | $b=E(a,1)$ | $\exp(e-\ln x)$ |
| 셋째 | $E(1,b)$ | $e-(e-\ln x)=\ln x$ |

$x=1$을 넣으면 마지막 값은 정확히 0입니다. 두 번째 단계에서 만든 지수와 세 번째 단계의 로그가 서로 지워지면서, 처음에 가려졌던 로그만 남습니다.

## 핵심 결과와 기호 회귀

논문은 표 1에 제시한 함수와 연산을 이 방식으로 구성합니다. 식을 나무로 그리면 각 갈림점이 같은 연산을 수행합니다. 데이터에서 수식을 찾는 기호 회귀에서는 이 규칙을 활용해 후보 회로를 최적화합니다. 저자는 깊이 4까지의 얕은 트리에서 원래 식을 복원한 사례를 제시합니다.

## 한계와 활용

연산 종류가 하나여도 중간 값은 매우 커질 수 있습니다. 위 식에서 $x$가 아주 작으면 $b=e^e/x$가 커져 컴퓨터의 표현 범위를 넘을 수 있습니다. 복소수에서는 로그의 가지 선택도 중요합니다. 수식의 표현 가능성, 최적화로 식을 발견할 확률, 부동소수점 계산의 안정성을 따로 평가해야 하는 이유입니다.

## 참고 자료

- Andrzej Odrzywołek (2026). [All elementary functions from a single binary operator](https://arxiv.org/abs/2603.21852). arXiv:2603.21852.
- [리뷰에 사용한 원문 PDF · 2603.21852v2 · 표 1의 함수 범위](https://arxiv.org/pdf/2603.21852v2#page=6)
