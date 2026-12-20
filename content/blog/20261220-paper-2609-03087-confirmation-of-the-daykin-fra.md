---
provenance:
  method: ai-assisted
  generatedAt: "2026-12-20T12:48:38+00:00"
  review:
    status: pending
  source:
    kind: arxiv
    identifier: "2609.03087"
    url: "https://arxiv.org/abs/2609.03087"
    title: "Confirmation of the Daykin-Frankl Conjecture"
    authors:
      - "Kada Williams"
    sha256: d5cb26a66fb4e4ffb03eebd1a6a584b806c89c9dda04adafe2e0054467133549
title: "[논문 리뷰] Confirmation of the Daykin-Frankl Conjecture"
subtitle: "서로 포함되지 않는 부분집합을 몇 개까지 고를 수 있을까"
date: "2026-12-20"
excerpt: "부분집합들을 포함 관계로 정렬하고 중간이 빠지지 않도록 일부를 골랐을 때, 그 안에서 서로 비교할 수 없는 집합을 얼마나 많이 찾을 수 있을까요? Daykin과 Frankl의 추측은 전체에서 확보할 수 있는 비율이 그대로 보장된다고 예측했습니다."
category: Paper Review
tags:
  - "Paper Review"
  - "math.CO"
  - "조합론"
  - "부분순서"
thumbnail: /assets/images/blog/20261220-paper-2609-03087-confirmation-of-the-daykin-fra.jpg
---
# [논문 리뷰] Confirmation of the Daykin-Frankl Conjecture

## TL;DR

부분집합들을 포함 관계로 정렬하고 중간이 빠지지 않도록 일부를 골랐을 때, 그 안에서 서로 비교할 수 없는 집합을 얼마나 많이 찾을 수 있을까요? Daykin과 Frankl의 추측은 전체에서 확보할 수 있는 비율이 그대로 보장된다고 예측했습니다.

## 연구 배경

세 원소 집합의 부분집합은 모두 8개입니다. 원소 수가 정확히 1인 세 집합을 고르면 어느 것도 다른 집합을 포함하지 않습니다. 이처럼 서로 비교할 수 없는 원소들의 모음을 반사슬이라 하고, 가장 큰 반사슬의 크기를 폭 $w$라고 합니다.

부분집합 전체를 $Q_n$이라 쓰겠습니다. 여기서 볼록하다는 뜻은 $A,C$를 골랐을 때 $A\subseteq B\subseteq C$인 모든 $B$도 함께 골랐다는 것입니다.

## 핵심 정리와 계산 예제

논문이 제시하는 하한은 다음과 같습니다.

$$
w(P)\ge |P|\frac{\binom{n}{\lfloor n/2\rfloor}}{2^n}.
$$

$n=3$에서 특정 원소 하나를 반드시 포함하는 집합만 모으면 $P$의 크기는 4입니다. 위 식의 오른쪽은 $4\times3/8=1.5$입니다. 폭은 정수라서 적어도 2가 됩니다. 실제로 필수 원소에 나머지 원소를 하나씩 붙인 두 집합을 고르면 됩니다.

## 증명 아이디어

Williams는 한 좌표가 있는 경우와 없는 경우로 나눈 뒤 두 단면의 폭이 원래 문제와 어떻게 이어지는지 분석합니다. 이때 보조 좌표를 $k$개 더 허용한 곱 $P\times Q_k$에 대한 명제로 확장해 귀납법을 적용합니다. $k=0$으로 돌아오면 원래 주장이 얻어집니다.

## 한계와 검산

볼록성 조건을 지워 봅시다. 공집합부터 원소를 하나씩 추가해 만든 사슬에는 집합이 4개 있어도 폭은 1입니다. 중간에 들어갈 다른 부분집합들을 빠뜨렸기 때문에 앞의 하한이 깨집니다. 이 예로 증명에서 볼록성을 요구하는 이유를 직접 확인할 수 있습니다.

## 참고 자료

- Kada Williams (2026). [Confirmation of the Daykin-Frankl Conjecture](https://arxiv.org/abs/2609.03087). arXiv:2609.03087.
- [리뷰에 사용한 원문 PDF · 2609.03087v1 · 정리 1과 보조정리 2](https://arxiv.org/pdf/2609.03087v1#page=2)
