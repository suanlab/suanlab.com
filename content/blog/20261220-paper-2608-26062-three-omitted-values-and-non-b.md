---
provenance:
  method: ai-assisted
  generatedAt: "2026-12-20T12:48:38+00:00"
  review:
    status: pending
  source:
    kind: arxiv
    identifier: "2608.26062"
    url: "https://arxiv.org/abs/2608.26062"
    title: "Three omitted values and non-Blaschke point divisors in half-planes"
    authors:
      - "Quanyu Tang"
      - "Bokai Cui"
      - "Wei He"
      - "Tao Hu"
      - "Yanyang Li"
      - "Ke Wang"
      - "Zijun Yu"
    sha256: 9c7ca0b41988c1d7e80ddd46fb8f9df91ee4cbf0530ef4b433e8169ccda8a252
title: "[논문 리뷰] Three omitted values and non-Blaschke point divisors in half-planes"
subtitle: "세 값을 피하는 복소함수의 해는 얼마나 빽빽할 수 있을까"
date: "2026-12-20"
excerpt: "복소평면의 위아래에서 0, 1, 무한대를 모두 피하는 함수에 강한 성장 제한이 따라올까요? Tang 연구팀은 그 세 값 외의 모든 값에서 해가 지나치게 많이 쌓이는 반례를 구성합니다."
category: Paper Review
tags:
  - "Paper Review"
  - "math.CV"
  - "복소해석"
  - "반례"
thumbnail: /assets/images/blog/20261220-paper-2608-26062-three-omitted-values-and-non-b.jpg
---
# [논문 리뷰] Three omitted values and non-Blaschke point divisors in half-planes

## TL;DR

복소평면의 위아래에서 0, 1, 무한대를 모두 피하는 함수에 강한 성장 제한이 따라올까요? Tang 연구팀은 그 세 값 외의 모든 값에서 해가 지나치게 많이 쌓이는 반례를 구성합니다.

## 연구 배경

복소수 $z=x+iy$에서 $y>0$인 영역이 상반평면입니다. 함수 $F$가 그 안에서 특정한 값 $a$를 가질 때마다 지도에 점을 찍어 봅시다. 방정식 $F(z)=a$의 해가 점 하나에 해당합니다. 같은 곳에서 해가 여러 겹이면 그만큼 반복해서 셉니다.

여기서 ‘유계형’은 두 유계 정칙함수의 몫으로 표현할 수 있다는 뜻입니다. 이런 함수에는 점들의 위치에 관한 제약이 있습니다.

## 핵심 조건을 예로 이해하기

상반평면의 해 $z_j$에 대한 블라슈케 조건은 다음 합이 유한해야 한다는 것입니다.

$$
\sum_j \frac{\operatorname{Im}z_j}{1+|z_j|^2}<\infty.
$$

예를 들어 $z_j=ij$이면 각 항은 큰 $j$에서 $1/j$와 비슷해 합이 발산합니다. $z_j=i2^j$이면 항이 대략 $2^{-j}$여서 합이 수렴합니다. 두 예에서 해의 수는 모두 무한하지만 멀어지는 속도가 다릅니다.

## 정리와 구성 아이디어

저자들이 만든 실대칭 유리형 함수는 0, 1, 무한대를 각각 무한히 여러 번 취하되 그 위치가 모두 실수축에 놓입니다. 다른 모든 값에 대해서는 양쪽 반평면에서 각각 블라슈케 조건이 깨집니다. 구성에서는 모듈러 함수와 파레이 분할의 경계를 이용하고, 반사 원리로 함수를 실수축 너머까지 연장합니다.

## 결과의 범위

실수축 위에서는 세 값도 실제로 나타납니다. ‘세 값을 피한다’는 문장에 어느 영역에서인지 명시해야 하는 이유입니다. 리만 구면의 세 점을 다른 세 점으로 옮기는 뫼비우스 변환을 합성하면 예외로 둘 세 값 자체도 바꿀 수 있습니다.

## 참고 자료

- Quanyu Tang 외 6인 (2026). [Three omitted values and non-Blaschke point divisors in half-planes](https://arxiv.org/abs/2608.26062). arXiv:2608.26062.
- [리뷰에 사용한 원문 PDF · 2608.26062v3 · 정리 1.2](https://arxiv.org/pdf/2608.26062v3#page=2)
