---
provenance:
  method: ai-assisted
  generatedAt: "2026-12-20T12:48:38+00:00"
  review:
    status: pending
  source:
    kind: arxiv
    identifier: "2609.02865"
    url: "https://arxiv.org/abs/2609.02865"
    title: "A quantum oracle separation between QMA(2) and QMA"
    authors:
      - "John Bostanci"
      - "Sabee Grewal"
      - "Jonas Haferkamp"
      - "Andrew Huang"
      - "Yeongwoo Hwang"
      - "Anand Natarajan"
      - "Chinmay Nirkhe"
    sha256: d14f9c3aa0c98b5bedd42fc17a0816b826b870badc68329cbb7088d1aeefbddf
title: "[논문 리뷰] A quantum oracle separation between QMA(2) and QMA"
subtitle: "양자 증명 두 개를 따로 받는다는 조건의 힘"
date: "2026-12-20"
excerpt: "양자 검증자가 두 증명 사이에 얽힘이 없다고 전제할 수 있으면 무엇이 달라질까요? 이 연구는 특정 양자 블랙박스를 쓸 수 있는 환경에서 한 증명과 두 증명의 검증 능력을 분리합니다."
category: Paper Review
tags:
  - "Paper Review"
  - "quant-ph"
  - "양자 계산"
  - "계산 복잡도"
thumbnail: /assets/images/blog/20261220-paper-2609-02865-a-quantum-oracle-separation-be.jpg
---
# [논문 리뷰] A quantum oracle separation between QMA(2) and QMA

## TL;DR

양자 검증자가 두 증명 사이에 얽힘이 없다고 전제할 수 있으면 무엇이 달라질까요? 이 연구는 특정 양자 블랙박스를 쓸 수 있는 환경에서 한 증명과 두 증명의 검증 능력을 분리합니다.

## 연구 배경

QMA에서는 검증자가 양자 상태로 된 증명 하나를 받습니다. QMA(2)에서는 각각의 증명을 따로 준비했다는 조건 아래 두 상태를 받습니다. 하나의 큰 증명을 두 부분으로 나눠 읽어도 두 부분 사이에 얽힘이 있을 수 있다는 점이 문제입니다.

## 작은 예제로 보는 차이

두 큐비트가 다음 상태로 주어졌다고 해 봅시다.

$$
|\Phi^+\rangle=\frac{|00\rangle+|11\rangle}{\sqrt{2}}.
$$

계산 기저에서 측정하면 두 결과가 항상 같습니다. 각 큐비트를 따로 보면 0과 1이 절반씩 나옵니다. 이 상태는 두 순수 상태의 곱으로 쓸 수 없습니다. 다만 고전적으로 같은 동전 결과를 복사해도 측정값은 일치하므로, 한 기저에서 본 일치율만으로 얽힘을 판정하기는 어렵습니다.

## 주요 결과

저자들은 질의로만 접근할 수 있는 유니터리 연산을 구성합니다. 해당 문제군에서 QMA(2) 검증자는 선형 크기 증명과 한 번의 질의로 충분합니다. 논문은 대칭 및 반대칭 부분공간에 대한 사영과 다항식 기법을 써서 QMA 쪽의 비용에 하한을 줍니다.

또한 출력이 분리 가능한 상태에 가깝고 모든 분리 가능 상태를 근사할 수 있어야 하는 양자 채널을 분석합니다. 두 오차의 합이 1보다 작은 고정 조건에서 필요한 입력 큐비트 수가 출력 큐비트 수에 대해 지수적으로 커진다는 결과입니다.

## 결론의 범위

첫 번째 분리는 특정 오라클을 함께 쓰는 환경에 관한 것입니다. 오라클이 없는 표준 QMA와 QMA(2)의 관계는 여전히 별도의 질문입니다. 두 번째 결과는 채널에 요구하는 두 근사 조건을 명시해야 의미가 분명해집니다.

## 참고 자료

- John Bostanci 외 6인 (2026). [A quantum oracle separation between QMA(2) and QMA](https://arxiv.org/abs/2609.02865). arXiv:2609.02865.
- [리뷰에 사용한 원문 PDF · 2609.02865v1 · 정리 1.1과 1.2](https://arxiv.org/pdf/2609.02865v1#page=2)
