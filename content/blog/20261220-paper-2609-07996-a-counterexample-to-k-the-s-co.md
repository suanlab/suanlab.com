---
provenance:
  method: ai-assisted
  generatedAt: "2026-12-20T12:48:38+00:00"
  review:
    status: pending
  source:
    kind: arxiv
    identifier: "2609.07996"
    url: "https://arxiv.org/abs/2609.07996"
    title: "A counterexample to Köthe's conjecture and a question of Rowen"
    authors:
      - "Tom Adamczewski"
      - "Bernhard Böhmler"
      - "Rene Marczinzik"
    sha256: c0e3b7805d43243740f2643f791eaa1dbe9ae22dd61777b0e4c3d8bb1e8ab6ae
title: "[논문 리뷰] A counterexample to Köthe's conjecture and a question of Rowen"
subtitle: "각각 거듭제곱하면 0이 되는 원소들을 더하면 어떻게 될까"
date: "2026-12-20"
excerpt: "쾨테 추측은 모든 원소가 각각 언젠가 거듭제곱으로 0이 되는 두 왼쪽 아이디얼의 합을 다룹니다. 연구진은 행렬의 두 열을 따로 보았을 때와 합쳤을 때의 차이를 이용해 반례를 제시합니다."
category: Paper Review
tags:
  - "Paper Review"
  - "math.RA"
  - "환론"
  - "비가환대수"
thumbnail: /assets/images/blog/20261220-paper-2609-07996-a-counterexample-to-k-the-s-co.jpg
---
# [논문 리뷰] A counterexample to Köthe's conjecture and a question of Rowen

## TL;DR

쾨테 추측은 모든 원소가 각각 언젠가 거듭제곱으로 0이 되는 두 왼쪽 아이디얼의 합을 다룹니다. 연구진은 행렬의 두 열을 따로 보았을 때와 합쳤을 때의 차이를 이용해 반례를 제시합니다.

## 먼저 작은 행렬로 보기

다음 두 행렬은 각각 제곱하면 영행렬입니다.

$$
A=\begin{pmatrix}0&1\\0&0\end{pmatrix},
\qquad B=\begin{pmatrix}0&0\\1&0\end{pmatrix}.
$$

그런데 $(A+B)^2=I$입니다. $A^2$과 $B^2$은 사라져도 교차항 $AB+BA$가 남기 때문입니다. 그렇다면 이 두 행렬로 오랜 추측을 바로 반박할 수 있을까요?

## 원래 문제가 더 어려운 이유

왼쪽 아이디얼은 덧셈과 뺄셈에 닫혀 있고 환의 임의의 원소를 왼쪽에서 곱해도 그 안에 남아야 합니다. 위 예에서 $A$를 포함하는 전체 행렬환의 왼쪽 아이디얼에는 $BA$도 들어갑니다. 그런데 $BA$는 제곱해도 자기 자신인 영이 아닌 행렬입니다. 따라서 처음부터 필요한 가정을 만족하지 못합니다.

## 논문의 구성과 결과

저자들은 가산체 위에서 모든 원소가 각각 멱영인 대수 $N$을 구성하고, 그 원소로 만든 특정 $2\times2$ 행렬이 멱영이 아님을 보입니다. 여기에 단위원을 붙인 환의 행렬환에서 첫 열만 $N$의 원소로 채운 집합과 둘째 열만 그렇게 채운 집합을 생각합니다.

각 집합은 왼쪽 아이디얼이고 그 안의 행렬은 모두 멱영입니다. 두 집합의 합에는 앞의 특별한 행렬도 포함됩니다. 논문은 이 구성을 이용해 Rowen이 제기한 관련 질문에도 부정적인 답을 제시합니다.

## 읽을 때 유의할 점

원소마다 필요한 거듭제곱 횟수가 달라도 됩니다. 모든 긴 곱이 한꺼번에 사라진다는 훨씬 강한 조건을 가정하면 문제의 핵심을 놓칩니다. 원문에서는 제2장의 행렬 구성과 제5장의 원소별 멱영성 증명을 연결해 읽는 것이 좋습니다.

## 참고 자료

- Tom Adamczewski, Bernhard Böhmler, Rene Marczinzik (2026). [A counterexample to Köthe's conjecture and a question of Rowen](https://arxiv.org/abs/2609.07996). arXiv:2609.07996.
- [리뷰에 사용한 원문 PDF · 2609.07996v1 · 정리 1.1과 다음 쪽의 두 왼쪽 아이디얼](https://arxiv.org/pdf/2609.07996v1#page=1)
