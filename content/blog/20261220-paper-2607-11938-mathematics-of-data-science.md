---
provenance:
  method: ai-assisted
  generatedAt: "2026-12-20T12:48:38+00:00"
  review:
    status: pending
  source:
    kind: arxiv
    identifier: "2607.11938"
    url: "https://arxiv.org/abs/2607.11938"
    title: "Mathematics of Data Science"
    authors:
      - "Afonso S. Bandeira"
      - "Amit Singer"
      - "Thomas Strohmer"
    sha256: 5497c94cbbd5fa164bbf786c1f2a38a507a3da1be130117b1fe02bf334ad69b5
title: "[논문 리뷰] Mathematics of Data Science"
subtitle: "행렬에서 중요한 축 하나만 남겨도 되는 이유"
date: "2026-12-20"
excerpt: "데이터에서 축을 일부 버릴 때 얼마나 잃게 될까요? 데이터과학의 수학적 기초를 다룬 이 교재에서 특잇값 분해를 골라, 작은 행렬로 최적 근사와 그 오차를 계산해 봅니다."
category: Paper Review
tags:
  - "Paper Review"
  - "cs.LG"
  - "cs.AI"
  - "선형대수"
  - "특잇값 분해"
thumbnail: /assets/images/blog/20261220-paper-2607-11938-mathematics-of-data-science.jpg
---
# [논문 리뷰] Mathematics of Data Science

## TL;DR

데이터에서 축을 일부 버릴 때 얼마나 잃게 될까요? 데이터과학의 수학적 기초를 다룬 이 교재에서 특잇값 분해를 골라, 작은 행렬로 최적 근사와 그 오차를 계산해 봅니다.

## 교재의 구성

Bandeira, Singer, Strohmer의 교재는 고차원 현상에서 출발해 선형대수와 회귀, 그래프, 최적화, 딥러닝을 거쳐 희소 신호와 저랭크 행렬 복원까지 이어집니다. 앞부분에서 배운 행렬 분해가 뒷부분의 복원 문제에서 왜 다시 등장하는지 살펴보겠습니다.

## 핵심 정리

행렬 $A$의 특잇값을 큰 순서대로 $\sigma_1,\sigma_2,\ldots$라 합시다. 특잇값 분해 $A=U\Sigma V^\top$에서 가장 큰 $k$개 성분만 남긴 행렬을 $A_k$라고 합니다. 프로베니우스 노름은 원소별 오차를 제곱해 더한 뒤 제곱근을 씌운 값입니다. 제3장의 결과를 이 기준으로 쓰면 다음과 같습니다.

$$
\min_{\operatorname{rank}(B)\le k}\|A-B\|_F^2
=\|A-A_k\|_F^2=\sum_{j>k}\sigma_j^2.
$$

## 계산 예제

대각선에 $4,3,1$이 놓이고 나머지는 0인 행렬을 생각해 봅시다. 이미 축이 정렬돼 있어 특잇값을 바로 읽을 수 있습니다.

| 남길 축 | 제곱오차 | 오차의 스펙트럴 노름 |
|---|---:|---:|
| 첫 번째 | $3^2+1^2=10$ | 3 |
| 첫 번째와 두 번째 | $1^2=1$ | 1 |

두 번째 축을 하나 더 저장했더니 제곱오차가 9만큼 줄었습니다. 정리는 축을 기울여 다른 랭크 1 행렬을 골라도 첫 줄보다 제곱오차를 줄일 수 없다고 보장합니다.

## 읽을 때 주의할 점

입력 복원에 유리한 축이 예측에 유리하다는 보장은 없습니다. 작은 세 번째 축에만 고장 신호가 담겨 있다면 오차 1을 감수한 압축으로 그 신호 전체를 잃습니다. 제3장의 주성분 분석과 제9장의 분류를 연결해, 같은 데이터에서 복원 오차와 분류 성능이 서로 다르게 움직이는 예를 만들어 보는 것이 좋은 연습입니다.

## 참고 자료

- Afonso S. Bandeira, Amit Singer, Thomas Strohmer (2026). [Mathematics of Data Science](https://arxiv.org/abs/2607.11938). arXiv:2607.11938.
- [리뷰에 사용한 원문 PDF · 2607.11938v1 · 제3장의 저랭크 근사 정리](https://arxiv.org/pdf/2607.11938v1#page=47)
