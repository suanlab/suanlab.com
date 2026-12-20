---
provenance:
  method: ai-assisted
  generatedAt: "2026-12-20T12:48:38+00:00"
  review:
    status: pending
  source:
    kind: arxiv
    identifier: "2611.24778"
    url: "https://arxiv.org/abs/2611.24778"
    title: "Counterfactual World Models: JEPAs That Reason About \"What If\""
    authors:
      - "Randall Balestriero"
      - "Yann LeCun"
      - "Kerda Varaku"
    sha256: a102cc06aa6bbbd1fa4ab0ba08027661e82e212162a92bdb49cc21fd02fda23c
title: "[논문 리뷰] Counterfactual World Models: JEPAs That Reason About \"What If\""
subtitle: "같은 물살에서 배의 방향만 바꿨다면 어디에 도착했을까"
date: "2026-12-20"
excerpt: "실제 결과를 본 뒤 같은 상황에서 다른 행동을 했다면 어땠을지 묻는 문제입니다. 연구진은 짧은 구간에서 행동과 외란이 별도의 힘으로 작용할 때, 관측값과 두 예측의 차이로 대안의 결과를 근사합니다."
category: Paper Review
tags:
  - "Paper Review"
  - "cs.LG"
  - "cs.AI"
  - "세계 모델"
  - "반사실 추론"
thumbnail: /assets/images/blog/20261220-paper-2611-24778-counterfactual-world-models-je.jpg
---
# [논문 리뷰] Counterfactual World Models: JEPAs That Reason About "What If"

## TL;DR

실제 결과를 본 뒤 같은 상황에서 다른 행동을 했다면 어땠을지 묻는 문제입니다. 연구진은 짧은 구간에서 행동과 외란이 별도의 힘으로 작용할 때, 관측값과 두 예측의 차이로 대안의 결과를 근사합니다.

## 연구 배경

노를 저어 오른쪽으로 2m 이동할 것으로 예상했지만 실제로는 5m 이동했습니다. 보이지 않는 물살이 있었을 수 있습니다. 같은 시각에 노를 반대로 저었다면 어디에 있었을까요? 평소의 평균 물살로 학습한 모델에 반대 방향만 입력하면 방금 관찰한 3m의 차이를 놓치게 됩니다.

## 제안 방법과 예제

현재 상태를 $s$, 실제 행동을 $a$, 대안을 $a'$라 합시다. 실제로 관측한 결과가 $y$이고 모델의 예측이 $f$라면 다음과 같이 추정합니다.

$$
\widehat y(a')=y+f(s,a')-f(s,a).
$$

반대로 저었을 때 모델이 $-2$m를 예측했다면 $5+(-2)-2=1$m가 됩니다. 왼쪽으로 저어도 물살 때문에 오른쪽으로 1m 밀렸다는 추정입니다. 앞선 오차가 두 행동에서 비슷하게 작용한다는 가정을 이용했습니다.

## 실험 결과와 이론

저자들은 실제 전이의 분포만으로는 같은 외란 아래의 두 결과를 일반적으로 연결할 수 없음을 먼저 보입니다. 이어 매끄러운 동역학에서 행동과 외란이 분리되어 작용하면 짧은 시간 동안 둘의 상호작용이 작아지는 이유를 분석합니다. 네 가지 시뮬레이터의 영상 실험에서는 기존 세계 모델에 보정을 적용해 반사실 결과의 결정계수 $R^2$가 38~46% 범위에서 86~96% 범위로 높아졌습니다.

## 언제 실패할까

외란이 모터 출력을 절반으로 줄이는 고장이라면 명령 방향을 바꾸는 순간 오차 방향도 바뀝니다. 이때 기존 오차를 그대로 더하면 결과를 잘못 추정합니다. 충돌처럼 작은 행동 차이가 접촉 여부를 바꾸는 경우에도 같은 문제가 생깁니다. 관찰한 결과를 활용할 수 있는 사후 분석이라는 점도 실제 행동을 고르는 시점과 구별해야 합니다.

## 참고 자료

- Randall Balestriero, Yann LeCun, Kerda Varaku (2026). [Counterfactual World Models: JEPAs That Reason About "What If"](https://arxiv.org/abs/2611.24778). arXiv:2611.24778.
- [리뷰에 사용한 원문 PDF · 2611.24778v1 · 정리 3.3의 상호작용 오차](https://arxiv.org/pdf/2611.24778v1#page=12)
