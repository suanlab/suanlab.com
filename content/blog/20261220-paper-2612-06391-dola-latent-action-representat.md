---
provenance:
  method: ai-assisted
  generatedAt: "2026-12-20T12:48:38+00:00"
  review:
    status: pending
  source:
    kind: arxiv
    identifier: "2612.06391"
    url: "https://arxiv.org/abs/2612.06391"
    title: "DOLA: Latent Action Representation Learning from Delta Observations"
    authors:
      - "Zichen Jeff Cui"
      - "Gaoyue Zhou"
      - "Pierrick Rugery"
      - "Hengkai Pan"
      - "Bowen Tan"
      - "Yann LeCun"
      - "Lerrel Pinto"
    sha256: 12bd24eec154eb6accca33d9e74e5e32d090db96121672931cb579666574927a
title: "[논문 리뷰] DOLA: Latent Action Representation Learning from Delta Observations"
subtitle: "동영상의 두 장면을 빼면 로봇의 행동이 보일까"
date: "2026-12-20"
excerpt: "DOLA는 연속 영상에서 물체가 어떻게 달라졌는지 이용해 행동을 표현합니다. 연구진은 그 표현으로 실제 제어 명령을 복원하는 실험을 통해 소량의 행동 라벨이 어떤 역할을 하는지 보여 줍니다."
category: Paper Review
tags:
  - "Paper Review"
  - "cs.RO"
  - "cs.CV"
  - "로봇 학습"
  - "잠재 행동"
thumbnail: /assets/images/blog/20261220-paper-2612-06391-dola-latent-action-representat.jpg
---
# [논문 리뷰] DOLA: Latent Action Representation Learning from Delta Observations

## TL;DR

DOLA는 연속 영상에서 물체가 어떻게 달라졌는지 이용해 행동을 표현합니다. 연구진은 그 표현으로 실제 제어 명령을 복원하는 실험을 통해 소량의 행동 라벨이 어떤 역할을 하는지 보여 줍니다.

## 연구 배경

로봇 팔이 빨간 블록을 오른쪽으로 밀었습니다. 두 프레임에서 책상 색과 벽 무늬는 거의 같습니다. 행동을 이해하는 데 필요한 단서는 손끝과 블록의 위치가 바뀌었다는 사실입니다. 그런데 같은 이동도 팔의 길이나 카메라의 위치에 따라 화면에서 다르게 보일 수 있습니다.

## 제안 방법론

시각 인코더를 $E$, 관측을 $o_t$라고 쓰면 출발점은 다음 변화량입니다.

$$
\Delta_t=E(o_{t+1})-E(o_t).
$$

역동역학 모델은 이 변화량에서 잠재 행동을 추론합니다. 순방향 모델은 추론한 행동을 이용해 다음 상태를 예측합니다. 일부 구간에서는 실제 제어값과 연결하는 학습도 함께 합니다. 예를 들어 내부에서 ‘오른쪽’을 음수로 기록해도 예측기는 그 부호에 적응할 수 있습니다. 실제 모터 명령으로 바꾸려면 어느 부호가 어느 방향인지 알려 줄 대응이 필요합니다.

## 실험 결과 분석

Push-T 실험에서는 학습한 표현을 고정하고 단순한 선형 모델로 실제 행동을 얼마나 잘 읽어 낼 수 있는지 평가했습니다. 표 1의 평균제곱오차는 작을수록 좋습니다.

| 표현 학습에 사용한 행동 라벨 | DOLA | 평균 행동으로 예측 |
|---|---:|---:|
| 0% | 0.84 | 1.10 |
| 5% | 0.01 | 1.10 |

이 비교에서 영상만 학습한 경우와 일부 행동을 연결한 경우의 차이가 큽니다. 저자들은 실제 Franka 로봇 팔에서도 별도의 보정용 데이터를 이용했습니다.

## 한계와 실험 아이디어

촬영자가 카메라를 움직여도 배경 전체가 이동합니다. 이 변화까지 로봇 행동으로 잘못 담는지 확인하려면 똑같은 동작을 고정 카메라와 이동 카메라로 촬영해 비교할 수 있습니다. 제어값을 복원하는 오차와 실제 블록을 목표 지점에 놓는 성공률을 따로 보면 오류가 누적되는지도 알 수 있습니다.

## 참고 자료

- Zichen Jeff Cui 외 6인 (2026). [DOLA: Latent Action Representation Learning from Delta Observations](https://arxiv.org/abs/2612.06391). arXiv:2612.06391.
- [리뷰에 사용한 원문 PDF · 2612.06391v1 · 표 1의 행동 라벨 비율별 비교](https://arxiv.org/pdf/2612.06391v1#page=5)
