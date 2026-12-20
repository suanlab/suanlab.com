---
provenance:
  method: ai-assisted
  generatedAt: "2026-12-20T12:48:38+00:00"
  review:
    status: pending
  source:
    kind: arxiv
    identifier: "2612.06167"
    url: "https://arxiv.org/abs/2612.06167"
    title: "Waiting for Gödel: Do Self-Improving Agents Improve at Improving?"
    authors:
      - "Anja Surina"
      - "Thomas Foster"
      - "Louis Kirsch"
      - "Edward Hughes"
    sha256: 5b168a82b73b86706e6e5149cd44f5071945bb16b4dfb46cd2bb6ca6faa38e23
title: "[논문 리뷰] Waiting for Gödel: Do Self-Improving Agents Improve at Improving?"
subtitle: "성적이 오른 에이전트는 다음 수정도 더 잘할까"
date: "2026-12-20"
excerpt: "에이전트가 자기 코드를 고쳐 문제를 더 잘 풀게 됐습니다. 그렇다면 다른 버전의 코드도 전보다 잘 고칠까요? 연구진은 같은 수정 대상을 초기 에이전트와 개선된 에이전트에 각각 맡겨 이 두 능력을 따로 측정했습니다."
category: Paper Review
tags:
  - "Paper Review"
  - "cs.AI"
  - "자기 개선"
  - "에이전트 평가"
thumbnail: /assets/images/blog/20261220-paper-2612-06167-waiting-for-g-del-do-self-impr.jpg
---
# [논문 리뷰] Waiting for Gödel: Do Self-Improving Agents Improve at Improving?

## TL;DR

에이전트가 자기 코드를 고쳐 문제를 더 잘 풀게 됐습니다. 그렇다면 다른 버전의 코드도 전보다 잘 고칠까요? 연구진은 같은 수정 대상을 초기 에이전트와 개선된 에이전트에 각각 맡겨 이 두 능력을 따로 측정했습니다.

## 연구 배경

학생이 자신만의 풀이 노트를 정리해 시험 성적이 올랐습니다. 이 학생이 다른 사람의 노트까지 더 잘 고치게 됐는지는 별도 시험이 필요합니다. 재귀적 자기 개선에서도 다음 세대의 성능이 상승했을 때, 개선을 만들어 내는 능력까지 강화됐는지 확인해야 합니다.

## 제안 방법론

논문은 코드를 바꾸는 **편집자**와 수정되는 **대상**을 나눕니다. 여러 시점의 대상을 고정하고 두 편집자에게 같은 예산을 줍니다. 다음은 계산 방식을 설명하는 가상 점수입니다.

| 대상 | 수정 전 | 초기 편집자가 수정 | 개선된 편집자가 수정 |
|---|---:|---:|---:|
| A | 40 | 48 | 51 |
| B | 70 | 76 | 73 |

A에서는 개선된 편집자가 3점 앞서고 B에서는 초기 편집자가 3점 앞섭니다. 두 대상을 똑같이 가중하면 편집 능력의 평균 차이는 0점입니다. 두 편집자 모두 원래 대상의 성능을 개선했다는 사실과 양립합니다.

## 실험 결과 분석

연구진은 다섯 모델을 대상으로 Polyglot, ARC-AGI-3, Terminal-Bench에서 에이전트의 실행 코드를 수정하게 했습니다. 각 모델의 검증 과제 성적은 올랐습니다. 하지만 같은 대상을 맡겼을 때 개선된 편집자가 일관되게 더 좋은 수정을 만들지는 못했습니다. 한 번 수정하면서 생성하는 토큰 수는 줄었습니다.

## 비판적 평가

어떤 대상을 시험에 넣느냐에 따라 편집 능력의 추정치가 달라질 수 있습니다. 초기의 쉬운 오류만 모으면 두 편집자 모두 높은 점수를 받을 수 있습니다. 후속 평가에서는 대상의 난도를 나누고, 수정 한 번당 성능 변화와 같은 비용에서 여러 번 시도한 결과를 함께 보고할 필요가 있습니다.

## 참고 자료

- Anja Surina, Thomas Foster, Louis Kirsch, Edward Hughes (2026). [Waiting for Gödel: Do Self-Improving Agents Improve at Improving?](https://arxiv.org/abs/2612.06167). arXiv:2612.06167.
- [리뷰에 사용한 원문 PDF · 2612.06167v1 · 그림 3과 그림 4의 비교](https://arxiv.org/pdf/2612.06167v1#page=6)
