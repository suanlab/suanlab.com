---
provenance:
  method: ai-assisted
  generatedAt: "2026-12-20T12:48:38+00:00"
  review:
    status: pending
  source:
    kind: arxiv
    identifier: "2609.15893"
    url: "https://arxiv.org/abs/2609.15893"
    title: "A short proof of the Erdős–Sós Conjecture"
    authors:
      - "Oliver Riordan"
      - "Alex Scott"
    sha256: 7c0c00147aef984df69ea90b5c11f71ccf3a1f049cb13c4b463dbf44e9a8427d
title: "[논문 리뷰] A short proof of the Erdős–Sós Conjecture"
subtitle: "평균 차수가 경계값과 같을 때 트리를 피하는 그래프"
date: "2026-12-20"
excerpt: "에르되시–쇼시 정리는 평균 차수가 충분히 크면 주어진 트리가 반드시 나타난다고 말합니다. Riordan과 Scott은 보장이 시작되는 경계에서 트리를 끝까지 피하는 그래프의 모습도 분류합니다."
category: Paper Review
tags:
  - "Paper Review"
  - "math.CO"
  - "그래프 이론"
  - "극값 조합론"
thumbnail: /assets/images/blog/20261220-paper-2609-15893-a-short-proof-of-the-erd-s-s-s.jpg
---
# [논문 리뷰] A short proof of the Erdős–Sós Conjecture

## TL;DR

에르되시–쇼시 정리는 평균 차수가 충분히 크면 주어진 트리가 반드시 나타난다고 말합니다. Riordan과 Scott은 보장이 시작되는 경계에서 트리를 끝까지 피하는 그래프의 모습도 분류합니다.

## 연구 배경

정점 $k$개인 트리 $T$를 그래프 안에서 찾고 싶습니다. 평균 차수가 $k-2$보다 크면 언제나 가능합니다. 여기서 ‘찾는다’는 것은 트리의 서로 다른 정점을 그래프의 서로 다른 정점에 놓고 필요한 간선을 모두 연결한다는 뜻입니다. 추가 간선은 무시할 수 있습니다.

## 예제로 보는 경계

$k=4$일 때 경계는 평균 차수 2입니다. 삼각형 두 개를 서로 떨어뜨려 놓으면 각 정점의 차수는 2입니다. 연결 성분마다 정점이 세 개뿐이므로 네 정점짜리 트리가 들어갈 자리가 없습니다.

한편 육각형도 모든 정점의 차수가 2입니다. 이번에는 연속한 네 정점을 따라 경로를 그릴 수 있습니다. 하지만 한 점에 이웃 세 개가 필요한 별은 찾지 못합니다.

## 핵심 결과와 증명 아이디어

논문 정리 2는 평균 차수가 정확히 $k-2$인 경우를 분류합니다.

- 별을 피하는 그래프에서는 모든 정점의 차수가 $k-2$입니다.
- 별 이외의 특정 트리를 피한다면 그래프는 정점 $k-1$개짜리 완전그래프들이 서로 분리된 형태입니다.

증명에 쓰인 도구는 정점의 무작위 순서입니다. 트리에서 잎 하나를 떼고 그 이웃을 뿌리로 둡니다. 순서의 앞부분에 작은 트리가 이미 놓였고 뿌리에서 뒤쪽의 새 정점으로 간선이 뻗어 있으면 잎을 복구할 수 있습니다. 저자들은 이런 간선 수의 기댓값에 하한을 줍니다.

## 확장과 한계

방향 그래프에서는 화살표 방향까지 맞춰야 합니다. 예를 들어 두 집단 사이의 모든 화살표가 한쪽으로만 향하면 간선이 많아도 두 번 연속 이동할 수 없습니다. 논문이 각 꼭짓점의 간선이 모두 들어오거나 모두 나가는 트리를 따로 다루는 이유입니다.

## 참고 자료

- Oliver Riordan, Alex Scott (2026). [A short proof of the Erdős–Sós Conjecture](https://arxiv.org/abs/2609.15893). arXiv:2609.15893.
- [리뷰에 사용한 원문 PDF · 2609.15893v3 · 정리 7의 무작위 순서 논증](https://arxiv.org/pdf/2609.15893v3#page=3)
