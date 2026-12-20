---
provenance:
  method: ai-assisted
  generatedAt: "2026-12-20T12:48:38+00:00"
  review:
    status: pending
  source:
    kind: arxiv
    identifier: "2612.11533"
    url: "https://arxiv.org/abs/2612.11533"
    title: "LoopMax: Aggressive Speculative Decoding for Looped Transformers"
    authors:
      - "Haiquan Lu"
      - "Zigeng Chen"
      - "Xinchao Wang"
    sha256: b7b23f50aaa403859d549634903f6f2d13ecc3813e079e9cc3bc63f6ee0a90e8
title: "[논문 리뷰] LoopMax: Aggressive Speculative Decoding for Looped Transformers"
subtitle: "반복형 언어 모델이 여러 토큰을 미리 쓰고 한 번에 검사하는 법"
date: "2026-12-20"
excerpt: "LoopMax는 같은 층을 여러 번 지나는 언어 모델에서 얕은 반복으로 초안을 만들고 깊은 반복으로 검증합니다. 기존 가중치와 앞부분의 계산 기록을 재사용해 한 번에 확정하는 토큰 수를 늘립니다."
category: Paper Review
tags:
  - "Paper Review"
  - "cs.AI"
  - "추측 디코딩"
  - "LLM 추론"
thumbnail: /assets/images/blog/20261220-paper-2612-11533-loopmax-aggressive-speculative.jpg
---
# [논문 리뷰] LoopMax: Aggressive Speculative Decoding for Looped Transformers

## TL;DR

LoopMax는 같은 층을 여러 번 지나는 언어 모델에서 얕은 반복으로 초안을 만들고 깊은 반복으로 검증합니다. 기존 가중치와 앞부분의 계산 기록을 재사용해 한 번에 확정하는 토큰 수를 늘립니다.

## 연구 배경

같은 트랜스포머 블록을 네 번 거치면 매번 다른 가중치를 보관하는 비용을 줄일 수 있습니다. 하지만 토큰 하나를 완성하려면 여전히 네 번 계산해야 합니다. 다음에 올 여러 토큰을 미리 예상하고 묶어서 검사하는 추측 디코딩이 여기서 유용해집니다.

## 제안 방법과 예제

초안이 ‘오늘 / 오후 / 세 / 시’이고 최종 모델이 ‘오늘 / 오후 / 두 / 시’를 선택했다고 합시다. 처음 두 조각은 일치하지만 세 번째에서 갈라집니다. 마지막 ‘시’가 우연히 같아도 앞선 조건이 달라졌으므로 그대로 확정하기 어렵습니다. 이 때문에 **앞에서부터 연속해 맞는 길이**가 중요합니다.

LoopMax는 최종 반복에서 이미 계산한 앞 문맥의 키와 값(KV)을 얕은 초안 생성에 사용합니다. 이어 반복 깊이를 달리해 후보를 미리 검사하며 여러 블록을 준비하고 전체 깊이의 검증 한 번에 더 긴 후보를 보냅니다.

## 실험 결과 분석

연구진은 NVIDIA H200에서 Ouro 두 크기와 Huginn을 포함한 모델 세 개, 벤치마크 일곱 개를 비교했습니다. 매번 확률이 가장 높은 토큰을 고르는 조건에서 전체 깊이 한 번당 평균 16.3토큰을 확정했고 일반 자기회귀 생성 대비 평균 9.9배의 속도를 보고했습니다.

Ouro-1.4B만 보면 HumanEval은 13.33배, MT-Bench는 5.76배입니다. 코드 완성과 대화에서 연속해 맞힐 수 있는 길이가 다르기 때문에 평균만으로 서비스 속도를 예상하기 어렵습니다.

## 비판적 평가

초안을 만들고 중간에 검사하는 시간도 지불해야 하므로 수락 길이와 가속 배수는 다릅니다. 실제 적용에서는 요청을 하나씩 처리할 때의 지연 시간과 여러 요청을 동시에 처리할 때의 초당 토큰 수를 구분하고, 서비스에서 쓰는 표본추출 설정으로 다시 비교해야 합니다.

## 참고 자료

- Haiquan Lu, Zigeng Chen, Xinchao Wang (2026). [LoopMax: Aggressive Speculative Decoding for Looped Transformers](https://arxiv.org/abs/2612.11533). arXiv:2612.11533.
- [리뷰에 사용한 원문 PDF · 2612.11533v1 · 표 1의 모델별 속도와 수락 길이](https://arxiv.org/pdf/2612.11533v1#page=6)
