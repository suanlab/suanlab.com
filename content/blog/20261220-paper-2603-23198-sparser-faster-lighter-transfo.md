---
provenance:
  method: ai-assisted
  generatedAt: "2026-12-20T12:48:38+00:00"
  review:
    status: pending
  source:
    kind: arxiv
    identifier: "2603.23198"
    url: "https://arxiv.org/abs/2603.23198"
    title: "Sparser, Faster, Lighter Transformer Language Models"
    authors:
      - "Edoardo Cetin"
      - "Stefano Peluchetti"
      - "Emilio Castillo"
      - "Akira Naruse"
      - "Mana Murakami"
      - "Llion Jones"
    sha256: d62b30ccf9cb21435778315dda0852ab314536e25b7dd0e118cd89c82f0ca2d9
title: "[논문 리뷰] Sparser, Faster, Lighter Transformer Language Models"
subtitle: "0이 많은 신경망을 GPU에서 실제로 가속하려면"
date: "2026-12-20"
excerpt: "중간 활성값이 대부분 0이어도 GPU가 그 자리를 전부 읽고 계산하면 속도 이득이 작습니다. 이 연구는 희소하게 학습하는 방법과 GPU가 읽는 데이터 형식을 함께 설계하고 그 효과를 측정합니다."
category: Paper Review
tags:
  - "Paper Review"
  - "cs.LG"
  - "cs.CL"
  - "희소성"
  - "GPU"
thumbnail: /assets/images/blog/20261220-paper-2603-23198-sparser-faster-lighter-transfo.jpg
---
# [논문 리뷰] Sparser, Faster, Lighter Transformer Language Models

## TL;DR

중간 활성값이 대부분 0이어도 GPU가 그 자리를 전부 읽고 계산하면 속도 이득이 작습니다. 이 연구는 희소하게 학습하는 방법과 GPU가 읽는 데이터 형식을 함께 설계하고 그 효과를 측정합니다.

## 연구 배경

중간 활성값을 모은 행 하나에 값이 1,000개 있지만 그중 10개만 0이 아니라고 해 봅시다. 이론상 곱셈을 10번만 수행하면 됩니다. 실제 GPU에는 그 값의 열 번호를 찾고, 해당 입력을 읽고, 서로 다른 길이의 행을 동시에 처리하는 비용도 생깁니다.

## 제안 방법론

저자들은 트랜스포머의 피드포워드 층에 $L_1$ 규제를 적용해 희소성을 유도했습니다. 게이트에 ReLU를 쓰고 층별 활성값의 절댓값 평균에 비례하는 비용을 손실에 더합니다. 입력에 따라 활성화되는 위치가 달라지므로 이를 빠르게 찾아야 합니다. 이어 추론용 TwELL과 학습용 Hybrid 저장 형식, 이를 직접 처리하는 CUDA 커널을 제안합니다.

예를 들어 행마다 0이 아닌 원소가 2개, 2개, 8개라면 모든 행을 최대 길이 8에 맞출 경우 24칸 중 12칸은 빈칸입니다. 논문 그림 1을 볼 때도 실제 값과 위치 정보, 빈칸이 각각 어디에 배치되는지 따라가면 설계 의도가 드러납니다.

## 실험 결과 분석

표 1의 15억 파라미터 모델은 300억 토큰으로 학습했습니다.

| 지표 | 기존 모델 | 희소 모델 |
|---|---:|---:|
| 평균 과제 정확도 | 46.4% | 46.2% |
| 순전파 처리량(토큰/ms) | 119 | 141 |
| 토큰당 에너지(mJ) | 5.73 | 4.87 |
| 최대 메모리(GB) | 62.8 | 45.1 |

저자들이 보고한 순전파 처리량 증가율은 18.8%입니다. 5억 파라미터 모델의 학습 처리량은 오히려 97.3에서 95.9토큰/ms로 떨어졌습니다. 작은 행렬에서는 새 형식을 처리하는 비용도 무시하기 어렵습니다.

## 비판적 평가

모델 크기와 실행 단계에 따라 효과가 다릅니다. 특히 순전파 처리량만으로 한 요청에서 다음 토큰을 기다리는 시간을 예측하기는 어렵습니다. 실제 서비스에 적용할 때는 배치 크기, 문맥 길이, GPU를 고정하고 첫 토큰 지연과 이후 생성 속도를 각각 재는 것이 좋습니다.

## 참고 자료

- Edoardo Cetin 외 5인 (2026). [Sparser, Faster, Lighter Transformer Language Models](https://arxiv.org/abs/2603.23198). arXiv:2603.23198.
- [리뷰에 사용한 원문 PDF · 2603.23198v2 · 표 1의 처리량과 메모리](https://arxiv.org/pdf/2603.23198v2#page=9)
