---
provenance:
  method: ai-assisted
  generatedAt: "2026-12-20T12:48:38+00:00"
  review:
    status: pending
  source:
    kind: arxiv
    identifier: "2603.02702"
    url: "https://arxiv.org/abs/2603.02702"
    title: "FinTexTS: Financial Text-Paired Time-Series Dataset via Semantic-Based and Multi-Level Pairing"
    authors:
      - "Jaehoon Lee"
      - "Suhwan Park"
      - "Taeyoon Lim"
      - "Seunghan Lee"
      - "Jun Seo"
      - "Dongwan Kang"
      - "Hwanil Choi"
      - "Minjae Kim"
      - "Sungdong Yoo"
      - "Soonyoung Lee"
      - "Yongjae Lee"
      - "Wonbin Ahn"
    sha256: 8037f427f64eb89b335e27c81ccdb1912d1903f1e55ef0d817c9015289100203
title: "[논문 리뷰] FinTexTS: Financial Text-Paired Time-Series Dataset via Semantic-Based and Multi-Level Pairing"
subtitle: "기업 이름이 빠진 뉴스도 주가 데이터와 연결하는 방법"
date: "2026-12-20"
excerpt: "FinTexTS는 공시에서 읽은 기업의 사업 내용으로 관련 기사를 찾고, 사건의 범위를 네 수준으로 나눕니다. 같은 예측 모델에서도 기사를 연결하는 방법에 따라 오차가 크게 달라졌습니다."
category: Paper Review
tags:
  - "Paper Review"
  - "cs.AI"
  - "cs.LG"
  - "시계열"
  - "정보 검색"
thumbnail: /assets/images/blog/20261220-paper-2603-02702-fintexts-financial-text-paired.jpg
---
# [논문 리뷰] FinTexTS: Financial Text-Paired Time-Series Dataset via Semantic-Based and Multi-Level Pairing

## TL;DR

FinTexTS는 공시에서 읽은 기업의 사업 내용으로 관련 기사를 찾고, 사건의 범위를 네 수준으로 나눕니다. 같은 예측 모델에서도 기사를 연결하는 방법에 따라 오차가 크게 달라졌습니다.

## 연구 배경

“주요 항구가 일주일 동안 문을 닫았다”는 기사에는 부품을 수입하는 전자회사 이름이 없을 수 있습니다. 회사명으로 기사를 검색하면 이런 공급 차질을 놓칩니다. 반대로 회사 이름이 들어간 스포츠 후원 기사는 쉽게 수집됩니다. 텍스트를 더 많이 모으면 어느 쪽의 영향이 더 커질까요?

## 제안 방법론

연구팀은 미국 증권거래위원회 공시에서 기업의 사업 맥락을 뽑아 임베딩으로 관련 뉴스를 검색했습니다. 언어 모델은 사건을 거시경제, 산업, 관련 기업, 대상 기업 수준으로 분류합니다. 예를 들어 기준금리 변화, 반도체 산업 규제, 공급사 화재, 자사 실적 발표가 각각에 해당합니다. 이렇게 구분하면 특정 기업의 기사만 많은 날에도 다른 범위의 정보를 따로 요약할 수 있습니다.

## 실험 설정과 결과

2019~2023년 시가총액 상위 100개 기업을 대상으로 한 실험입니다. 표 1에서 평균제곱오차(MSE)가 작은 쪽이 예측값과 실제 값 사이의 차이가 작습니다.

| 예측 모델 | 텍스트 없음 | 키워드 연결 | 의미 기반 연결 |
|---|---:|---:|---:|
| Autoformer | 0.145 | 0.156 | 0.083 |
| DLinear | 0.025 | 0.035 | 0.022 |
| PatchTST | 0.018 | 0.089 | 0.017 |

PatchTST는 정보가 없는 경우에도 오차가 낮습니다. 여기에 키워드로 고른 기사를 추가하자 오히려 오차가 커졌습니다. 텍스트의 가치를 판단할 때 **텍스트 없이 학습한 기준선**이 필요한 이유입니다.

## 한계와 재현 방법

의미가 가까운 기사라도 주가를 움직인 원인인지는 별개입니다. 과거 시점의 예측을 재현할 때는 해당 날짜까지 공개된 공시와 기사만 검색하도록 시각을 고정해야 합니다. 기사 수까지 같게 맞춘 뒤 검색 방식만 바꾸면 자료의 양과 관련성이 미친 영향을 구별하기 쉽습니다.

## 참고 자료

- Jaehoon Lee 외 11인 (2026). [FinTexTS: Financial Text-Paired Time-Series Dataset via Semantic-Based and Multi-Level Pairing](https://arxiv.org/abs/2603.02702). arXiv:2603.02702.
- [리뷰에 사용한 원문 PDF · 2603.02702v3 · 표 1의 예측 오차](https://arxiv.org/pdf/2603.02702v3#page=6)
