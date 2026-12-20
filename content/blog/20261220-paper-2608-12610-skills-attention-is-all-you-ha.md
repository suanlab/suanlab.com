---
provenance:
  method: ai-assisted
  generatedAt: "2026-12-20T12:48:38+00:00"
  review:
    status: pending
  source:
    kind: arxiv
    identifier: "2608.12610"
    url: "https://arxiv.org/abs/2608.12610"
    title: "@skills: Attention is all you have"
    authors:
      - "Li Yin"
      - "Zhi Li"
      - "Zhan Shi"
      - "Haoran Zhang"
      - "Haebin Seong"
      - " Zhangyang"
      - " Wang"
    sha256: 9fb6d07e431472799a54631d6cc94523f95b0e7e86708174b4fca50edb234486
title: "[논문 리뷰] @skills: Attention is all you have"
subtitle: "가끔 쓰는 에이전트 지침까지 매번 읽혀야 할까"
date: "2026-12-20"
excerpt: "@skills는 작업 지침을 한 번 읽는 일, 프로젝트에 사본을 두는 일, 자동으로 불러오도록 등록하는 일을 나눕니다. 자주 쓰는 지침만 상시 문맥에 두고 나머지는 경로로 찾아 쓰는 설계입니다."
category: Paper Review
tags:
  - "Paper Review"
  - "cs.AI"
  - "AI 에이전트"
  - "문맥 관리"
thumbnail: /assets/images/blog/20261220-paper-2608-12610-skills-attention-is-all-you-ha.jpg
---
# [논문 리뷰] @skills: Attention is all you have

## TL;DR

@skills는 작업 지침을 한 번 읽는 일, 프로젝트에 사본을 두는 일, 자동으로 불러오도록 등록하는 일을 나눕니다. 자주 쓰는 지침만 상시 문맥에 두고 나머지는 경로로 찾아 쓰는 설계입니다.

## 연구 배경

연구실에 학회별 논문 제출 지침 30개가 있다고 합시다. 일 년에 한 번 쓰는 학회의 양식까지 매 요청의 앞부분에 넣으면, 오늘 작성하는 코드와 상관없는 설명이 계속 입력됩니다. 두 학회의 참고문헌 형식이 다르면 어떤 규칙을 적용할지도 모호해집니다.

## 제안 방법론

이 논문에서 스킬은 작업 방법을 담은 문서와 관련 파일의 묶음입니다. 저자들은 경로를 주소로 삼고, 디렉터리를 펼쳐 필요한 항목을 고를 수 있도록 했습니다.

| 필요한 동작 | 프로토콜의 수단 | 연구실 활용 예 |
|---|---|---|
| 이번 작업에서 읽기 | 경로로 지정 | 처음 투고하는 학회 양식 확인 |
| 사본을 관리하기 | :save | 연구실 저자 표기 규칙을 반영해 버전 관리 |
| 자동 호출 대상으로 두기 | :install | 논문마다 필요한 인용 점검 지침 등록 |

사본을 저장해 두면 팀원이 수정 이력을 공유할 수 있습니다. 자동 호출 여부를 별도로 선택하기 때문에 보관한 자료가 늘어도 매 요청에 들어가는 설명 수를 조절할 수 있습니다.

## 비용을 계산해 보기

설명 하나가 평균 50토큰이고 항목이 30개라면 모두 상시 등록했을 때 요청당 약 1,500토큰입니다. 3개만 남기면 150토큰입니다. 이 값은 동작을 설명하기 위한 예시입니다. 실제로 선택한 지침 본문과 검색 결과를 읽는 비용도 합산해야 합니다.

## 한계와 적용

경로를 이미 아는 사람에게는 이 설계가 간단합니다. 필요한 자료가 무엇인지부터 찾아야 하는 사용자에게는 검색 품질이 중요합니다. 저자들은 별도 검색 허브를 제안합니다. 팀에서 시험한다면 입력 토큰과 함께 필요한 지침을 빠뜨린 비율, 엉뚱한 지침이 자동 선택된 비율을 기록해 볼 수 있습니다.

## 참고 자료

- Li Yin 외 6인 (2026). [@skills: Attention is all you have](https://arxiv.org/abs/2608.12610). arXiv:2608.12610.
- [리뷰에 사용한 원문 PDF · 2608.12610v1 · 그림의 세 가지 사용 단계](https://arxiv.org/pdf/2608.12610v1#page=2)
