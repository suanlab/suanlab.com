import type { PromptWorkflow } from './index';

// 연구 작업을 빌더 체인으로 엮은 워크플로우 템플릿. 단계의 builderId는 builders.ts의 id와 일치.
export const promptWorkflows: PromptWorkflow[] = [
  {
    id: 'wf-rag', title: { ko: 'RAG 서비스 설계 → 평가 → 운영', en: 'RAG: Design → Evaluate → Operate' },
    description: { ko: '검색·근거 기반 답변을 설계하고 고정 평가셋과 운영 기준으로 연결합니다.', en: 'Connect grounded retrieval with held-out evaluation and operational criteria.' }, icon: 'database',
    steps: [{ builderId: 'rag-system', note: { ko: '대표 질문별 검색 실패 지점과 근거 문서를 기록하세요.', en: 'Trace retrieval failures and sources per query.' } }, { builderId: 'llm-evaluation', note: { ko: '검색 성공과 답변 충실도를 따로 측정할 사례를 만드세요.', en: 'Test retrieval and answer faithfulness separately.' } }, { builderId: 'llm-operations', note: { ko: '평가 결과로 배포·복구 기준을 정하고 미측정 값은 남겨 두세요.', en: 'Derive release and rollback criteria and flag missing measurements.' } }],
  },
  {
    id: 'wf-agent', title: { ko: '에이전트 구현 → 검증 → 개선', en: 'Agents: Build → Verify → Improve' },
    description: { ko: '도구 계약과 완료 조건부터 실행 평가와 프롬프트 회귀 검증까지.', en: 'From tool contracts and completion criteria to evaluation and prompt regression.' }, icon: 'shield-check',
    steps: [{ builderId: 'agent-system', note: { ko: '도구 권한과 중단 조건을 명시하세요.', en: 'Specify tool permissions and stop rules.' } }, { builderId: 'llm-evaluation', note: { ko: '정상 실행과 오류 복구를 구분해 판정하세요.', en: 'Score successful execution and recovery separately.' } }, { builderId: 'prompt-evaluation', note: { ko: '실패한 사례로 지시문을 수정하고 통과 사례도 재검사하세요.', en: 'Revise instructions against failures and retest past successes.' } }],
  },
  {
    id: 'wf-sql', title: { ko: 'Text-to-SQL 설계 → 평가', en: 'Text-to-SQL: Design → Evaluate' },
    description: { ko: '스키마 기반 질의와 실행 검증 기준을 단계별로 준비합니다.', en: 'Prepare schema-grounded queries and execution validation step by step.' }, icon: 'database',
    steps: [{ builderId: 'text-to-sql', note: { ko: '스키마와 질문에서 읽기 전용 SQL을 도출하세요.', en: 'Derive read-only SQL from schema and question.' } }, { builderId: 'llm-evaluation', note: { ko: '결과 집합을 대조하고 중복과 빈 결과를 검사하세요.', en: 'Compare result sets and test duplicates and empty results.' } }],
  },
  {
    id: 'wf-paper',
    title: { ko: '논문 투고 파이프라인', en: 'Paper Submission Pipeline' },
    description: {
      ko: '아이디어 → 실험 설계 → 작성 → 자가 리뷰 → 학회 전략의 전 주기.',
      en: 'Idea → experiment → writing → self-review → venue strategy.',
    },
    icon: 'target',
    steps: [
      { builderId: 'idea', note: { ko: '방향과 문헌으로 연구 기회를 좁힌다', en: 'Narrow the research opportunity' } },
      { builderId: 'experiment', note: { ko: '가설을 검증할 실험 플랜 설계', en: 'Design experiments for the hypothesis' } },
      { builderId: 'writing', note: { ko: '실측 결과만 사용해 학회용 LaTeX 초안 작성', en: 'Draft venue LaTeX using measured results only' } },
      { builderId: 'paper-review', note: { ko: '제출 전 다중 페르소나로 자가 리뷰', en: 'Self-review with multi-persona before submission' } },
      { builderId: 'conference', note: { ko: '투고처·타이밍·포지셔닝 전략 수립', en: 'Decide venue, timing, positioning' } },
    ],
  },
  {
    id: 'wf-debug',
    title: { ko: '디버그 & 재현', en: 'Debug & Reproduce' },
    description: {
      ko: '에러 진단 → 최소 재현 → 실험으로 검증.',
      en: 'Diagnose → minimal repro → verify with an experiment.',
    },
    icon: 'shield-check',
    steps: [
      { builderId: 'error-analysis', note: { ko: '에러/로그로 근본 원인 가설', en: 'Form root-cause hypotheses' } },
      { builderId: 'code-gen', note: { ko: '최소 재현 예제(MCVE) 구현', en: 'Build a minimal repro' } },
      { builderId: 'experiment', note: { ko: '수정 전후를 비교하는 검증 실험', en: 'A/B experiment to confirm the fix' } },
    ],
  },
  {
    id: 'wf-data',
    title: { ko: '데이터 프로젝트', en: 'Data Project' },
    description: {
      ko: '데이터셋 설계 → 정제 → EDA → 모델링 실험.',
      en: 'Dataset design → cleaning → EDA → modeling.',
    },
    icon: 'database',
    steps: [
      { builderId: 'dataset-design', note: { ko: '스키마·품질·평가 프로토콜 설계', en: 'Design schema, QA, eval protocol' } },
      { builderId: 'data-cleaning', note: { ko: '결측/이상치/누수 방지 정제', en: 'Clean with leakage prevention' } },
      { builderId: 'experiment', note: { ko: 'EDA 결과로 가설 세우고 실험', en: 'Turn EDA into hypotheses & experiments' } },
    ],
  },
  {
    id: 'wf-learn',
    title: { ko: '개념 학습 → 정착', en: 'Learn & Solidify' },
    description: {
      ko: '개념 설명 → 문헌 조사 → 자가 점검 퀴즈.',
      en: 'Concept explanation → literature → self-quiz.',
    },
    icon: 'graduation-cap',
    steps: [
      { builderId: 'explain', note: { ko: '수준에 맞춰 개념 학습', en: 'Learn at your level' } },
      { builderId: 'literature-review', note: { ko: '주변 문헌으로 맥락 파악', en: 'Context via related literature' } },
      { builderId: 'idea', note: { ko: '학습을 연구 질문으로 발전', en: 'Grow learning into research questions' } },
    ],
  },
  {
    id: 'wf-rebuttal',
    title: { ko: '리뷰 대응 / Rebuttal', en: 'Review Response' },
    description: {
      ko: '논문 자가 리뷰로 약점 파악 → 리뷰어 관점 Rebuttal 작성.',
      en: 'Find weaknesses via self-review → write the rebuttal.',
    },
    icon: 'message-square-reply',
    steps: [
      { builderId: 'paper-review', note: { ko: '모의 심사로 근거가 약한 주장 점검', en: 'Identify weak claims in a simulated review' } },
      { builderId: 'rebuttal', note: { ko: '모의 심사와 실제 리뷰를 구분하고 실제 코멘트에만 답변', en: 'Respond only to actual comments, keeping simulated reviews separate' } },
    ],
  },
];
