// A few ordered inputs keep each preparation small enough to verify by hand.
import type { BookText } from './interactive-book';

const t = (ko: string, en: string): BookText => ({ ko, en });
const four = [0, 1, 2, 3];
function example(question: BookText, input: BookText, output: BookText, tex: string,
  evaluate: (x: number) => number, takeaway: BookText, inputs: number[] = four) {
  return { question, input, output, tex, takeaway, points: inputs.map(x => ({ x, y: evaluate(x) })) };
}
export const domainVisualExamples = {
  'logic-proof': example(
    t('권한이 두 개 필요하다면 한 개만 있어도 문이 열릴까요?', 'A door needs two permissions. Will one open it?'),
    t('보유 권한 수', 'Permissions held'),
    t('열림 = 1', 'Open = 1'),
    String.raw`y=\mathbf{1}_{x=2}`,
    x => Number(x===2),
    t(
      '두 권한을 모두 받은 경우에만 문이 열립니다. 이것이 논리곱의 조건입니다.',
      'The door opens only when both permissions are present. This is the condition for logical AND.',
    ),
    [0,1,2],
  ),
  'elementary-math': example(
    t(
      '택시 기본요금이 3천 원이면 1km마다 요금은 어떻게 변할까요?',
      'A taxi starts at 3 thousand won. What does each kilometre add?',
    ),
    t('거리 (km)', 'Distance (km)'),
    t('요금 (천 원)', 'Fare (thousand won)'),
    'y=3+2x',
    x => 3+2*x,
    t(
      '거리가 0이어도 기본요금은 남습니다. 기울기 2는 1km마다 더하는 금액입니다.',
      'At zero distance the base fare remains. The slope of two is the fare added per kilometre.',
    ),
  ),
  'discrete-math': example(
    t('전등 스위치를 하나 더 달면 설정은 몇 배가 될까요?', 'How many settings does one extra light switch give you?'),
    t('독립 스위치 수', 'Independent switches'),
    t('설정 수', 'Settings'),
    'y=2^x',
    x => 2**x,
    t(
      '기존 설정마다 새 스위치를 켜거나 끌 수 있어 경우의 수가 두 배가 됩니다.',
      'Each old setting allows the new switch to be on or off. This doubles the count.',
    ),
  ),
  'linear-algebra': example(
    t('화살표를 같은 방향으로 두 배 늘리면 끝점은 어디일까요?', 'Where does an arrow end when you double its length?'),
    t('원래 가로 성분', 'Original horizontal component'),
    t('변환한 가로 성분', 'Scaled horizontal component'),
    'y=2x',
    x => 2*x,
    t(
      '왼쪽을 향하는 성분도 두 배가 됩니다. 원점은 제자리에 남습니다.',
      'A leftward component doubles too. The origin stays fixed.',
    ),
    [-1,0,1,2],
  ),
  'analysis': example(
    t('정사각형의 한 변을 조금 늘리면 넓이는 얼마나 빨리 늘까요?', 'How fast does a square gain area when its side grows?'),
    t('변의 길이', 'Side length'),
    t('넓이 변화율', 'Area growth rate'),
    String.raw`A=x^2,\quad A'=2x`,
    x => 2*x,
    t(
      '긴 변에 같은 폭의 띠를 붙이면 넓이가 더 많이 늘어납니다. 그래프의 값은 그 순간의 변화율입니다.',
      'An equally thin strip adds more area along a longer side. Each value is the instantaneous growth rate.',
    ),
  ),
  'matrix-calculus': example(
    t(
      '두 번째 입력을 고정하면 첫 번째 가중치의 영향은?',
      'How much does the first weight matter when the second input is fixed?',
    ),
    t('첫 번째 입력', 'First input'),
    t('출력의 가중치 민감도', 'Output sensitivity'),
    String.raw`s=w_1x+w_2,\quad \partial s/\partial w_1=x`,
    x => x,
    t(
      '입력이 0이면 첫 가중치를 바꿔도 출력이 그대로입니다. 음수 입력에서는 변화 방향이 뒤집힙니다.',
      'At zero input the first weight has no effect. A negative input reverses the change.',
    ),
    [-2,-1,0,1],
  ),
  'complex-analysis': example(
    t(
      '복소평면에서 위로 이동하면 원점까지 거리의 제곱은?',
      'Move up the complex plane. How does squared distance from the origin change?',
    ),
    t('허수 성분', 'Imaginary part'),
    t('거리 제곱', 'Squared distance'),
    String.raw`z=1+ix,\quad |z|^2=1+x^2`,
    x => 1+x*x,
    t(
      '실수 성분은 1에 고정했습니다. 같은 거리만큼 위나 아래로 움직이면 원점까지 거리는 같습니다.',
      'The real part stays at one. Moving equally far up or down gives the same distance.',
    ),
    [-1,0,1,2],
  ),
  'tensor-methods': example(
    t('흑백 영상을 쌓으면 저장할 숫자는 몇 개일까요?', 'How many numbers do stacked grayscale images contain?'),
    t('영상 수', 'Images'),
    t('숫자 수', 'Entries'),
    'y=2\\cdot3\\cdot x',
    x => 6*x,
    t(
      '가로 3칸, 세로 2칸인 영상 한 장마다 여섯 값이 추가됩니다. 새 축은 어느 영상인지 표시합니다.',
      'Each two-by-three image adds six entries. The new axis selects the image.',
    ),
  ),
  'abstract-algebra': example(
    t('세 칸짜리 회전판을 계속 한 칸씩 돌리면?', 'Where do repeated clicks on a three-position dial take you?'),
    t('클릭 수', 'Clicks'),
    t('위치 번호', 'Position'),
    String.raw`y=x\bmod 3`,
    x => x%3,
    t(
      '세 번 돌리면 시작 위치로 돌아옵니다. 회전 횟수는 달라도 같은 상태를 만들 수 있습니다.',
      'Three clicks return to the start. Different counts can produce the same state.',
    ),
  ),
  'functional-analysis': example(
    t('신호 전체를 키우면 신호의 길이는?', 'What happens to signal length when every sample is amplified?'),
    t('증폭 계수', 'Gain'),
    t('신호 노름', 'Signal norm'),
    String.raw`\|x(3,4)\|_2=5|x|`,
    x => 5*Math.abs(x),
    t(
      '부호를 바꾸면 신호가 뒤집히지만 길이는 같습니다. 두 성분을 함께 측정한 결과입니다.',
      'Changing sign flips the signal and preserves its length. Both components contribute to the measurement.',
    ),
    [-1,0,1,2],
  ),
  'approximation-kernels': example(
    t('가까운 이웃에 더 큰 가중치를 주려면?', 'How can a nearby neighbour receive more weight?'),
    t('중심까지 거리', 'Distance to centre'),
    t('삼각 커널 가중치', 'Tent kernel weight'),
    String.raw`y=\max(0,1-x/2)`,
    x => Math.max(0,1-x/2),
    t(
      '중심에서 가중치는 1이고 거리 2부터는 0입니다. 이 예제에서는 가까운 표본만 추정에 기여합니다.',
      'Weight starts at one and reaches zero at distance two. Only nearby samples contribute in this example.',
    ),
  ),
  'harmonic-analysis': example(
    t('파동을 반 주기씩 건너뛰며 측정하면?', 'What do you measure every half cycle of a wave?'),
    t('반 주기 수', 'Half cycles'),
    t('파동 높이', 'Wave height'),
    String.raw`y=\cos(\pi x)`,
    x => (-1)**x,
    t(
      '꼭대기와 골을 번갈아 측정합니다. 중간의 높이는 이 표본만으로 직접 볼 수 없습니다.',
      'Measurements alternate between crest and trough. The heights in between were not sampled.',
    ),
  ),
  'geometry-topology': example(
    t('바둑판 길에서 대각선 지름길을 쓸 수 없다면?', 'How far is a destination when streets allow only grid moves?'),
    t('동쪽 블록 수', 'Blocks east'),
    t('최단 블록 수', 'Shortest block count'),
    'y=|x|+2',
    x => Math.abs(x)+2,
    t(
      '목적지는 북쪽으로 두 블록 떨어져 있습니다. 서쪽 한 블록과 동쪽 한 블록은 거리에 똑같이 기여합니다.',
      'The destination is two blocks north. One block west costs as much distance as one block east.',
    ),
    [-1,0,1,2],
  ),
  'symmetry-groups': example(
    t('정사각형을 돌려도 꼭짓점까지 거리가 같을까요?', 'Does a square corner stay equally far from the centre as it turns?'),
    t('90도 회전 수', 'Quarter turns'),
    t('중심까지 거리 제곱', 'Squared radius'),
    String.raw`y=\|R^x(1,1)\|^2=2`,
    () => 2,
    t(
      '꼭짓점 좌표는 바뀌지만 거리는 그대로입니다. 회전 대칭에서 보존되는 양을 찾은 것입니다.',
      'The corner changes coordinates while its distance stays fixed. Squared radius is invariant under rotation.',
    ),
  ),
  probability: example(
    t('공정한 동전을 여러 번 던져 모두 앞면일 확률은?', 'How likely are all heads in repeated fair tosses?'),
    t('독립 시행 수', 'Independent tosses'),
    t('모두 앞면일 확률', 'All-heads probability'),
    'y=(1/2)^x',
    x => .5**x,
    t(
      '앞면이 한 번 더 필요할 때마다 가능한 경로의 절반만 남습니다.',
      'Each additional required head keeps half of the previously successful paths.',
    ),
    [1,2,3,4],
  ),
  'measure-probability': example(
    t('길이 4인 막대에 균일하게 점을 찍으면?', 'Place a point uniformly on a rod of length four. Where will it land?'),
    t('왼쪽에서 잰 구간 길이', 'Length from left end'),
    t('구간 안에 들 확률', 'Probability in interval'),
    'y=x/4',
    x => x/4,
    t(
      '구간을 두 배 늘리면 확률도 두 배입니다. 같은 길이에 같은 확률을 배정했기 때문입니다.',
      'Doubling interval length doubles its probability because equal lengths get equal probability.',
    ),
    [0,1,2,4],
  ),
  statistics: example(
    t('마지막 관측값 하나가 평균을 얼마나 바꿀까요?', 'How much can the last reading move an average?'),
    t('마지막 관측값', 'Final reading'),
    t('세 값의 평균', 'Mean of three'),
    String.raw`y=(3+6+x)/3`,
    x => (9+x)/3,
    t(
      '앞의 두 값은 3과 6입니다. 마지막 값이 3 오르면 평균은 1 오릅니다.',
      'The first two readings are three and six. Raising the last by three raises the mean by one.',
    ),
    [0,3,6,9],
  ),
  'bayesian-inference': example(
    t('앞면이 더 잘 나오는 동전이라면 관측 후 믿음은?', 'How do heads change the odds for a coin biased toward heads?'),
    t('연속 앞면 수', 'Consecutive heads'),
    t('편향 대 공정 오즈', 'Biased-to-fair odds'),
    String.raw`O=(0.75/0.5)^x`,
    x => 1.5**x,
    t(
      '두 가설을 똑같이 믿고 시작했습니다. 앞면 하나마다 편향 동전 쪽 오즈는 1.5배가 됩니다.',
      'Start with equally likely hypotheses. Each head multiplies the odds for the biased coin by 1.5.',
    ),
  ),
  'information-theory': example(
    t('공정한 동전 결과를 차례로 알려주면 얼마나 배울까요?', 'How much information do successive fair coin results reveal?'),
    t('독립 동전 수', 'Independent coins'),
    t('정보량 (비트)', 'Information (bits)'),
    String.raw`y=-\log_2(2^{-x})=x`,
    x => x,
    t(
      '각 결과는 남은 후보를 절반으로 줄입니다. 한 번 줄일 때마다 1비트가 쌓입니다.',
      'Each result halves the remaining possibilities. Each halving adds one bit.',
    ),
  ),
  'high-dimensional': example(
    t('한 축마다 같은 오차가 나면 전체 오차는?', 'What happens when every coordinate has the same error?'),
    t('좌표 수', 'Coordinates'),
    t('오차 길이 제곱', 'Squared error length'),
    String.raw`y=\textstyle\sum_{i=1}^{x}2^2=4x`,
    x => 4*x,
    t(
      '좌표 하나의 오차는 2로 고정했습니다. 제곱 오차를 더하면 차원이 늘수록 전체 값이 커집니다.',
      'Each coordinate has error two. Adding the squared errors makes the total grow with dimension.',
    ),
    [1,2,3,4],
  ),
  'graphical-models': example(
    t('세 센서가 독립이면 모두 켜질 확률은?', 'If sensors are independent, how often are all of them on?'),
    t('연결한 센서 수', 'Sensors considered'),
    t('모두 켜질 확률', 'All-on probability'),
    'y=(1/2)^x',
    x => .5**x,
    t(
      '각 센서의 켜질 확률은 절반입니다. 공통 원인이 센서들을 함께 켠다면 이 곱셈 규칙을 다시 검토해야 합니다.',
      'Each sensor is on half the time. A shared cause that switches sensors together would require checking independence.',
    ),
    [1,2,3],
  ),
  'coding-algorithmic-information': example(
    t('서로 다른 표식을 담으려면 비트가 얼마나 필요할까요?', 'How many labels can a fixed-length binary code distinguish?'),
    t('코드 길이 (비트)', 'Code length (bits)'),
    t('구별할 표식 수', 'Distinct labels'),
    'y=2^x',
    x => 2**x,
    t(
      '비트 한 자리마다 두 갈래로 나뉩니다. 세 자리로는 여덟 표식을 구별합니다.',
      'Each bit offers two branches. Three bits distinguish eight labels.',
    ),
    [1,2,3,4],
  ),
  'stochastic-processes': example(
    t('대칭 동전 보행에서 위치의 불확실성은?', 'How does uncertainty grow in a fair random walk?'),
    t('독립 걸음 수', 'Independent steps'),
    t('위치 분산', 'Position variance'),
    String.raw`\operatorname{Var}(S_x)=x`,
    x => x,
    t(
      '매번 왼쪽 또는 오른쪽으로 한 칸 갑니다. 평균 위치는 0이어도 매 걸음의 분산 1은 더해집니다.',
      'Each step moves one unit left or right from a start at zero. Mean position stays zero while unit step variances add.',
    ),
  ),
  causality: example(
    t('같은 밭에 물만 더 주는 실험이라면?', 'What changes if only irrigation changes on the same plot?'),
    t('물 추가량 (L)', 'Extra water (L)'),
    t('모형 수확량 (kg)', 'Model yield (kg)'),
    'y=5+2x',
    x => 5+2*x,
    t(
      '이 모형에서는 다른 조건을 고정하면 물 1L가 2kg 차이를 냅니다. 관측 자료에서 이 비교를 하려면 다른 조건도 살펴야 합니다.',
      'Holding other conditions fixed gives a two-kilogram change per litre in this model. Comparing observed farms requires checking other conditions.',
    ),
  ),
  'convex-optimization': example(
    t('어느 지점에서 목표값과의 오차가 가장 작을까요?', 'Where is squared error smallest?'),
    t('선택한 값', 'Chosen value'),
    t('제곱 오차', 'Squared error'),
    'y=(x-2)^2',
    x => (x-2)**2,
    t(
      '목표 2에 가까워지면 오차가 줄고 지나치면 다시 늘어납니다. 목표에서 한 칸 떨어진 두 값의 오차는 같습니다.',
      'Error falls toward the target of two and rises past it. Both points one step from the target have equal error.',
    ),
  ),
  'stochastic-optimization': example(
    t('독립인 기울기 추정치를 평균내면 잡음은?', 'How noisy is the average of independent gradient estimates?'),
    t('배치 크기', 'Batch size'),
    t('평균의 분산', 'Variance of mean'),
    String.raw`\operatorname{Var}(\bar g)=4/x`,
    x => 4/x,
    t(
      '각 추정치의 분산을 4로 두었습니다. 배치를 두 배로 늘릴 때 평균의 분산은 절반이 됩니다.',
      'Each estimate has variance four. Doubling batch size halves the variance of the average.',
    ),
    [1,2,4,8],
  ),
  'variational-geometry': example(
    t(
      '점이 아니라 경로 전체를 늘리면 매끄러움 비용은?',
      'What happens to a smoothness cost when an entire ramp gets steeper?',
    ),
    t('경로의 기울기', 'Ramp slope'),
    t('제곱 기울기 적분', 'Integrated squared slope'),
    String.raw`f(t)=xt,\quad \int_0^1(f')^2dt=x^2`,
    x => x*x,
    t(
      '같은 구간에서 경로의 모든 기울기를 두 배로 하면 비용은 네 배가 됩니다.',
      'Over the same interval, doubling the slope everywhere quadruples the cost.',
    ),
  ),
  'optimal-transport': example(
    t('상자 두 개를 더 멀리 옮기면 운반 비용은?', 'What does it cost to move two boxes farther?'),
    t('이동 거리', 'Distance moved'),
    t('총 운반 비용', 'Total transport cost'),
    'y=2x',
    x => 2*x,
    t(
      '상자 하나를 한 칸 옮기는 비용을 1로 둡니다. 두 상자를 세 칸 옮기면 여섯 단위의 운반이 필요합니다.',
      'One box moved one space costs one. Moving two boxes three spaces costs six.',
    ),
  ),
  'numerical-computing': example(
    t(
      '앞쪽 두 점으로 접선 기울기를 재면 간격이 왜 중요할까요?',
      'Why does spacing matter when estimating a tangent from two points?',
    ),
    t('표본 간격', 'Sample spacing'),
    t('기울기 추정값', 'Slope estimate'),
    String.raw`\frac{(1+x)^2-1}{x}=2+x`,
    x => 2+x,
    t(
      '제곱 함수의 1에서의 기울기는 2입니다. 표본 간격이 작아지면 두 점으로 잰 기울기가 2에 가까워집니다.',
      'The square function has slope two at one. Narrower spacing brings the two-point estimate closer to two.',
    ),
    [.125,.25,.5,1],
  ),
  'differential-equations': example(
    t('매시간 남은 양의 절반이 줄면 얼마가 남을까요?', 'How much remains if the amount halves every hour?'),
    t('시간 (h)', 'Time (h)'),
    t('남은 양 (g)', 'Remaining amount (g)'),
    String.raw`y=8\cdot 2^{-x}`,
    x => 8*2**(-x),
    t(
      '같은 한 시간이 지나도 줄어드는 양은 4g, 2g, 1g으로 작아집니다. 변화율이 남은 양에 비례하는 감쇠입니다.',
      'The hourly losses are four, two and one gram. This is decay at a rate proportional to the amount left.',
    ),
  ),
  'numerical-simulation': example(
    t(
      '가속하는 물체를 일정 속도씩 나누어 따라가면?',
      'What distance does a stepwise simulation predict for an accelerating object?',
    ),
    t('한 초를 나눈 칸 수', 'Steps in one second'),
    t('추정 거리 (m)', 'Estimated distance (m)'),
    String.raw`v(t)=2t,\quad d_{\rm left}=1-1/x`,
    x => 1-1/x,
    t(
      '각 구간의 시작 속도를 씁니다. 계속 빨라지는 물체라서 실제 거리 1m보다 짧게 계산되고, 칸을 나눌수록 차이가 줄어듭니다.',
      'Each interval uses its starting speed. As speed rises, this underestimates the true metre of travel. Finer steps shrink the gap.',
    ),
    [1,2,4,8],
  ),
  'algorithms-complexity': example(
    t('명단의 모든 두 사람을 한 번씩 만나게 하려면?', 'How many meetings let every pair in a group meet once?'),
    t('사람 수', 'People'),
    t('서로 다른 쌍', 'Distinct pairs'),
    'y=x(x-1)/2',
    x => x*(x-1)/2,
    t(
      '네 번째 사람은 기존 세 명과 만납니다. 사람이 한 명 늘 때마다 추가 비교 수도 커집니다.',
      'The fourth person meets three others. Each added person creates more comparisons than the previous one.',
    ),
    [1,2,3,4],
  ),
  'discrete-optimization': example(
    t('무게가 2인 상자를 배낭에 몇 개 넣을 수 있을까요?', 'How many whole boxes of weight two fit in a bag?'),
    t('무게 한도', 'Weight limit'),
    t('최대 상자 수', 'Maximum whole boxes'),
    String.raw`y=\lfloor x/2\rfloor`,
    x => Math.floor(x/2),
    t(
      '한도가 한 칸 늘어도 상자를 반으로 나눌 수 없어 답이 그대로인 구간이 있습니다.',
      'An extra unit of capacity sometimes changes nothing because a box must stay whole.',
    ),
    [1,2,3,4],
  ),
  'physical-modeling': example(
    t('속도가 일정한 수레는 언제 눈금에 닿을까요?', 'When will a cart moving at constant speed reach a mark?'),
    t('시간 (s)', 'Time (s)'),
    t('거리 (m)', 'Distance (m)'),
    'd=2t',
    x => 2*x,
    t(
      '원점에서 출발해 초마다 2m 갑니다. 시간에 속도를 곱하면 단위도 미터가 됩니다.',
      'Starting at zero the cart travels two metres each second. Multiplying seconds by metres per second gives metres.',
    ),
  ),
  'classical-mechanics': example(
    t(
      '같은 수레의 속도가 두 배면 운동에너지도 두 배일까요?',
      'Does doubling the speed of the same cart double its kinetic energy?',
    ),
    t('속력 (m/s)', 'Speed (m/s)'),
    t('운동에너지 (J)', 'Kinetic energy (J)'),
    String.raw`m=2,\quad K=mv^2/2=v^2`,
    x => x*x,
    t(
      '질량 2kg을 고정하면 속력 1과 2에서 에너지는 1J과 4J입니다. 속력의 제곱이 들어가기 때문입니다.',
      'With mass fixed at two kilograms, speeds one and two give one and four joules. Speed enters squared.',
    ),
  ),
  'analytical-mechanics': example(
    t('용수철을 더 늘리면 추가로 얼마나 일을 해야 할까요?', 'How much energy do you store by stretching a spring farther?'),
    t('변위 (m)', 'Displacement (m)'),
    t('위치에너지 (J)', 'Potential energy (J)'),
    String.raw`k=2,\quad U=kx^2/2=x^2`,
    x => x*x,
    t(
      '평형점에서 멀어질수록 복원력이 커집니다. 늘리든 누르든 변위의 크기가 같으면 저장 에너지도 같습니다.',
      'The restoring force grows away from equilibrium. Equal stretches and compressions store equal energy.',
    ),
    [-1,0,1,2],
  ),
  'waves-optics': example(
    t('파동 마루가 더 자주 지나가면 파장은?', 'If crests pass more often, how far apart are they?'),
    t('진동수 (Hz)', 'Frequency (Hz)'),
    t('파장 (m)', 'Wavelength (m)'),
    String.raw`v=4,\quad \lambda=v/f`,
    x => 4/x,
    t(
      '파동의 속력은 초당 4m입니다. 같은 거리를 지나가는 마루 수가 두 배면 마루 사이 거리는 절반입니다.',
      'Wave speed is four metres per second. Twice as many crests over the same distance means half the spacing.',
    ),
    [1,2,4,8],
  ),
  electromagnetism: example(
    t(
      '같은 저항에 전압을 높이면 전류는?',
      'What happens to current when you raise the voltage across a fixed resistor?',
    ),
    t('전압 (V)', 'Voltage (V)'),
    t('전류 (A)', 'Current (A)'),
    String.raw`R=2,\quad I=V/R`,
    x => x/2,
    t(
      '저항이 2옴으로 일정하면 2V마다 1A가 더 흐릅니다.',
      'With resistance fixed at two ohms, each additional two volts increases current by one ampere.',
    ),
  ),
  'continuum-physics': example(
    t('밀도가 같은 액체를 더 넓은 단면으로 흘리면?', 'How does a wider opening affect flow at the same uniform speed?'),
    t('단면적 (m²)', 'Area (m²)'),
    t('체적 유량 (m³/s)', 'Volume flow (m³/s)'),
    String.raw`v=2,\quad Q=Av`,
    x => 2*x,
    t(
      '단면에 수직인 속력은 초당 2m입니다. 단면적을 두 배로 하면 초당 통과하는 부피도 두 배입니다.',
      'Uniform normal speed is two metres per second. Doubling the opening doubles the volume passing per second.',
    ),
    [1,2,3,4],
  ),
  'thermo-statmech': example(
    t('분자 두 개를 두 칸에 놓는 방법은 몇 가지일까요?', 'How many ways can two labelled particles occupy two boxes?'),
    t('왼쪽 입자 수', 'Particles on left'),
    t('배치 수', 'Arrangements'),
    String.raw`y=\binom{2}{x}`,
    x => x===1?2:1,
    t(
      '하나씩 나뉘면 왼쪽에 어느 입자를 놓을지 두 방법이 있습니다. 한쪽에 몰리면 한 방법뿐입니다.',
      'A split permits either particle on the left. Putting both on one side gives a single arrangement.',
    ),
    [0,1,2],
  ),
  nonequilibrium: example(
    t('뜨거운 물체가 식을 때 온도 차는 어떻게 줄까요?', 'How does excess temperature fall as an object cools?'),
    t('반감 시간 수', 'Half-lives elapsed'),
    t('주변과 온도 차 (K)', 'Excess temperature (K)'),
    String.raw`\Delta T=16\cdot 2^{-x}`,
    x => 16*2**(-x),
    t(
      '주변 온도가 일정하고 선형 냉각 법칙을 따른다고 둡니다. 같은 시간마다 남은 온도 차의 절반이 줄어듭니다.',
      'Assume fixed surroundings and linear cooling. Each equal interval halves the remaining temperature difference.',
    ),
  ),
  'quantum-physics': example(
    t(
      '한 상태의 진폭이 음수이면 그 상태의 확률도 음수일까요?',
      'Can a negative amplitude give a negative outcome probability?',
    ),
    t('실수 진폭', 'Real amplitude'),
    t('측정 확률', 'Outcome probability'),
    String.raw`P=|x|^2`,
    x => x*x,
    t(
      '진폭의 부호가 달라도 절댓값이 같으면 이 결과의 확률은 같습니다. 부호 차이는 다른 경로와 합칠 때 드러날 수 있습니다.',
      'Opposite signs with equal magnitude give the same probability for this outcome. The sign can matter when paths combine.',
    ),
    [-1,-.5,0,.5],
  ),
  'field-multiscale': example(
    t('서로 반대인 두 측정값을 한 칸으로 평균내면?', 'What survives when two opposite local fluctuations are averaged?'),
    t('국소 변동 크기', 'Local fluctuation size'),
    t('두 칸의 평균', 'Two-cell mean'),
    String.raw`y=((2+x)+(2-x))/2=2`,
    () => 2,
    t(
      '양쪽 칸의 차이는 커져도 평균은 2입니다. 큰 눈금으로 보면 작은 눈금의 차이를 잃을 수 있습니다.',
      'The two cells move farther apart in value while the mean stays at two. Coarse measurements can hide local differences.',
    ),
  ),
  relativity: example(
    t('빛이 왕복 신호를 보내면 거리는 어떻게 잴까요?', 'How can a round-trip light signal measure distance?'),
    t('왕복 시간 (s)', 'Round-trip time (s)'),
    t('거울까지 거리 (광초)', 'Mirror distance (light-seconds)'),
    String.raw`d=c\,t/2`,
    x => x/2,
    t(
      '관측자와 거울이 같은 관성계에 정지해 있습니다. 신호가 같은 길을 두 번 지나므로 빛이 간 거리의 절반이 거울까지 거리입니다.',
      'Observer and mirror are at rest in the same inertial frame. Light traverses the separation twice, so the mirror distance is half the total path.',
    ),
    [1,2,3,4],
  ),
  'matter-computation': example(
    t('같은 메모리 버스로 데이터를 두 배 보내면?', 'What happens when twice as much data crosses the same memory bus?'),
    t('데이터 (GB)', 'Data (GB)'),
    t('전송 시간 (s)', 'Transfer time (s)'),
    String.raw`t=D/B,\quad B=2\,\mathrm{GB/s}`,
    x => x/2,
    t(
      '대역폭이 초당 2GB이고 추가 지연을 무시하면 4GB 전송에 2초가 걸립니다.',
      'At two gigabytes per second and with no extra latency, four gigabytes take two seconds.',
    ),
    [1,2,3,4],
  ),
  'learning-theory': example(
    t('검증 문제 네 개에서 오답이 늘면 경험적 위험은?', 'How does empirical risk change on four validation cases?'),
    t('틀린 개수', 'Mistakes'),
    t('평균 손실', 'Mean loss'),
    String.raw`\hat R=x/4`,
    x => x/4,
    t(
      '오답마다 손실 1, 정답마다 0을 줍니다. 한 문제를 더 틀릴 때 네 사례의 평균 손실은 0.25 커집니다.',
      'Assign one to an error and zero to a correct answer. Each additional mistake raises the average over four cases by 0.25.',
    ),
    [0,1,2,4],
  ),
  'control-decision': example(
    t('매번 목표까지 남은 차이의 절반만 보정하면?', 'What if a controller corrects half the remaining error each time?'),
    t('보정 횟수', 'Corrections'),
    t('남은 오차', 'Remaining error'),
    String.raw`e_x=8(1/2)^x`,
    x => 8*.5**x,
    t(
      '첫 보정은 4, 다음은 2만큼 움직입니다. 목표에 가까워질수록 움직임도 작아집니다.',
      'The first correction moves four units, the next two. Corrections shrink as the target approaches.',
    ),
  ),
  'game-theory': example(
    t('두 전략의 보상이 다르면 섞어 쓸 때 평균 보상은?', 'How does mixing two strategies change the expected payoff?'),
    t('전략 A를 쓸 확률', 'Probability of strategy A'),
    t('기대 보상', 'Expected payoff'),
    'y=4x+0(1-x)',
    x => 4*x,
    t(
      '상대의 행동을 고정하고 A의 보상을 4, B의 보상을 0으로 둡니다. A를 절반 쓰면 평균 보상은 2입니다.',
      'Fix the opponent’s move. A pays four and B pays zero. Choosing A half the time gives expected payoff two.',
    ),
    [0,.25,.5,1],
  ),
  'statistical-privacy': example(
    t('한 사람의 값이 바뀌면 공개 평균은 최대 얼마나 변할까요?', 'How far can one changed record move a released mean?'),
    t('집단 크기', 'Group size'),
    t('최대 평균 변화', 'Largest mean change'),
    String.raw`\Delta=1/x`,
    x => 1/x,
    t(
      '값은 0 또는 1이고 사람 수는 고정입니다. 한 값을 교체할 때의 최대 변화는 잡음 크기를 정할 때 쓰는 민감도입니다.',
      'Values are zero or one and group size stays fixed. The largest change under one replacement is the sensitivity used when calibrating noise.',
    ),
    [1,2,4,8],
  ),
  'inverse-problems': example(
    t(
      '작은 계수로 나누어 원래 신호를 복원하면 잡음은?',
      'What happens to measurement noise when recovery divides by a small gain?',
    ),
    t('측정 계수', 'Measurement gain'),
    t('복원 오차 크기', 'Recovery error'),
    String.raw`b=xu+1,\quad |b/x-u|=1/x`,
    x => 1/x,
    t(
      '측정에 오차 1이 더해졌습니다. 계수 0.25로 나누면 원래 신호의 추정 오차는 4로 커집니다.',
      'The measurement has an additive error of one. Dividing by a gain of 0.25 enlarges the recovered error to four.',
    ),
    [.125,.25,.5,1],
  ),
  'research-methods': example(
    t(
      '같은 사례에서 새 방법은 기준보다 얼마나 개선됐을까요?',
      'How much lower is the error than the baseline on the same case?',
    ),
    t('새 방법의 오차', 'New method error'),
    t('기준 대비 개선', 'Improvement over baseline'),
    'y=3-x',
    x => 3-x,
    t(
      '같은 사례에서 기준 오차는 3입니다. 개선이 양수이면 새 방법의 오차가 작고 음수이면 더 큽니다.',
      'Baseline error is three on the same case. A positive improvement means a smaller error for the new method. A negative one means a larger error.',
    ),
    [1,2,3,4],
  ),
} satisfies Record<string, ReturnType<typeof example>>;

export function domainExample(id: string) {
  return Object.hasOwn(domainVisualExamples, id)
    ? domainVisualExamples[id as keyof typeof domainVisualExamples]
    : undefined;
}
