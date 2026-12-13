'use client';
import { researchRecordsId } from '@/data/research-records-reader';
import ResearchRecordsLab from './research-records-lab';
import { evidenceRolesId } from '@/data/evidence-roles-reader';
import EvidenceRolesLab from './evidence-roles-lab';
import { dimensionConvergenceId } from '@/data/dimension-convergence-reader';
import DimensionConvergenceLab from './dimension-convergence-lab';
import { availabilityLeakageId } from '@/data/availability-leakage-reader';
import AvailabilityLeakageLab from './availability-leakage-lab';
import { pairedSignTestId } from '@/data/paired-sign-test-reader';
import PairedSignTestLab from './paired-sign-test-lab';
import { randomizedControlsId } from '@/data/randomized-controls-reader';
import RandomizedControlsLab from './randomized-controls-lab';
import { baselineBudgetsId } from '@/data/baseline-budgets-reader';
import BaselineBudgetsLab from './baseline-budgets-lab';
import { aggregationProofId } from '@/data/aggregation-proof-reader';
import AggregationProofLab from './aggregation-proof-lab';
import { contributionEvidenceId } from '@/data/contribution-evidence-reader';
import ContributionEvidenceLab from './contribution-evidence-lab';
import { researchHypothesesId } from '@/data/research-hypotheses-reader';
import ResearchHypothesesLab from './research-hypotheses-lab';
import { modelDiscrepancyId } from '@/data/model-discrepancy-reader';
import ModelDiscrepancyLab from './model-discrepancy-lab';
import { dynamicsResidualsId } from '@/data/dynamics-residuals-reader';
import DynamicsResidualsLab from './dynamics-residuals-lab';
import { uncertaintyPropagationId } from '@/data/uncertainty-propagation-reader';
import UncertaintyPropagationLab from './uncertainty-propagation-lab';
import { optimalSensorAllocationId } from '@/data/optimal-sensor-allocation-reader';
import OptimalSensorAllocationLab from './optimal-sensor-allocation-lab';
import { kalmanAssimilationId } from '@/data/kalman-assimilation-reader';
import KalmanAssimilationLab from './kalman-assimilation-lab';
import { discreteAdjointId } from '@/data/discrete-adjoint-reader';
import DiscreteAdjointLab from './discrete-adjoint-lab';
import { gaussianBayesianId } from '@/data/gaussian-bayesian-reader';
import GaussianBayesianLab from './gaussian-bayesian-lab';
import { tikhonovNoiseGainId } from '@/data/tikhonov-noise-gain-reader';
import TikhonovNoiseGainLab from './tikhonov-noise-gain-lab';
import { sensorIdentifiabilityId } from '@/data/sensor-identifiability-reader';
import SensorIdentifiabilityLab from './sensor-identifiability-lab';
import { illPosednessId } from '@/data/ill-posedness-reader';
import IllPosednessLab from './ill-posedness-lab';
import { coolingInverseId } from '@/data/cooling-inverse-reader';
import CoolingInverseLab from './cooling-inverse-lab';
import { physicalValidationId } from '@/data/physical-validation-reader';
import PhysicalValidationLab from './physical-validation-lab';
import { energyMeasurementId } from '@/data/energy-measurement-reader';
import EnergyMeasurementLab from './energy-measurement-lab';
import { landauerErasureId } from '@/data/landauer-erasure-reader';
import LandauerErasureLab from './landauer-erasure-lab';
import { taskEnergyId } from '@/data/task-energy-reader';
import TaskEnergyLab from './task-energy-lab';
import { memoryRooflineId } from '@/data/memory-roofline-reader';
import MemoryRooflineLab from './memory-roofline-lab';
import { photodiodeNoiseId } from '@/data/photodiode-noise-reader';
import PhotodiodeNoiseLab from './photodiode-noise-lab';
import { photonicInterferometerId } from '@/data/photonic-interferometer-reader';
import PhotonicInterferometerLab from './photonic-interferometer-lab';
import { photodiodeBandwidthId } from '@/data/photodiode-bandwidth-reader';
import PhotodiodeBandwidthLab from './photodiode-bandwidth-lab';
import { electronicBandsId } from '@/data/electronic-bands-reader';
import ElectronicBandsLab from './electronic-bands-lab';
import { phononDispersionId } from '@/data/phonon-dispersion-reader';
import PhononDispersionLab from './phonon-dispersion-lab';
import { weakFieldClockId } from '@/data/weak-field-clock-reader';
import WeakFieldClockLab from './weak-field-clock-lab';
import { rindlerObservablesId } from '@/data/rindler-observables-reader';
import RindlerObservablesLab from './rindler-observables-lab';
import { schwarzschildRedshiftId } from '@/data/schwarzschild-redshift-reader';
import SchwarzschildRedshiftLab from './schwarzschild-redshift-lab';
import { einsteinFluidCurvatureId } from '@/data/einstein-fluid-curvature-reader';
import EinsteinFluidCurvatureLab from './einstein-fluid-curvature-lab';
import { greatCircleGeodesicId } from '@/data/great-circle-geodesic-reader';
import GreatCircleGeodesicLab from './great-circle-geodesic-lab';
import { rotationalCurvatureId } from '@/data/rotational-curvature-reader';
import RotationalCurvatureLab from './rotational-curvature-lab';
import { fourMomentumId } from '@/data/four-momentum-reader';
import FourMomentumLab from './four-momentum-lab';
import { causalRelayId } from '@/data/causal-relay-reader';
import CausalRelayLab from './causal-relay-lab';
import { minkowskiPathId } from '@/data/minkowski-path-reader';
import MinkowskiPathLab from './minkowski-path-lab';
import { lorentzBoostId } from '@/data/lorentz-boost-reader';
import LorentzBoostLab from './lorentz-boost-lab';
import { slowFastMemoryId } from '@/data/slow-fast-memory-reader';
import SlowFastMemoryLab from './slow-fast-memory-lab';
import { heavyModeMatchingId } from '@/data/heavy-mode-matching-reader';
import HeavyModeMatchingLab from './heavy-mode-matching-lab';
import { isingDecimationId } from '@/data/ising-decimation-reader';
import IsingDecimationLab from './ising-decimation-lab';
import { isingCriticalityId } from '@/data/ising-criticality-reader';
import IsingCriticalityLab from './ising-criticality-lab';
import { legendreResponseUnitId } from '@/data/legendre-response-reader';
import LegendreResponseLab from './legendre-response-lab';
import { scalarGibbsUnitId } from '@/lib/learning-scalar-gibbs-input';
import ScalarGibbsLab from './scalar-gibbs-lab';
import {isBlockOrderTeachingId} from '@/lib/learning-block-order-teaching';
import BlockOrderReaderLab from './block-order-reader-lab';
import {isThermalFieldTeachingId} from '@/lib/learning-thermal-field-teaching';
import ThermalFieldReaderLab from './thermal-field-reader-lab';

import {isRealTimePhaseTeachingId} from '@/lib/learning-real-time-phase-teaching';
import RealTimePhaseReaderLab from './real-time-phase-reader-lab';
import {isSaddleFluctuationTeachingId} from '@/lib/learning-saddle-fluctuation-teaching';
import SaddleFluctuationReaderLab from './saddle-fluctuation-reader-lab';
import {isEuclideanKernelTeachingId} from '@/lib/learning-euclidean-kernel-teaching';
import EuclideanKernelReaderLab from './euclidean-kernel-reader-lab';
import {isBrownianBridgeTeachingId} from '@/lib/learning-brownian-bridge-teaching';
import BrownianBridgeReaderLab from './brownian-bridge-reader-lab';
import {isSpatialSpectrumTeachingId} from '@/lib/learning-spatial-spectrum-teaching';
import SpatialSpectrumReaderLab from './spatial-spectrum-reader-lab';
import {isNongaussianFieldTeachingId} from '@/lib/learning-nongaussian-field-teaching';
import NongaussianFieldReaderLab from './nongaussian-field-reader-lab';
import {isGaussianFieldTeachingId} from '@/lib/learning-gaussian-field-teaching';
import GaussianFieldReaderLab from './gaussian-field-reader-lab';
import {isDuffingSecularTeachingId} from '@/lib/learning-duffing-secular-teaching';
import DuffingSecularReaderLab from './duffing-secular-reader-lab';
import {isBoundaryLayerTeachingId} from '@/lib/learning-boundary-layer-teaching';
import BoundaryLayerReaderLab from './boundary-layer-reader-lab';

import {isQuarticAsymptoticTeachingId} from '@/lib/learning-quartic-asymptotic-teaching';
import QuarticAsymptoticReaderLab from './quartic-asymptotic-reader-lab';

import {isRegularPerturbationTeachingId} from '@/lib/learning-regular-perturbation-teaching';
import RegularPerturbationReaderLab from './regular-perturbation-reader-lab';

import {isGraphGaussTeachingId} from '@/lib/learning-graph-gauss-teaching';
import GraphGaussReaderLab from './graph-gauss-reader-lab';

import {isGaugeOrbitTeachingId} from '@/lib/learning-gauge-orbits-teaching';
import GaugeOrbitReaderLab from './gauge-orbits-reader-lab';

import {isGraphGaugeTeachingId} from '@/lib/learning-graph-gauge-teaching';
import GraphGaugeReaderLab from './graph-gauge-reader-lab';
import {isFieldModesTeachingId} from '@/lib/learning-field-modes-teaching';
import FieldModesReaderLab from './field-modes-reader-lab';
import {isFieldBalanceTeachingId} from '@/lib/learning-field-balance-teaching';
import FieldBalanceReaderLab from './field-balance-reader-lab';
import {isScalarFieldTeachingId} from '@/lib/learning-scalar-field-teaching';
import ScalarFieldReaderLab from './scalar-field-reader-lab';
import {isInformationTeachingId} from '@/lib/learning-information-teaching';
import InformationReaderLab from './information-reader-lab';
import {isQubitTeachingId} from '@/lib/learning-qubit-teaching-input';
import QubitReaderLab from './qubit-reader-lab';
import {isManyBodyTeachingId} from '@/lib/learning-many-body-teaching';
import ManyBodyReaderLab from './many-body-reader-lab';
import QuantumVariationalLab from './quantum-variational-lab';
import { isQuantumVariationalKind } from '@/lib/learning-quantum-variational';
import TensorEntanglementLab from './tensor-lab';
import {isTensorKind as isEntanglementKind} from '@/lib/learning-tensor';
import UncertaintyLab from './uncertainty-lab';
import {isUncertaintyKind} from '@/lib/learning-uncertainty';
import DensityLab from './density-lab';
import {isDensityKind} from '@/lib/learning-density';
import SpinLab from './spin-lab';
import {isSpinKind} from '@/lib/learning-spin';
import UnitaryLab from './unitary-lab';
import {isUnitaryKind} from '@/lib/learning-unitary';
import ObservableLab from './observable-lab';
import {isObservableKind} from '@/lib/learning-observable';
import HilbertLab from './hilbert-lab';
import {isHilbertKind} from '@/lib/learning-hilbert';
import CoarseLab from './coarse-lab';
import {isCoarseKind} from '@/lib/learning-coarse';
import SynchronizationLab from './synchronization-lab';
import {isSynchronizationKind} from '@/lib/learning-synchronization';

import ThermalLab from './thermal-lab';
import {isThermalKind} from '@/lib/learning-thermal';
import EntropyProductionLab from './entropy-production-lab';
import {isEntropyKind}from '@/lib/learning-entropy-production';
import LinearResponseLab from './linear-response-lab';
import {isLrKind}from '@/lib/learning-linear-response';
import FluctuationDissipationLab from './fluctuation-dissipation-lab';
import {isFdtKind}from '@/lib/learning-fluctuation-dissipation';

import CycleReversalLab from './cycle-reversal-lab';
import {isReversalKind}from '@/lib/learning-cycle-reversal';

import ProbabilityCurrentLab from './probability-current-lab';
import {isCurrentKind}from '@/lib/learning-probability-current';
import FokkerPlanckLab from './fokker-planck-lab';
import {isFokkerKind}from '@/lib/learning-fokker-planck';
import MasterEquationLab from './master-equation-lab';
import {isMasterKind}from '@/lib/learning-master-equation';

import FiniteSizeLab from './finite-size-lab';
import {isFiniteSizeKind} from '@/lib/learning-finite-size';
import DetailedBalanceLab from './detailed-balance-lab';
import {isDetailedBalanceKind} from '@/lib/learning-detailed-balance';
import CorrelationsLab from './correlations-lab';
import {isCorrelationKind} from '@/lib/learning-correlations';
import PhaseTransitionsLab from './phase-transitions-lab';
import {isPhaseKind} from '@/lib/learning-phase-transitions';
import BoltzmannGibbsLab from './boltzmann-gibbs-lab';
import { isBoltzmannGibbsKind } from '@/lib/learning-boltzmann-gibbs';
import PartitionLab from './partition-lab';
import {isPartitionKind} from '@/lib/learning-partition';
import EnsembleLab from './ensemble-lab';
import {isEnsembleKind} from '@/lib/learning-ensembles';
import MicroMacroLab from './micro-macro-lab';
import {isMicroMacroKind} from '@/lib/learning-micro-macro';
import FreeEnergyLab from './free-energy-lab';
import {isFreeEnergyKind} from '@/lib/learning-free-energy';
import ThermodynamicLawsLab from './thermodynamic-laws-lab';
import {isThermodynamicLawKind} from '@/lib/learning-thermodynamic-laws';
import TemperatureHeatWorkLab from './temperature-heat-work-lab';
import {isTemperatureHeatWorkKind} from '@/lib/learning-temperature-heat-work';
import {isContinuumKind}from '@/lib/learning-continuum';
import {isElectromagnetismKind}from '@/lib/learning-electromagnetism';
import {isWavesKind} from '@/lib/learning-waves';
import{isAnalyticalMechanicsKind}from '@/lib/learning-analytical-mechanics';
import{isClassicalMechanicsKind}from '@/lib/learning-classical-mechanics';
import {isPhysicalModelingKind} from '@/lib/learning-physical-modeling';
import {isPrivacyKind} from '@/lib/learning-privacy';
import {isGameKind} from '@/lib/learning-games';
import {isCombinatorialKind} from '@/lib/learning-combinatorial';
import { isControlKind } from '@/lib/learning-control';
import { isCausalKind } from '@/lib/learning-causality';
import { isTheoryKind } from '@/lib/learning-theory';
import { isAlgorithmKind } from '@/lib/learning-algorithms';
import { isScientificKind } from '@/lib/learning-scientific';
import { isStochasticKind } from '@/lib/learning-stochastic';
import { isDifferentialKind } from '@/lib/learning-differential';
import { isNumericalKind } from '@/lib/learning-numerical';
import { isTransportKind } from '@/lib/learning-transport';
import { isVariationalKind } from '@/lib/learning-variational';
import { isOptimizationKind } from '@/lib/learning-optimization';
import { isConvexKind } from '@/lib/learning-convex';
import { isSymmetryKind } from '@/lib/learning-symmetry';
import { isGeometryKind } from '@/lib/learning-geometry';
import { isHarmonicKind } from '@/lib/learning-harmonic';
import { isApproximationKind } from '@/lib/learning-approximation';
import { isFunctionalKind } from '@/lib/learning-functional';
import { isCodingKind } from '@/lib/learning-coding';
import { isGraphicalKind } from '@/lib/learning-graphical';
import { isHighDimensionalKind } from '@/lib/learning-high-dimensional';
import { isInformationKind } from '@/lib/learning-information';
import { isBayesKind } from '@/lib/learning-bayes';
import { isStatisticsKind } from '@/lib/learning-statistics';

import { isMeasureKind } from '@/lib/learning-measure';

import { isProbabilityKind } from '@/lib/learning-probability';

import { isAbstractAlgebraKind } from '@/lib/learning-abstract-algebra';
import { isTensorKind } from '@/lib/learning-tensors';
import { isComplexKind } from '@/lib/learning-complex';
import { isAnalysisKind } from '@/lib/learning-analysis';
import { isMatrixStructureKind } from '@/lib/learning-matrix-structures';
import { isDiscreteKind } from '@/lib/learning-discrete';
import Link from 'next/link';
import PageHeader from '@/components/layout/PageHeader';
import { Button } from '@/components/ui/button';
import { ArrowLeft, ArrowRight, BookOpen } from 'lucide-react';
import { useLanguage } from '@/components/language-provider';
import { bookPath, interactiveBook, learningUnits, type LearningUnit } from '@/data/interactive-book';
import { domainUnits, learningLocation, unitById } from '@/data/learning-paths';
import BookArt from './book-art';
import dynamic from 'next/dynamic';
import { isFirstStepId } from '@/lib/learning-first-steps';
import ManuscriptScenes from './manuscript-scenes';
import DomainVisualExample from './domain-visual-example';
import ShearScene from './shear-scene';
import { FirstReadingComparison } from './first-reading-comparison';
import { SceneEntry } from './campus-robot/scene-entry';
import { ReadingTrails } from './reading-trails';
import CurriculumMap from './curriculum-map';
import InteractiveLab from './interactive-lab';
import AlgebraLab from './algebra-lab';
import LogicLab from './logic-lab';
import { isLogicKind } from '@/lib/learning-logic';
import FoundationsLab from './foundations-lab';
import { isElementaryKind } from '@/lib/learning-elementary';
import { isFoundationKind } from '@/lib/learning-foundations';
import CalculusLab from './calculus-lab';
import { isCalculusKind } from './calculus-model';
import { isAlgebraKind } from './algebra-model';
import LearningQuiz from './learning-quiz';
import ConceptWalkthrough from './concept-walkthrough';
import { CountingPicture, RankPicture } from './math-object-lessons';
import { ChapterHeader, LabReadingOpening } from './chapter-opening';
import type { LabReading } from '@/data/chapter-lab-readings';
import ReaderProse from './reader-prose';
import ChapterGraphMotion from './chapter-graph-motion';
import LessonContents from './lesson-contents';
import LessonSwitcher from './lesson-switcher';
import { LearningText } from './learning-math';
import { ReadingPrediction } from './reading-prediction';
import { PilotInvestigation } from './pilot-investigations';
import type { WorkedCase } from '@/data/learning-worked-cases';
import type { LearningContent } from '@/lib/learning-content';

const LearningFirstSteps = dynamic(() => import('./learning-first-steps'));

export function InteractiveBookEntry() {
  const { language } = useLanguage(); const ko = language === 'ko';
  return <Link href={bookPath} className="ai-book-entry"><div><span className="ai-eyebrow">NEW · INTERACTIVE BOOK</span><h2 className="break-keep">{interactiveBook.title[language]}</h2><p>{ko ? `${learningUnits.length}개 단원 · 읽고, 조작하고, 설명해보세요.` : `${learningUnits.length} units to explore · Read, experiment and explain.`}</p></div><span className="ai-entry-action">{ko ? '교재 열기' : 'Open book'} <ArrowRight size={18} aria-hidden="true" /></span></Link>;
}
export function InteractiveBookLibrary() {
  const {language}=useLanguage();
  return <div className="ai-book" lang={language}>
    <PageHeader title="Interactive Book" subtitle={language==='ko'?'시각화와 실험으로 개념을 탐구하는 교재':'Explore concepts through visualizations and experiments'} breadcrumbs={[{label:'Book',href:'/book/'},{label:'Interactive Book'}]} />
    <section className="py-16 md:py-20"><div className="container ai-book-wrap"><InteractiveBookEntry /><SceneEntry language={language} /></div></section>
  </div>;
}
export function InteractiveBookOverview() {
  const { language } = useLanguage(); const ko = language === 'ko';
  return <div className="ai-book ai-book-overview" lang={language}>
    <PageHeader title={interactiveBook.title[language]} subtitle={interactiveBook.description[language]} breadcrumbs={[{ label: 'Book', href: '/book/' }, { label: 'Interactive Book', href: '/book/interactive/' }, { label: interactiveBook.title[language] }]} />
    <div className="container ai-book-wrap">
      <header className="ai-book-hero">
        <div><h2>{ko ? '젖은 운동장을 보면 비가 왔다고 할 수 있을까요?' : 'Does a wet playing field mean it rained?'}</h2>
          <p className="ai-hero-note">{ko ? '첫 단원에서는 이 질문으로 수학의 ‘조건’을 익힙니다. 이미 공부하고 싶은 주제가 있다면 아래 과정 트리에서 바로 고르세요.' : 'Start with this question to learn what a mathematical condition means. If you have a topic in mind, choose it in the course tree below.'}</p>
          <div className="ai-book-hero-actions"><Button asChild size="lg"><Link href={`${bookPath}${learningUnits[0].id}/`}>{ko ? '첫 단원 읽기' : 'Read the first unit'}<ArrowRight size={17} aria-hidden="true" /></Link></Button><a href="#course-contents">{ko ? '과정 목차 보기' : 'View course contents'}</a></div>
        </div>
        <div className="ai-hero-art"><BookArt kind={learningUnits[0].id}/></div>
      </header>
      <SceneEntry language={language} />
      <ReadingTrails language={language} />
      <CurriculumMap/>
    </div>
  </div>;
}
export function InteractiveBookReader({ unit, html, workedCase, labReading }: { unit: LearningUnit; html: LearningContent; workedCase?: WorkedCase; labReading?: LabReading }) {
  const { language } = useLanguage(); const ko = language === 'ko'; const index = learningUnits.findIndex(item => item.id === unit.id);
  const story = html.story?.[language];
  const location = learningLocation(unit.id);
  const primerId = location ? domainUnits(location.domain.id)[0] : undefined;
  const primer = primerId && primerId !== unit.id ? unitById.get(primerId) : undefined;
  const experiment = <section className="ai-experiment-column" aria-label={ko ? '인터랙티브 실험' : 'Interactive experiment'}>{unit.id === researchRecordsId ? <ResearchRecordsLab key={unit.id}/> : unit.id === evidenceRolesId ? <EvidenceRolesLab key={unit.id}/> : unit.id === dimensionConvergenceId ? <DimensionConvergenceLab key={unit.id}/> : unit.id === availabilityLeakageId ? <AvailabilityLeakageLab key={unit.id}/> : unit.id === pairedSignTestId ? <PairedSignTestLab key={unit.id}/> : unit.id === randomizedControlsId ? <RandomizedControlsLab key={unit.id}/> : unit.id === baselineBudgetsId ? <BaselineBudgetsLab key={unit.id}/> : unit.id === aggregationProofId ? <AggregationProofLab key={unit.id}/> : unit.id === contributionEvidenceId ? <ContributionEvidenceLab key={unit.id}/> : unit.id === researchHypothesesId ? <ResearchHypothesesLab key={unit.id}/> : unit.id === modelDiscrepancyId ? <ModelDiscrepancyLab key={unit.id}/> : unit.id === dynamicsResidualsId ? <DynamicsResidualsLab key={unit.id}/> : unit.id === uncertaintyPropagationId ? <UncertaintyPropagationLab key={unit.id}/> : unit.id === optimalSensorAllocationId ? <OptimalSensorAllocationLab key={unit.id}/> : unit.id === kalmanAssimilationId ? <KalmanAssimilationLab key={unit.id}/> : unit.id === discreteAdjointId ? <DiscreteAdjointLab key={unit.id}/> : unit.id === gaussianBayesianId ? <GaussianBayesianLab key={unit.id}/> : unit.id === tikhonovNoiseGainId ? <TikhonovNoiseGainLab key={unit.id}/> : unit.id === sensorIdentifiabilityId ? <SensorIdentifiabilityLab key={unit.id}/> : unit.id === illPosednessId ? <IllPosednessLab key={unit.id}/> : unit.id === coolingInverseId ? <CoolingInverseLab key={unit.id}/> : unit.id === physicalValidationId ? <PhysicalValidationLab key={unit.id}/> : unit.id === energyMeasurementId ? <EnergyMeasurementLab key={unit.id}/> : unit.id === landauerErasureId ? <LandauerErasureLab key={unit.id}/> : unit.id === taskEnergyId ? <TaskEnergyLab key={unit.id}/> : unit.id === memoryRooflineId ? <MemoryRooflineLab key={unit.id}/> : unit.id === photodiodeNoiseId ? <PhotodiodeNoiseLab key={unit.id}/> : unit.id === photonicInterferometerId ? <PhotonicInterferometerLab key={unit.id}/> : unit.id === photodiodeBandwidthId ? <PhotodiodeBandwidthLab key={unit.id}/> : unit.id === electronicBandsId ? <ElectronicBandsLab key={unit.id}/> : unit.id === phononDispersionId ? <PhononDispersionLab key={unit.id}/> : unit.id === weakFieldClockId ? <WeakFieldClockLab key={unit.id}/> : unit.id === rindlerObservablesId ? <RindlerObservablesLab key={unit.id}/> : unit.id === schwarzschildRedshiftId ? <SchwarzschildRedshiftLab key={unit.id}/> : unit.id === einsteinFluidCurvatureId ? <EinsteinFluidCurvatureLab key={unit.id}/> : unit.id === greatCircleGeodesicId ? <GreatCircleGeodesicLab key={unit.id}/> : unit.id === rotationalCurvatureId ? <RotationalCurvatureLab key={unit.id}/> : unit.id === fourMomentumId ? <FourMomentumLab key={unit.id}/> : unit.id === causalRelayId ? <CausalRelayLab key={unit.id}/> : unit.id === minkowskiPathId ? <MinkowskiPathLab key={unit.id}/> : unit.id === lorentzBoostId ? <LorentzBoostLab key={unit.id}/> : unit.id === slowFastMemoryId ? <SlowFastMemoryLab key={unit.id}/> : unit.id === heavyModeMatchingId ? <HeavyModeMatchingLab key={unit.id}/> : unit.id === isingDecimationId ? <IsingDecimationLab key={unit.id}/> : unit.id === isingCriticalityId ? <IsingCriticalityLab key={unit.id}/> : unit.id === legendreResponseUnitId ? <LegendreResponseLab key={unit.id}/> : unit.id === scalarGibbsUnitId ? <ScalarGibbsLab key={unit.id}/> : isBlockOrderTeachingId(unit.id) ? <BlockOrderReaderLab key={unit.id}/> : isThermalFieldTeachingId(unit.id) ? <ThermalFieldReaderLab key={unit.id}/> : isRealTimePhaseTeachingId(unit.id) ? <RealTimePhaseReaderLab key={unit.id}/> : isSaddleFluctuationTeachingId(unit.id) ? <SaddleFluctuationReaderLab key={unit.id}/> : isEuclideanKernelTeachingId(unit.id) ? <EuclideanKernelReaderLab key={unit.id}/> : isBrownianBridgeTeachingId(unit.id) ? <BrownianBridgeReaderLab key={unit.id}/> : isSpatialSpectrumTeachingId(unit.id) ? <SpatialSpectrumReaderLab key={unit.id}/> : isNongaussianFieldTeachingId(unit.id) ? <NongaussianFieldReaderLab key={unit.id}/> : isGaussianFieldTeachingId(unit.id) ? <GaussianFieldReaderLab key={unit.id}/> : isDuffingSecularTeachingId(unit.id) ? <DuffingSecularReaderLab key={unit.id}/> : isBoundaryLayerTeachingId(unit.id) ? <BoundaryLayerReaderLab key={unit.id}/> : isQuarticAsymptoticTeachingId(unit.id) ? <QuarticAsymptoticReaderLab key={unit.id}/> : isRegularPerturbationTeachingId(unit.id) ? <RegularPerturbationReaderLab key={unit.id}/> : isGraphGaussTeachingId(unit.id) ? <GraphGaussReaderLab key={unit.id}/> : isGaugeOrbitTeachingId(unit.id) ? <GaugeOrbitReaderLab key={unit.id}/> : isGraphGaugeTeachingId(unit.id) ? <GraphGaugeReaderLab key={unit.id}/> : isFieldModesTeachingId(unit.id) ? <FieldModesReaderLab key={unit.id}/> : isFieldBalanceTeachingId(unit.id) ? <FieldBalanceReaderLab key={unit.id}/> : isScalarFieldTeachingId(unit.id) ? <ScalarFieldReaderLab key={unit.id}/> : isInformationTeachingId(unit.id) ? <InformationReaderLab key={unit.id} kind={unit.id}/> : isQubitTeachingId(unit.id) ? <QubitReaderLab key={unit.id} kind={unit.id}/> : isManyBodyTeachingId(unit.id) ? <ManyBodyReaderLab key={unit.id} kind={unit.id}/> : isReversalKind(unit.id) ? <CycleReversalLab key={unit.id} kind={unit.id}/> : isQuantumVariationalKind(unit.id) ? <QuantumVariationalLab key={unit.id} kind={unit.id}/> : isEntanglementKind(unit.id) ? <TensorEntanglementLab key={unit.id} kind={unit.id}/> : isUncertaintyKind(unit.id) ? <UncertaintyLab key={unit.id} kind={unit.id}/> : isDensityKind(unit.id) ? <DensityLab key={unit.id} kind={unit.id}/> : isSpinKind(unit.id) ? <SpinLab key={unit.id} kind={unit.id}/> : isUnitaryKind(unit.id) ? <UnitaryLab key={unit.id} kind={unit.id}/> : isObservableKind(unit.id) ? <ObservableLab key={unit.id} kind={unit.id}/> : isHilbertKind(unit.id) ? <HilbertLab key={unit.id} kind={unit.id}/> : isCoarseKind(unit.id) ? <CoarseLab key={unit.id} kind={unit.id}/> : isSynchronizationKind(unit.id) ? <SynchronizationLab key={unit.id} kind={unit.id}/> : isThermalKind(unit.id) ? <ThermalLab key={unit.id} kind={unit.id}/> : isEntropyKind(unit.id) ? <EntropyProductionLab key={unit.id} kind={unit.id}/> : isLrKind(unit.id) ? <LinearResponseLab key={unit.id} kind={unit.id}/> : isFdtKind(unit.id) ? <FluctuationDissipationLab key={unit.id} kind={unit.id}/> : isCurrentKind(unit.id) ? <ProbabilityCurrentLab key={unit.id} kind={unit.id}/> : isFokkerKind(unit.id) ? <FokkerPlanckLab key={unit.id} kind={unit.id}/> : isMasterKind(unit.id) ? <MasterEquationLab key={unit.id} kind={unit.id}/> : isFiniteSizeKind(unit.id) ? <FiniteSizeLab key={unit.id} kind={unit.id}/> : isDetailedBalanceKind(unit.id) ? <DetailedBalanceLab key={unit.id} kind={unit.id}/> : isCorrelationKind(unit.id) ? <CorrelationsLab key={unit.id} kind={unit.id}/> : isPhaseKind(unit.id) ? <PhaseTransitionsLab key={unit.id} kind={unit.id}/> : isBoltzmannGibbsKind(unit.id) ? <BoltzmannGibbsLab key={unit.id} kind={unit.id}/> : isPartitionKind(unit.id) ? <PartitionLab key={unit.id} kind={unit.id}/> : isEnsembleKind(unit.id) ? <EnsembleLab key={unit.id} kind={unit.id}/> : isMicroMacroKind(unit.id) ? <MicroMacroLab key={unit.id} kind={unit.id}/> : isFreeEnergyKind(unit.id) ? <FreeEnergyLab key={unit.id} kind={unit.id}/> : isThermodynamicLawKind(unit.id) ? <ThermodynamicLawsLab key={unit.id} kind={unit.id}/> : isTemperatureHeatWorkKind(unit.id) ? <TemperatureHeatWorkLab key={unit.id} kind={unit.id}/> : isLogicKind(unit.id) ? <LogicLab key={unit.id} kind={unit.id}/> : (isElementaryKind(unit.id)||isDiscreteKind(unit.id)||isMatrixStructureKind(unit.id)||isAnalysisKind(unit.id)||isComplexKind(unit.id)||((((((isContinuumKind(unit.id)||isElectromagnetismKind(unit.id))||isWavesKind(unit.id))||isAnalyticalMechanicsKind(unit.id))||isClassicalMechanicsKind(unit.id))||isPhysicalModelingKind(unit.id))||isPrivacyKind(unit.id)||isGameKind(unit.id)||isCombinatorialKind(unit.id))||isControlKind(unit.id)||isCausalKind(unit.id)||isTheoryKind(unit.id)||isAlgorithmKind(unit.id)||isScientificKind(unit.id)||isStochasticKind(unit.id)||isDifferentialKind(unit.id)||isNumericalKind(unit.id)||isTransportKind(unit.id)||isVariationalKind(unit.id)||isOptimizationKind(unit.id)||isConvexKind(unit.id)||isSymmetryKind(unit.id)||isGeometryKind(unit.id)||isHarmonicKind(unit.id)||isApproximationKind(unit.id)||isFunctionalKind(unit.id)||isCodingKind(unit.id)||isGraphicalKind(unit.id)||isHighDimensionalKind(unit.id)||isInformationKind(unit.id)||isBayesKind(unit.id)||isStatisticsKind(unit.id)||isMeasureKind(unit.id)||isProbabilityKind(unit.id)||isAbstractAlgebraKind(unit.id)||isTensorKind(unit.id)) ? <FoundationsLab key={unit.id} kind={unit.id}/> : isFoundationKind(unit.id) ? <FoundationsLab key={unit.id} kind={unit.id} /> : isCalculusKind(unit.id) ? <CalculusLab key={unit.id} kind={unit.id} /> : isAlgebraKind(unit.id) ? <AlgebraLab key={unit.id} kind={unit.id} /> : <InteractiveLab key={unit.id} kind={unit.id} />}</section>;
  return <div className={`ai-book ai-reader ai-accent-${unit.accent}`} lang={language}>
    <ChapterHeader unit={unit} language={language} domain={location?.domain.title[language]} preview={html.preview?.[language]} primer={primer} workedCase={workedCase} readingPath={story?.readingPath} />
    <div className="container ai-book-wrap ai-reader-layout">
      <div className="ai-reader-navigation" key={unit.id}>
        <LessonSwitcher unitId={unit.id} language={language} />
        <LessonContents outline={html.outline[language]} ko={ko} readingPath={story?.readingPath} openingLab={Boolean(labReading)} />
      </div>
      <div className="ai-reader-body">
        <div id="lesson-opening" className="ai-chapter-opening" data-opening-unit={unit.id}>
          {story?.scene && html.readingCase
            ? <FirstReadingComparison key={unit.id} scene={story.scene} example={html.readingCase[language]} quantity={html.readingCase.en.output} ko={ko} />
            : <PilotInvestigation unit={unit.id} language={language} />}
          {story && <section className="ai-opening-story">
            {story.setup && <p><LearningText text={story.setup} /></p>}
            <h2><LearningText text={story.question} /></h2>
            {story.exampleTitle && <p>{ko ? '실험 조건 · ' : 'Experiment · '}<LearningText text={story.exampleTitle} /></p>}
            {story.options && <ul className="ai-opening-options">{story.options.map((option,i)=><li key={i}><LearningText text={option} /></li>)}</ul>}
            <details><summary>{story.readingPath ? (ko ? '풀이와 내 생각 비교하기' : 'Compare your reasoning with the solution') : (ko ? '생각해 본 뒤 답 보기' : 'Check your reasoning')}</summary><p><LearningText text={story.answer} /></p></details>
          </section>}
          {story?.application && <details className="ai-reading-solution ai-first-application"><summary>{ko ? 'AI에서 어디에 쓸까요?' : 'Where does this show up in AI?'}</summary><p>{story.application}</p></details>}
          {unit.id === 'counting-permutations' && <CountingPicture language={language} />}
          {unit.id === 'vector-spaces-rank' && <RankPicture language={language} />}
          {labReading && <LabReadingOpening reading={labReading} language={language}>{experiment}<ConceptWalkthrough key={unit.id} kind={unit.id} /></LabReadingOpening>}
          {isFirstStepId(unit.id) && <LearningFirstSteps key={unit.id} kind={unit.id} language={language} />}
          {unit.id === 'linear-transforms' && <ShearScene language={language}/>}
          {!labReading && <div className="ai-chapter-concept">
            <ConceptWalkthrough key={unit.id} kind={unit.id} />
          </div>}
        </div>
        <div className="ai-reader-options">
          <details className="ai-reader-menu">
            <summary>{ko ? '읽기 설정과 선수 지식' : 'Reading settings and prerequisites'}</summary>
            <ChapterGraphMotion ko={ko} unit={unit.id} />
            {unit.prerequisites[language] && <div className="ai-prerequisite">
              <p>{ko ? '먼저 알아두면 좋은 내용' : 'Useful background'}</p>
              <p>{unit.prerequisites[language]}</p>
              <div className="ai-prerequisite-links">{unit.prerequisiteIds.map(id => {
                const prior = learningUnits.find(item => item.id === id)!;
                return <Link key={id} href={`${bookPath}${id}/`}>{prior.title[language]}</Link>;
              })}</div>
            </div>}
          </details>
        </div>
        <details className="ai-domain-review"><summary>{ko ? '영역 공통 기초 예제 복습' : 'Review the shared domain warm-up'}</summary>
          <DomainVisualExample key={unit.id} unitId={unit.id} language={language}/>
        </details>
        <div className="ai-reader-flow">
          <article className="ai-theory" id="theory" aria-label={ko ? '단원 이론' : 'Unit theory'}>
            <div className="ai-manuscript-header">
              <h2 className="ai-manuscript-heading"><BookOpen size={22} aria-hidden="true" />{ko ? '본문 읽기' : 'Read the chapter'}</h2>
              {!labReading && <a href="#experiment">{ko ? '실험으로 이동' : 'Jump to the experiment'}</a>}
            </div>
            {html.readingCase && <ReadingPrediction key={unit.id} example={html.readingCase[language]} ko={ko} />}
            <ReaderProse key={`prose-${unit.id}-${language}`} unit={unit.id} html={html[language]} language={language} workedCase={workedCase} />
            <ManuscriptScenes key={`scenes-${unit.id}-${language}`} language={language}/>
          </article>
          {!labReading && experiment}
          <LearningQuiz key={unit.id} unit={unit} />
        </div>
        <details className="ai-unit-selector"><summary>{ko ? '과정 트리에서 다른 단원 찾기' : 'Find another lesson in the course tree'}</summary><CurriculumMap currentUnitId={unit.id} compact /></details>
        <nav className="ai-reader-bottom" aria-label={ko ? '이전 다음 단원' : 'Previous and next units'}>
          <Link href={index > 0 ? bookPath + learningUnits[index - 1].id + '/' : bookPath}>
            <ArrowLeft size={17} aria-hidden="true" /><span>
              {index > 0 && <small>{ko ? '이전 단원' : 'Previous lesson'}</small>}
              {index > 0 ? learningUnits[index - 1].title[language] : (ko ? '교재 목차' : 'Book contents')}
            </span>
          </Link>
          <Link href={index < learningUnits.length - 1 ? bookPath + learningUnits[index + 1].id + '/' : bookPath}>
            <span>
              {index < learningUnits.length - 1 && <small>{ko ? '다음 단원' : 'Next lesson'}</small>}
              {index < learningUnits.length - 1 ? learningUnits[index + 1].title[language] : (ko ? '다른 단원 둘러보기' : 'Explore the other units')}
            </span><ArrowRight size={17} aria-hidden="true" />
          </Link>
        </nav>
      </div>
    </div>
  </div>;
}
