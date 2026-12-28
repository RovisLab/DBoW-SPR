// Per-step metrics and the result files of a run.
// Copyright (c) 2026 Nakshbandi Mohammad-maher. Released under the MIT License.
#pragma once

#include <cstddef>
#include <map>
#include <string>
#include <vector>

#include "config.h"
#include "spr.h"

struct StepMetrics {
    int step;
    std::string domainName;
    int vocabSize;
    double klDivergence;
    double hellingerDistance;
    double growthRatio;
    double effectiveGrowth;
    std::map<int, int> verifiedLoopsPerDomain;
    std::map<int, int> totalCandidatesPerDomain;
    std::map<int, int> totalGTLoopsPerDomain;
    std::map<int, double> forgettingPerDomain;
    std::map<int, double> accuracyBeforePerDomain;
    std::map<int, double> accuracyAfterPerDomain;
    std::map<int, double> recallBeforePerDomain;
    std::map<int, double> recallAfterPerDomain;
    std::map<int, double> avgQueryTimePerDomain;
    double forwardTransfer = 0.0;
    int stableExemplarCount;
    int plasticExemplarCount;
    int k;
    int L;
    int frozenNodes = 0;
    int plasticNodes = 0;
    int pruningEvents = 0;
    long long updateTimeMs = 0;
    std::size_t memoryUsageBytes = 0;  // estimate: leaves x 128 bytes
    double timeComplexityPerQuery = 0.0;
    double spaceComplexityGrowth = 0.0;
};

double computeTimeComplexity(int vocabSize, int k);

void writeConfig(const std::string& filename, const Config& cfg, int numSequences);

// P[i][j] = recall on sequence j after learning step i (verified / GT queries); AP, BWT, FWT.
void exportContinualMetrics(const std::string& filename, const std::vector<StepMetrics>& metrics,
                            const std::vector<int>& totalGTLoops, const std::vector<int>& gtQueryCount);
void exportVerifiedDetectionsTable(const std::string& filename, const std::vector<StepMetrics>& metrics,
                                   int numSequences);
void exportResourceMetricsTable(const std::string& filename, const std::vector<StepMetrics>& metrics);
void exportMetricsToCSV(const std::string& filename, const std::vector<StepMetrics>& metrics);
void writeSummary(const std::string& filename, const Config& cfg, const std::vector<StepMetrics>& metrics,
                  int numSequences, const IncrementalVocabulary& incVoc);
