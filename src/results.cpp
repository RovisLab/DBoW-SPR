// Copyright (c) 2026 Nakshbandi Mohammad-maher. Released under the MIT License.
#include "results.h"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>

using namespace std;

double computeTimeComplexity(int vocabSize, int k) {
    if (vocabSize <= 1 || k <= 1) return 1.0;
    return log((double)vocabSize) / log((double)k);
}

void writeConfig(const string& filename, const Config& cfg, int numSequences) {
    auto b = [](bool v) { return v ? "true" : "false"; };
    auto list = [](const vector<double>& v) {
        ostringstream s;
        for (size_t i = 0; i < v.size(); ++i) s << (i ? ", " : "") << v[i];
        return s.str();
    };
    ofstream out(filename);
    out << "{\n"
        << "  \"alpha\": " << cfg.alpha << ",\n"
        << "  \"beta\": " << cfg.beta << ",\n"
        << "  \"gamma\": " << cfg.gamma << ",\n"
        << "  \"minGrowth\": " << cfg.minGrowth << ",\n"
        << "  \"maxGrowth\": " << cfg.maxGrowth << ",\n"
        << "  \"lambda\": " << cfg.lambda << ",\n"
        << "  \"frozenThreshold\": " << cfg.frozenThreshold << ",\n"
        << "  \"enableGrowth\": " << b(cfg.enableGrowth) << ",\n"
        << "  \"enableRehearsal\": " << b(cfg.enableRehearsal) << ",\n"
        << "  \"enableStabilityPreservation\": " << b(cfg.enableStabilityPreservation) << ",\n"
        << "  \"enableIncremental\": " << b(cfg.enableIncremental) << ",\n"
        << "  \"staticVocab\": \"" << cfg.staticVocabPath << "\",\n"
        << "  \"orbFeatures\": " << cfg.orbFeatures << ",\n"
        << "  \"vocabK\": " << cfg.vocabK << ",\n"
        << "  \"vocabL\": " << cfg.vocabL << ",\n"
        << "  \"treeK\": " << cfg.treeK << ",\n"
        << "  \"treeL\": " << cfg.treeL << ",\n"
        << "  \"stableBufferSize\": " << cfg.stableBufferSize << ",\n"
        << "  \"plasticBufferSize\": " << cfg.plasticBufferSize << ",\n"
        << "  \"queryTopK\": " << cfg.queryTopK << ",\n"
        << "  \"temporalWindow\": " << cfg.temporalWindow << ",\n"
        << "  \"scoreThreshold\": " << cfg.scoreThreshold << ",\n"
        << "  \"gtDistThreshold\": " << cfg.gtDistThreshold << ",\n"
        << "  \"numSequences\": " << numSequences << ",\n"
        << "  \"gtDistPerSeq\": [" << list(cfg.gtDistPerSeq) << "],\n"
        << "  \"scorePerSeq\": [" << list(cfg.scorePerSeq) << "],\n"
        << "  \"seed\": " << cfg.seed << "\n"
        << "}\n";
}

void exportContinualMetrics(const string& filename, const vector<StepMetrics>& metrics,
                            const vector<int>& totalGTLoops, const vector<int>& gtQueryCount) {
    int T = (int)metrics.size();
    if (T < 2) return;

    vector<vector<double>> P(T, vector<double>(T, 0.0));
    for (int i = 0; i < T; i++) {
        const auto& m = metrics[i];
        for (int j = 0; j < T; j++) {
            if (m.recallAfterPerDomain.count(j)) {
                P[i][j] = m.recallAfterPerDomain.at(j);
            } else if (m.verifiedLoopsPerDomain.count(j)) {
                int gt = (j < (int)gtQueryCount.size()) ? gtQueryCount[j] : 0;
                P[i][j] = gt > 0 ? (double)m.verifiedLoopsPerDomain.at(j) / gt : 0.0;
            }
        }
    }

    double AP = 0.0, BWT = 0.0, FWT = 0.0;
    for (int j = 0; j < T; j++) AP += P[T - 1][j];
    AP /= T;
    for (int j = 0; j < T - 1; j++) BWT += P[T - 1][j] - P[j][j];
    BWT /= (T - 1);
    for (int j = 1; j < T; j++) FWT += P[j - 1][j];
    FWT /= (T - 1);

    ofstream out(filename);
    out << "=== Continual Learning Evaluation ===\n\n";
    out << "Evaluation Matrix P[i][j] (Recall = verified_loops / GT_queries):\n";
    out << "Rows = model trained after step i, Cols = evaluated on seq j\n\n";
    out << "Step\\Seq";
    for (int j = 0; j < T; j++) out << "\tseq" << j;
    out << "\n";
    for (int i = 0; i < T; i++) {
        out << "step" << i;
        for (int j = 0; j < T; j++) out << "\t" << fixed << setprecision(4) << P[i][j];
        out << "\n";
    }

    out << "\n=== Continual Learning Metrics ===\n";
    out << "AP  = " << AP << "\n";
    out << "BWT = " << BWT << "\n";
    out << "FWT = " << FWT << "\n";

    out << "\n=== CSV ===\n";
    out << "Method,AP,BWT,FWT\n";
    out << "DBoW+SPR," << AP << "," << BWT << "," << FWT << "\n";

    out << "\n=== Per-Sequence Recall (last row of P) ===\n";
    out << "Seq,Recall,Verified,GT_Queries,GT_Pairs\n";
    const auto& last = metrics.back();
    for (int j = 0; j < T; j++) {
        int verified = last.verifiedLoopsPerDomain.count(j) ? last.verifiedLoopsPerDomain.at(j) : 0;
        int gtQ = (j < (int)gtQueryCount.size()) ? gtQueryCount[j] : 0;
        int gtP = (j < (int)totalGTLoops.size()) ? totalGTLoops[j] : 0;
        out << "seq" << j << "," << P[T - 1][j] << "," << verified << "," << gtQ << "," << gtP << "\n";
    }

    out << "\n=== BWT Breakdown (P[T-1][j] - P[j][j]) ===\n";
    out << "Seq,P_final,P_diag,Delta\n";
    for (int j = 0; j < T - 1; j++)
        out << "seq" << j << "," << P[T - 1][j] << "," << P[j][j] << "," << (P[T - 1][j] - P[j][j]) << "\n";

    out << "\n=== FWT Breakdown (P[j-1][j]) ===\n";
    out << "Seq,Recall_before_training\n";
    for (int j = 1; j < T; j++) out << "seq" << j << "," << P[j - 1][j] << "\n";

    cerr << fixed << setprecision(4) << "AP = " << AP << ", BWT = " << BWT << ", FWT = " << FWT << "\n";
}

void exportVerifiedDetectionsTable(const string& filename, const vector<StepMetrics>& metrics,
                                   int numSequences) {
    ofstream out(filename);
    out << "Method";
    for (int d = 0; d < numSequences; d++)
        out << ",Seq" << d << "_verified,Seq" << d << "_candidates,Seq" << d << "_gt";
    out << ",Total_verified,Precision (%),Recall (%)\n";
    if (metrics.empty()) return;

    const auto& last = metrics.back();
    int total = 0, totalCandidates = 0, totalGT = 0;
    out << "DBoW+SPR";
    for (int d = 0; d < numSequences; d++) {
        int verified = last.verifiedLoopsPerDomain.count(d) ? last.verifiedLoopsPerDomain.at(d) : 0;
        int candidates = last.totalCandidatesPerDomain.count(d) ? last.totalCandidatesPerDomain.at(d) : 0;
        int gtLoops = last.totalGTLoopsPerDomain.count(d) ? last.totalGTLoopsPerDomain.at(d) : 0;
        out << "," << verified << "," << candidates << "," << gtLoops;
        total += verified;
        totalCandidates += candidates;
        totalGT += gtLoops;
    }
    double precision = totalCandidates > 0 ? (double)total * 100.0 / totalCandidates : 0.0;
    double recall = totalGT > 0 ? (double)total * 100.0 / totalGT : 0.0;
    out << "," << total << "," << fixed << setprecision(1) << precision << "," << recall << "\n";
}

void exportResourceMetricsTable(const string& filename, const vector<StepMetrics>& metrics) {
    ofstream out(filename);
    out << "Method,Base Vocab,Final Vocab,Growth Ratio,Avg Runtime (ms),Peak Memory (MB)\n";
    if (metrics.empty()) return;

    int baseVocab = metrics[0].vocabSize;
    int finalVocab = metrics.back().vocabSize;
    double growthRatio = baseVocab > 0 ? (double)finalVocab / baseVocab : 1.0;

    double totalRuntime = 0.0;
    int count = 0;
    size_t peakMemory = 0;
    for (const auto& m : metrics) {
        for (const auto& [d, t] : m.avgQueryTimePerDomain) {
            totalRuntime += t;
            count++;
        }
        peakMemory = max(peakMemory, m.memoryUsageBytes);
    }
    double avgRuntime = count > 0 ? totalRuntime / count : 0.0;

    out << "DBoW+SPR," << baseVocab << "," << finalVocab << "," << fixed << setprecision(2) << growthRatio
        << "," << setprecision(3) << avgRuntime << "," << setprecision(1) << peakMemory / (1024.0 * 1024.0)
        << "\n";
}

void exportMetricsToCSV(const string& filename, const vector<StepMetrics>& metrics) {
    ofstream out(filename);
    out << "step,domain_name,vocab_size,kl_divergence,hellinger_distance,growth_ratio,effective_growth,"
        << "stable_exemplars,plastic_exemplars,k,L,frozen_nodes,plastic_nodes,pruning_events,"
        << "update_time_ms,memory_bytes,forward_transfer,time_complexity,space_growth_rate";

    int maxDomain = 0;
    for (const auto& m : metrics)
        for (const auto& p : m.verifiedLoopsPerDomain) maxDomain = max(maxDomain, p.first);
    if (!metrics.empty()) {
        for (int d = 0; d <= maxDomain; ++d)
            out << ",verified_seq" << d << ",total_candidates_seq" << d << ",total_gt_seq" << d
                << ",acc_before_seq" << d << ",acc_after_seq" << d << ",recall_before_seq" << d
                << ",recall_after_seq" << d << ",forgetting_seq" << d << ",avg_query_ms_seq" << d;
    }
    out << "\n";

    auto get = [](const auto& m, int d, auto fallback) { return m.count(d) ? m.at(d) : fallback; };
    for (const auto& m : metrics) {
        out << m.step << "," << m.domainName << "," << m.vocabSize << "," << m.klDivergence << ","
            << m.hellingerDistance << "," << m.growthRatio << "," << m.effectiveGrowth << ","
            << m.stableExemplarCount << "," << m.plasticExemplarCount << "," << m.k << "," << m.L << ","
            << m.frozenNodes << "," << m.plasticNodes << "," << m.pruningEvents << "," << m.updateTimeMs
            << "," << m.memoryUsageBytes << "," << m.forwardTransfer << "," << m.timeComplexityPerQuery << ","
            << m.spaceComplexityGrowth;

        int rowMax = 0;
        for (const auto& p : m.verifiedLoopsPerDomain) rowMax = max(rowMax, p.first);
        for (int d = 0; d <= rowMax; ++d) {
            out << "," << get(m.verifiedLoopsPerDomain, d, 0) << "," << get(m.totalCandidatesPerDomain, d, 0)
                << "," << get(m.totalGTLoopsPerDomain, d, 0) << "," << get(m.accuracyBeforePerDomain, d, 0.0)
                << "," << get(m.accuracyAfterPerDomain, d, 0.0) << "," << get(m.recallBeforePerDomain, d, 0.0)
                << "," << get(m.recallAfterPerDomain, d, 0.0) << "," << get(m.forgettingPerDomain, d, 0.0)
                << "," << get(m.avgQueryTimePerDomain, d, 0.0);
        }
        out << "\n";
    }
}

void writeSummary(const string& filename, const Config& cfg, const vector<StepMetrics>& metrics,
                  int numSequences, const IncrementalVocabulary& incVoc) {
    ofstream summary(filename);
    summary << "=== Experimental Summary ===\n";
    summary << "Configuration:\n";
    summary << "  Alpha: " << cfg.alpha << "\n";
    summary << "  Beta: " << cfg.beta << "\n";
    summary << "  Gamma: " << cfg.gamma << "\n";
    summary << "  Lambda (penalty): " << cfg.lambda << "\n";
    summary << "  Growth enabled: " << (cfg.enableGrowth ? "yes" : "no") << "\n";
    summary << "  Rehearsal enabled: " << (cfg.enableRehearsal ? "yes" : "no") << "\n";
    summary << "  Stability preservation enabled: " << (cfg.enableStabilityPreservation ? "yes" : "no") << "\n";
    summary << "  Incremental mode: " << (cfg.enableIncremental ? "yes" : "no") << "\n";
    summary << "  Seed: " << cfg.seed << "\n";

    summary << "\nVocabulary Evolution:\n";
    summary << "Domain | VocabSize | GrowthRatio | KL | Hellinger\n";
    summary << "-------|-----------|-------------|----|-----------\n";
    for (const auto& m : metrics) {
        summary << m.domainName << " | " << m.vocabSize << " | " << fixed << setprecision(3) << m.growthRatio
                << " | " << m.klDivergence << " | " << m.hellingerDistance << "\n";
    }

    summary << "\nFinal Performance Table:\n";
    summary << "Domain | Before | After | Forgetting | AvgQueryMs\n";
    summary << "-------|--------|-------|------------|------------\n";
    if (!metrics.empty()) {
        const auto& last = metrics.back();
        for (int d = 0; d < numSequences; d++) {
            if (!last.verifiedLoopsPerDomain.count(d)) continue;
            double before = last.accuracyBeforePerDomain.count(d) ? last.accuracyBeforePerDomain.at(d) : 0;
            double after = last.verifiedLoopsPerDomain.at(d);
            double forgetting = last.forgettingPerDomain.count(d) ? last.forgettingPerDomain.at(d) : 0;
            double avgMs = last.avgQueryTimePerDomain.count(d) ? last.avgQueryTimePerDomain.at(d) : 0;
            summary << "seq" << d << " | " << (int)before << " | " << (int)after << " | " << forgetting << " | "
                    << avgMs << "\n";
        }
    }

    if (cfg.enableIncremental) {
        summary << "\nIncremental Statistics:\n";
        summary << "  Total insertions: " << incVoc.getTotalInsertions() << "\n";
        summary << "  Total prunings: " << incVoc.getTotalPrunings() << "\n";
        summary << "  Total update time: " << incVoc.getTotalUpdateTimeMs() << " ms\n";
        summary << "  Final frozen nodes: " << incVoc.getFrozenNodeCount() << "\n";
        summary << "  Final plastic nodes: " << incVoc.getPlasticNodeCount() << "\n";
    }
}
