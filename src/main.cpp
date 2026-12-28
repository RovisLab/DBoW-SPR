// DBoW+SPR: continual bag-of-words loop-closure detection with
// Stability-Preserved Replay. Runs the sequential protocol over N sequences.
// Copyright (c) 2026 Nakshbandi Mohammad-maher. Released under the MIT License.

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <random>
#include <sstream>
#include <string>
#include <vector>

#include "DBoW3.h"
#include "config.h"
#include "dataset.h"
#include "evaluation.h"
#include "results.h"
#include "spr.h"

using namespace std;
using namespace DBoW3;

void printUsage(const char* prog) {
    cerr << "Usage:\n"
         << "  " << prog << " <seq0_images> <seq1_images> <seq2_images> <seq3_images>\n"
         << "      <seq0_poses> <seq1_poses> <seq2_poses> <seq3_poses> <out_folder> [options]\n"
         << "  " << prog << " --manifest <manifest.tsv> <out_folder> [options]\n\n"
         << "Manifest rows (tab-separated, '#' starts a comment):\n"
         << "  step  dataset  seq_index  gt_dist  score_thr  images  poses  [pose_format]\n\n"
         << "Options:\n"
         << "  --gt_dist <m>          ground-truth distance threshold (default 10)\n"
         << "  --score_thr <s>        detection score threshold (default 0.57)\n"
         << "  --frozen_thr <r>       stable-support ratio that freezes a tree node (default 0.7)\n"
         << "  --seed <int>           random seed (default 42)\n"
         << "  --pose_format <name>   kitti | tum | euroc | 4seasons (default: from file name)\n"
         << "  --no_rehearsal         ablation: no replay of past exemplars\n"
         << "  --no_stability         ablation: no node freezing, no stable oversampling\n"
         << "  --no_growth            ablation: no shift-driven growth\n"
         << "  --batch_mode           control: rebuild from all past images at every step\n"
         << "  --static_vocab <file>  control: fixed pre-trained vocabulary\n";
}

int main(int argc, char** argv) {
    Config cfg;
    string manifestPath;
    string poseFormat;
    vector<string> args;

    for (int i = 1; i < argc; ++i) {
        string arg = argv[i];
        bool hasValue = (i + 1) < argc;
        if (arg == "--no_growth") {
            cfg.enableGrowth = false;
        } else if (arg == "--no_rehearsal") {
            cfg.enableRehearsal = false;
        } else if (arg == "--no_stability") {
            cfg.enableStabilityPreservation = false;
        } else if (arg == "--batch_mode") {
            cfg.enableIncremental = false;
        } else if (arg == "--static_vocab" && hasValue) {
            cfg.staticVocabPath = argv[++i];
            cfg.enableGrowth = false;
            cfg.enableRehearsal = false;
            cfg.enableStabilityPreservation = false;
            cfg.enableIncremental = false;
        } else if (arg == "--gt_dist" && hasValue) {
            cfg.gtDistThreshold = stod(argv[++i]);
        } else if (arg == "--score_thr" && hasValue) {
            cfg.scoreThreshold = stod(argv[++i]);
        } else if (arg == "--frozen_thr" && hasValue) {
            cfg.frozenThreshold = stod(argv[++i]);
        } else if (arg == "--seed" && hasValue) {
            cfg.seed = (unsigned int)stoul(argv[++i]);
        } else if (arg == "--manifest" && hasValue) {
            manifestPath = argv[++i];
        } else if (arg == "--pose_format" && hasValue) {
            poseFormat = argv[++i];
        } else if (arg == "-h" || arg == "--help") {
            printUsage(argv[0]);
            return 0;
        } else {
            args.push_back(arg);
        }
    }
    mt19937 rng(cfg.seed);
    srand(cfg.seed);  // rand() drives the k-means seeding inside DBoW3

    vector<string> seqFolder, seqPosesFile, seqPoseFormat;
    string outFolder;
    if (manifestPath.empty()) {
        if (args.size() != 9) {
            printUsage(argv[0]);
            return 1;
        }
        seqFolder = {args[0], args[1], args[2], args[3]};
        seqPosesFile = {args[4], args[5], args[6], args[7]};
        seqPoseFormat.assign(4, poseFormat);
        outFolder = args[8];
    } else {
        if (args.size() != 1) {
            printUsage(argv[0]);
            return 1;
        }
        ifstream mf(manifestPath);
        if (!mf.is_open()) {
            cerr << "Cannot open manifest " << manifestPath << "\n";
            return 1;
        }
        string line;
        bool firstLine = true;
        while (getline(mf, line)) {
            if (firstLine && line.size() >= 3 && (unsigned char)line[0] == 0xEF &&
                (unsigned char)line[1] == 0xBB && (unsigned char)line[2] == 0xBF)
                line.erase(0, 3);
            firstLine = false;
            if (!line.empty() && line.back() == '\r') line.pop_back();
            if (line.empty() || line[0] == '#') continue;
            vector<string> f;
            string cell;
            istringstream ls(line);
            while (getline(ls, cell, '\t')) f.push_back(cell);
            if (f.size() < 7) {
                cerr << "Manifest row needs at least 7 tab-separated fields: " << line << "\n";
                return 1;
            }
            cfg.gtDistPerSeq.push_back(stod(f[3]));
            cfg.scorePerSeq.push_back(stod(f[4]));
            seqFolder.push_back(f[5]);
            seqPosesFile.push_back(f[6]);
            seqPoseFormat.push_back(f.size() > 7 && !f[7].empty() ? f[7] : poseFormat);
        }
        if (seqFolder.size() < 2) {
            cerr << "Manifest needs at least 2 sequences\n";
            return 1;
        }
        outFolder = args[0];
    }
    const int numSeq = (int)seqFolder.size();
    for (const auto& name : seqPoseFormat) {
        if (!name.empty() && !isKnownPoseFormat(name)) {
            cerr << "Unknown pose format '" << name << "' (use kitti, tum, euroc or 4seasons)\n";
            return 1;
        }
    }

    std::filesystem::create_directories(outFolder);
    auto t = time(nullptr);
    auto tm = *localtime(&t);
    ostringstream stamp;
    stamp << put_time(&tm, "%Y%m%d_%H%M%S");
    writeConfig(outFolder + "/config_" + stamp.str() + ".json", cfg, numSeq);

    cerr << "\n=== Loading data ===\n";
    vector<vector<string>> seqPaths(numSeq);
    vector<vector<cv::Mat>> seqPoses(numSeq);
    for (int i = 0; i < numSeq; i++) {
        seqPaths[i] = loadImagePaths(seqFolder[i]);
        if (seqPaths[i].empty()) {
            cerr << "No images found for seq" << i << "\n";
            return 1;
        }
        seqPoses[i] = loadGroundTruthPoses(seqPosesFile[i], seqPaths[i], seqPoseFormat[i]);
        if (seqPoses[i].size() != seqPaths[i].size()) {
            cerr << "Pose count (" << seqPoses[i].size() << ") != image count (" << seqPaths[i].size()
                 << ") for seq" << i << "\n";
            return 1;
        }
    }

    cerr << "\n=== Extracting ORB descriptors ===\n";
    vector<vector<vector<cv::Mat>>> seqDescriptors(numSeq);
    for (int i = 0; i < numSeq; i++) {
        cerr << "seq" << i << "\n";
        extractAllDescriptors(seqPaths[i], seqDescriptors[i], cfg.orbFeatures);
    }

    vector<int> totalGTLoops(numSeq, 0);
    vector<int> gtQueryCount(numSeq, 0);
    for (int i = 0; i < numSeq; i++) {
        double thr = cfg.forSeq(i).gtDistThreshold;
        totalGTLoops[i] = computeTotalGTLoops(seqPoses[i], cfg.temporalWindow, thr);
        gtQueryCount[i] = computeGTQueryCount(seqPoses[i], cfg.temporalWindow, thr);
        cerr << "GT seq" << i << ": " << totalGTLoops[i] << " pairs, " << gtQueryCount[i] << " queries\n";
    }

    // Step 0: initial buffers, retrieval vocabulary and incremental tree from seq0.
    CoresetBuffer stableBuffer(cfg.stableBufferSize);
    CoresetBuffer plasticBuffer(cfg.plasticBufferSize);
    for (const auto& desc : sampleExemplarsWithImportance(seqDescriptors[0], cfg.plasticBufferSize, rng))
        plasticBuffer.addWithImportance(desc, 1.0);

    Vocabulary voc_current;
    int baseVocabSize;
    if (!cfg.staticVocabPath.empty()) {
        voc_current.load(cfg.staticVocabPath);
        if (voc_current.size() == 0) {
            cerr << "Failed to load static vocabulary " << cfg.staticVocabPath << "\n";
            return 1;
        }
        cerr << "Static vocabulary: " << voc_current.size() << " words\n";
    } else {
        vector<vector<cv::Mat>> seq0Training;
        int sampleRate = max(1, (int)(seqDescriptors[0].size() / 2000));
        for (size_t i = 0; i < seqDescriptors[0].size(); i += sampleRate)
            if (!seqDescriptors[0][i].empty()) seq0Training.push_back(seqDescriptors[0][i]);
        voc_current.create(seq0Training, cfg.vocabK, cfg.vocabL, TF, L1_NORM);
        cerr << "Initial vocabulary: " << voc_current.size() << " words from " << seq0Training.size()
             << " images\n";
    }
    baseVocabSize = voc_current.size();

    IncrementalVocabulary incVoc(cfg.treeK, cfg.treeL);
    incVoc.setFrozenThreshold(cfg.frozenThreshold);
    if (cfg.enableIncremental) {
        incVoc.setCurrentStep(0);
        incVoc.batchInsert(plasticBuffer.getBuffer(), false);
        incVoc.saveToFile(outFolder + "/incvoc_step0.bin");
        cerr << "Incremental tree: " << incVoc.size() << " leaves\n";
    }

    vector<StepMetrics> metrics;
    cerr << "\n=== Step 0 (seq0) ===\n";
    StepMetrics initialMetrics;
    initialMetrics.step = 0;
    initialMetrics.domainName = "seq0";
    initialMetrics.vocabSize = baseVocabSize;
    initialMetrics.klDivergence = 0.0;
    initialMetrics.hellingerDistance = 0.0;
    initialMetrics.growthRatio = 1.0;
    initialMetrics.effectiveGrowth = 1.0;
    initialMetrics.stableExemplarCount = 0;
    initialMetrics.plasticExemplarCount = plasticBuffer.size();
    initialMetrics.k = cfg.vocabK;
    initialMetrics.L = cfg.vocabL;
    if (cfg.enableIncremental) {
        initialMetrics.frozenNodes = incVoc.getFrozenNodeCount();
        initialMetrics.plasticNodes = incVoc.getPlasticNodeCount();
        initialMetrics.memoryUsageBytes = incVoc.size() * 32 * 4;
        initialMetrics.timeComplexityPerQuery = computeTimeComplexity(incVoc.size(), cfg.vocabK);
    }
    {
        auto s = evaluateSequence(voc_current, seqPaths[0], seqDescriptors[0], seqPoses[0],
                                  outFolder + "/initial_seq0.csv", cfg.forSeq(0));
        initialMetrics.verifiedLoopsPerDomain[0] = s.verified;
        initialMetrics.totalCandidatesPerDomain[0] = s.totalCandidates;
        initialMetrics.totalGTLoopsPerDomain[0] = totalGTLoops[0];
        initialMetrics.avgQueryTimePerDomain[0] = s.avgMs;
        initialMetrics.forgettingPerDomain[0] = 0.0;
        initialMetrics.accuracyBeforePerDomain[0] = 0.0;
        initialMetrics.accuracyAfterPerDomain[0] = s.verified;
        initialMetrics.recallBeforePerDomain[0] = 0.0;
        initialMetrics.recallAfterPerDomain[0] = gtQueryCount[0] > 0 ? (double)s.verified / gtQueryCount[0] : 0.0;
    }
    metrics.push_back(initialMetrics);

    for (int step = 1; step < numSeq; step++) {
        cerr << "\n=== Step " << step << " (seq" << step << ") ===\n";
        int prev = step - 1;

        auto histPrev = computeDescriptorHistogram(seqDescriptors[prev]);
        auto histCurr = computeDescriptorHistogram(seqDescriptors[step]);
        double kl = computeKLDivergence(histCurr, histPrev);
        double hellinger = computeHellingerDistance(histCurr, histPrev);

        double growthRatio = cfg.enableGrowth ? computeGrowthRatio(kl, hellinger, cfg) : 1.0;
        int currentVocabSize = cfg.enableIncremental ? (int)incVoc.size() : voc_current.size();
        double penalty = cfg.lambda * (currentVocabSize - baseVocabSize);
        int targetSize = computeTargetVocabSize(baseVocabSize, growthRatio, penalty);
        double effectiveGrowth = baseVocabSize > 0 ? (double)targetSize / baseVocabSize : 1.0;
        cerr << "KL=" << kl << ", Hellinger=" << hellinger << ", growth=" << growthRatio
             << ", target=" << targetSize << "\n";

        // Before the update: past sequences (for BWT) and the new one (for FWT).
        map<int, int> beforePerformance;
        for (int d = 0; d < step; d++) {
            auto s = evaluateSequence(voc_current, seqPaths[d], seqDescriptors[d], seqPoses[d],
                                      outFolder + "/before_step" + to_string(step) + "_seq" + to_string(d) + ".csv",
                                      cfg.forSeq(d));
            beforePerformance[d] = s.verified;
        }
        auto beforeNew = evaluateSequence(voc_current, seqPaths[step], seqDescriptors[step], seqPoses[step],
                                          outFolder + "/before_step" + to_string(step) + "_seq" +
                                              to_string(step) + ".csv",
                                          cfg.forSeq(step));
        metrics[prev].recallAfterPerDomain[step] =
            gtQueryCount[step] > 0 ? (double)beforeNew.verified / gtQueryCount[step] : 0.0;
        metrics[prev].verifiedLoopsPerDomain[step] = beforeNew.verified;
        metrics[prev].totalGTLoopsPerDomain[step] = totalGTLoops[step];

        // Replay buffers: the previous plastic set becomes stable, new exemplars become plastic.
        if (cfg.enableRehearsal) plasticBuffer.transferTo(stableBuffer);
        plasticBuffer.clear();
        for (const auto& desc : sampleExemplarsWithImportance(seqDescriptors[step], cfg.plasticBufferSize, rng))
            plasticBuffer.addWithImportance(desc, 1.0);

        auto updateStart = chrono::high_resolution_clock::now();
        Vocabulary voc_new;
        if (cfg.enableIncremental) {
            updateIncrementalTree(incVoc, stableBuffer, plasticBuffer, targetSize, step, cfg);
            incVoc.saveToFile(outFolder + "/incvoc_step" + to_string(step) + ".bin");
            rebuildMatchingVocabulary(stableBuffer.getBuffer(), plasticBuffer.getBuffer(), seqDescriptors[step],
                                      voc_new, targetSize, cfg.vocabK, cfg.vocabL, cfg);
        } else {
            // Control: k-means over sampled frames of every sequence seen so far.
            vector<vector<cv::Mat>> allTrainingData;
            for (int s = 0; s <= step; s++) {
                int rate = max(1, (int)(seqDescriptors[s].size() / 2000));
                for (size_t i = 0; i < seqDescriptors[s].size(); i += rate)
                    if (!seqDescriptors[s][i].empty()) allTrainingData.push_back(seqDescriptors[s][i]);
            }
            voc_new.create(allTrainingData, cfg.vocabK, cfg.vocabL, TF, L1_NORM);
            cerr << "Vocabulary from all past images: " << voc_new.size() << " words\n";
        }
        long long updateTimeMs = chrono::duration_cast<chrono::milliseconds>(
                                     chrono::high_resolution_clock::now() - updateStart)
                                     .count();

        StepMetrics m;
        m.step = step;
        m.domainName = "seq" + to_string(step);
        m.vocabSize = (int)voc_new.size();
        m.klDivergence = kl;
        m.hellingerDistance = hellinger;
        m.growthRatio = growthRatio;
        m.effectiveGrowth = effectiveGrowth;
        m.stableExemplarCount = stableBuffer.size();
        m.plasticExemplarCount = plasticBuffer.size();
        m.k = cfg.vocabK;
        m.L = cfg.vocabL;
        m.updateTimeMs = updateTimeMs;
        if (cfg.enableIncremental) {
            m.frozenNodes = incVoc.getFrozenNodeCount();
            m.plasticNodes = incVoc.getPlasticNodeCount();
            m.pruningEvents = incVoc.getTotalPrunings();
            m.memoryUsageBytes = incVoc.size() * 32 * 4;
            m.timeComplexityPerQuery = computeTimeComplexity(incVoc.size(), cfg.vocabK);
            size_t prevMemory = metrics.back().memoryUsageBytes;
            m.spaceComplexityGrowth =
                (prevMemory > 1000) ? ((double)m.memoryUsageBytes - (double)prevMemory) / (double)prevMemory : 0.0;
        }

        if (cfg.staticVocabPath.empty()) voc_current = voc_new;
        for (int d = 0; d <= step; d++) {
            auto s = evaluateSequence(voc_current, seqPaths[d], seqDescriptors[d], seqPoses[d],
                                      outFolder + "/after_step" + to_string(step) + "_seq" + to_string(d) + ".csv",
                                      cfg.forSeq(d));
            m.verifiedLoopsPerDomain[d] = s.verified;
            m.totalCandidatesPerDomain[d] = s.totalCandidates;
            m.totalGTLoopsPerDomain[d] = totalGTLoops[d];
            m.avgQueryTimePerDomain[d] = s.avgMs;
            m.accuracyAfterPerDomain[d] = s.verified;
            double recallAfter = gtQueryCount[d] > 0 ? (double)s.verified / gtQueryCount[d] : 0.0;
            if (d < step) {
                m.accuracyBeforePerDomain[d] = beforePerformance[d];
                m.recallBeforePerDomain[d] = gtQueryCount[d] > 0 ? (double)beforePerformance[d] / gtQueryCount[d] : 0.0;
                m.recallAfterPerDomain[d] = recallAfter;
                m.forgettingPerDomain[d] = (double)beforePerformance[d] - (double)s.verified;
            } else {
                m.accuracyBeforePerDomain[d] = beforeNew.verified;
                m.recallBeforePerDomain[d] = gtQueryCount[d] > 0 ? (double)beforeNew.verified / gtQueryCount[d] : 0.0;
                m.recallAfterPerDomain[d] = recallAfter;
                m.forwardTransfer = (double)s.verified - (double)beforeNew.verified;
                m.forgettingPerDomain[d] = 0.0;
            }
        }
        metrics.push_back(m);
        baseVocabSize = (int)voc_new.size();
    }

    cerr << "\n=== Writing results to " << outFolder << " ===\n";
    exportMetricsToCSV(outFolder + "/comprehensive_metrics.csv", metrics);
    exportVerifiedDetectionsTable(outFolder + "/verified_detections_table.csv", metrics, numSeq);
    exportResourceMetricsTable(outFolder + "/resource_metrics_table.csv", metrics);
    exportContinualMetrics(outFolder + "/cl_metrics.txt", metrics, totalGTLoops, gtQueryCount);
    writeSummary(outFolder + "/summary.txt", cfg, metrics, numSeq, incVoc);
    return 0;
}
