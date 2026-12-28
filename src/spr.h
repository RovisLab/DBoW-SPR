// Stability-Preserved Replay: incremental tree, replay buffers, growth rule and
// retrieval-vocabulary rebuild.
// Copyright (c) 2026 Nakshbandi Mohammad-maher. Released under the MIT License.
#pragma once

#include <random>
#include <string>
#include <utility>
#include <vector>

#include <opencv2/core/core.hpp>

#include "DBoW3.h"
#include "config.h"

struct VocabNode {
    cv::Mat centroid;
    int supportCount = 0;
    int lastUpdateStep = 0;
    bool frozen = false;
    int stableSupport = 0;
    int plasticSupport = 0;
    std::vector<int> children;
    int nodeId = -1;
    int level = 0;

    double stableRatio() const {
        int total = stableSupport + plasticSupport;
        return total > 0 ? (double)stableSupport / total : 0.0;
    }
};

// Online k-ary tree of binary centroids. A leaf whose support comes mostly from
// replayed (stable) descriptors is frozen: it is no longer moved or pruned.
class IncrementalVocabulary {
public:
    IncrementalVocabulary(int k, int L);

    void setFrozenThreshold(double thr) { frozenThreshold = thr; }
    void setCurrentStep(int step) { currentStep = step; }

    void insertDescriptor(const cv::Mat& desc, bool isStable);
    void batchInsert(const std::vector<cv::Mat>& descs, bool isStable);
    void pruneToTarget(int targetSize);
    void saveToFile(const std::string& filename) const;

    int size() const { return countLeafNodes(); }
    int getFrozenNodeCount() const;
    int getPlasticNodeCount() const;
    long long getTotalUpdateTimeMs() const { return totalUpdateTimeMs; }
    int getTotalInsertions() const { return totalInsertions; }
    int getTotalPrunings() const { return totalPrunings; }

private:
    std::vector<VocabNode> nodes;
    int k;
    int L;
    int currentStep = 0;
    double frozenThreshold = 0.7;
    double updateThreshold = 120.0;  // Hamming distance, ORB range 0-256
    int nextNodeId = 0;
    int totalInsertions = 0;
    int totalPrunings = 0;
    long long totalUpdateTimeMs = 0;

    double hammingDistance(const cv::Mat& a, const cv::Mat& b) const;
    void updateCentroid(VocabNode& node, const cv::Mat& desc, bool isStable);
    void expandNode(int nodeIdx);
    int findNearestChild(int nodeIdx, const cv::Mat& desc) const;
    int countLeafNodes() const;
    void collectLeafSupport(int nodeIdx, std::vector<std::pair<int, int>>& leafSupport) const;
};

// Fixed-capacity buffer; when full, a new descriptor replaces the lowest-scored one if it scores higher.
class CoresetBuffer {
public:
    explicit CoresetBuffer(int maxSize) : maxSize(maxSize) {}

    void addWithImportance(const cv::Mat& desc, double score);
    void addBatch(const std::vector<cv::Mat>& descs, const std::vector<double>& rarities);
    void transferTo(CoresetBuffer& other) const;
    void clear();

    const std::vector<cv::Mat>& getBuffer() const { return buffer; }
    int size() const { return buffer.size(); }

private:
    std::vector<cv::Mat> buffer;
    std::vector<double> scores;
    int maxSize;
};

// Rarity = 1 / (count + 1) over a 256-bin histogram of per-descriptor mean byte value.
std::vector<double> computeRarityScores(const std::vector<cv::Mat>& descs, int bins = 256);

std::vector<double> computeDescriptorHistogram(const std::vector<std::vector<cv::Mat>>& descs, int bins = 256);
double computeKLDivergence(const std::vector<double>& p, const std::vector<double>& q);
double computeHellingerDistance(const std::vector<double>& p, const std::vector<double>& q);
double computeGrowthRatio(double kl, double hellinger, const Config& cfg);
int computeTargetVocabSize(int baseSize, double growthRatio, double penalty);

// Rarity-weighted selection of targetCount descriptors; random order if all fit.
std::vector<cv::Mat> sampleExemplarsWithImportance(const std::vector<std::vector<cv::Mat>>& allDesc,
                                                   int targetCount, std::mt19937& rng);

// Rebuilds the retrieval vocabulary from the replay buffers and a sample of the new
// sequence. Stable exemplars enter twice when stability preservation is on.
void rebuildMatchingVocabulary(const std::vector<cv::Mat>& stableExemplars,
                               const std::vector<cv::Mat>& plasticExemplars,
                               const std::vector<std::vector<cv::Mat>>& newDescriptors,
                               DBoW3::Vocabulary& voc, int targetSize, int k, int L, const Config& cfg);

void updateIncrementalTree(IncrementalVocabulary& incVoc, const CoresetBuffer& stableBuffer,
                           const CoresetBuffer& plasticBuffer, int targetSize, int step, const Config& cfg);
