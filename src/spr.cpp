// Copyright (c) 2026 Nakshbandi Mohammad-maher. Released under the MIT License.
#include "spr.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <fstream>
#include <iostream>

#ifdef _MSC_VER
#include <intrin.h>
#define __builtin_popcount __popcnt
#endif

using namespace std;
using namespace DBoW3;

// --------------------------- Incremental vocabulary tree ---------------------------

IncrementalVocabulary::IncrementalVocabulary(int k, int L) : k(k), L(L) {
    VocabNode root;
    root.nodeId = nextNodeId++;
    nodes.push_back(root);
    if (L > 1) expandNode(0);
}

void IncrementalVocabulary::insertDescriptor(const cv::Mat& desc, bool isStable) {
    auto start = chrono::high_resolution_clock::now();
    if (desc.empty() || desc.type() != CV_8U) return;

    int currentNode = 0;
    for (int lvl = 0; lvl < L; ++lvl) {
        if (currentNode < 0 || currentNode >= (int)nodes.size()) return;
        VocabNode& node = nodes[currentNode];

        if (node.centroid.empty()) {
            node.centroid = desc.clone();
            node.supportCount = 1;
            if (isStable) node.stableSupport++;
            else node.plasticSupport++;
            node.lastUpdateStep = currentStep;
            if (node.children.empty() || lvl == L - 1) {
                totalInsertions++;
                break;
            }
            int next = findNearestChild(currentNode, desc);
            if (next >= 0) {
                currentNode = next;
                continue;
            }
            totalInsertions++;
            break;
        }

        bool isLeaf = node.children.empty() || lvl == L - 1;
        if (isLeaf) {
            double dist = hammingDistance(desc, node.centroid);

            // A frozen leaf keeps its centroid; a distant descriptor opens a child instead.
            if (node.frozen && dist > updateThreshold) {
                if (lvl < L - 1 && node.children.empty()) {
                    expandNode(currentNode);
                    int child = findNearestChild(currentNode, desc);
                    if (child >= 0) {
                        VocabNode& c = nodes[child];
                        c.centroid = desc.clone();
                        c.supportCount = 1;
                        if (isStable) c.stableSupport++;
                        else c.plasticSupport++;
                        c.lastUpdateStep = currentStep;
                    }
                }
                totalInsertions++;
                break;
            }

            if (dist < updateThreshold || node.supportCount < 10) {
                updateCentroid(node, desc, isStable);
                totalInsertions++;
                if (node.supportCount > 20 && node.stableRatio() >= frozenThreshold) {
                    node.frozen = true;
                }
            } else {
                if (lvl < L - 1 && node.supportCount > 5) {
                    expandNode(currentNode);
                    int child = findNearestChild(currentNode, desc);
                    if (child >= 0) {
                        currentNode = child;
                        continue;
                    }
                }
                totalInsertions++;
            }
            break;
        }

        int child = findNearestChild(currentNode, desc);
        if (child < 0 || child >= (int)nodes.size()) {
            totalInsertions++;
            break;
        }
        currentNode = child;
    }

    auto end = chrono::high_resolution_clock::now();
    totalUpdateTimeMs += chrono::duration_cast<chrono::milliseconds>(end - start).count();
}

void IncrementalVocabulary::batchInsert(const vector<cv::Mat>& descs, bool isStable) {
    for (const auto& desc : descs) insertDescriptor(desc, isStable);
}

// Removes the lowest-support unfrozen leaves, down to targetSize leaves if enough are unfrozen.
void IncrementalVocabulary::pruneToTarget(int targetSize) {
    int currentSize = countLeafNodes();
    if (currentSize <= targetSize) return;

    vector<pair<int, int>> leafSupport;
    collectLeafSupport(0, leafSupport);
    sort(leafSupport.begin(), leafSupport.end());

    int toPrune = currentSize - targetSize;
    int pruned = 0;
    for (const auto& [support, nodeId] : leafSupport) {
        if (pruned >= toPrune) break;
        if (nodes[nodeId].frozen) continue;
        nodes[nodeId].supportCount = -1;
        pruned++;
        totalPrunings++;
    }
    cerr << "Pruned " << pruned << " of " << currentSize << " leaves (target " << targetSize << ")\n";
}

void IncrementalVocabulary::saveToFile(const string& filename) const {
    ofstream out(filename, ios::binary);
    if (!out.is_open()) {
        cerr << "Failed to write " << filename << "\n";
        return;
    }
    out.write((const char*)&k, sizeof(int));
    out.write((const char*)&L, sizeof(int));
    out.write((const char*)&currentStep, sizeof(int));
    out.write((const char*)&nextNodeId, sizeof(int));
    int nodeCount = nodes.size();
    out.write((const char*)&nodeCount, sizeof(int));
    out.write((const char*)&totalInsertions, sizeof(int));
    out.write((const char*)&totalPrunings, sizeof(int));
    out.write((const char*)&totalUpdateTimeMs, sizeof(long long));

    for (const auto& node : nodes) {
        bool hasCentroid = !node.centroid.empty();
        out.write((const char*)&hasCentroid, sizeof(bool));
        if (hasCentroid) {
            int cols = node.centroid.cols;
            out.write((const char*)&cols, sizeof(int));
            out.write((const char*)node.centroid.data, cols);
        }
        out.write((const char*)&node.supportCount, sizeof(int));
        out.write((const char*)&node.lastUpdateStep, sizeof(int));
        out.write((const char*)&node.frozen, sizeof(bool));
        out.write((const char*)&node.stableSupport, sizeof(int));
        out.write((const char*)&node.plasticSupport, sizeof(int));
        out.write((const char*)&node.nodeId, sizeof(int));
        out.write((const char*)&node.level, sizeof(int));
        int childCount = node.children.size();
        out.write((const char*)&childCount, sizeof(int));
        for (int c : node.children) out.write((const char*)&c, sizeof(int));
    }
}

int IncrementalVocabulary::getFrozenNodeCount() const {
    int count = 0;
    for (const auto& node : nodes)
        if (node.frozen && node.supportCount > 0) count++;
    return count;
}

int IncrementalVocabulary::getPlasticNodeCount() const {
    int count = 0;
    for (const auto& node : nodes)
        if (!node.frozen && node.supportCount > 0) count++;
    return count;
}

double IncrementalVocabulary::hammingDistance(const cv::Mat& a, const cv::Mat& b) const {
    if (a.empty() || b.empty() || a.cols != b.cols) return 1e9;
    int dist = 0;
    for (int i = 0; i < a.cols; ++i)
        dist += __builtin_popcount(a.at<uchar>(0, i) ^ b.at<uchar>(0, i));
    return dist;
}

void IncrementalVocabulary::updateCentroid(VocabNode& node, const cv::Mat& desc, bool isStable) {
    if (node.centroid.empty()) {
        node.centroid = desc.clone();
    } else {
        cv::Mat updated;
        cv::addWeighted(node.centroid, (double)node.supportCount / (node.supportCount + 1),
                        desc, 1.0 / (node.supportCount + 1), 0, updated, CV_8U);
        node.centroid = updated;
    }
    node.supportCount++;
    if (isStable) node.stableSupport++;
    else node.plasticSupport++;
    node.lastUpdateStep = currentStep;
}

void IncrementalVocabulary::expandNode(int nodeIdx) {
    if (nodeIdx < 0 || nodeIdx >= (int)nodes.size()) return;
    if (!nodes[nodeIdx].children.empty()) return;
    vector<int> childIndices;
    for (int i = 0; i < k; ++i) {
        VocabNode child;
        child.nodeId = nextNodeId++;
        child.level = nodes[nodeIdx].level + 1;
        childIndices.push_back(nodes.size());
        nodes.push_back(child);
    }
    nodes[nodeIdx].children = childIndices;
}

// Returns the first empty child, otherwise the child with the nearest centroid.
int IncrementalVocabulary::findNearestChild(int nodeIdx, const cv::Mat& desc) const {
    const VocabNode& node = nodes[nodeIdx];
    if (node.children.empty()) return -1;
    int best = node.children[0];
    double bestDist = 1e9;
    for (int child : node.children) {
        if (nodes[child].centroid.empty()) return child;
        double dist = hammingDistance(desc, nodes[child].centroid);
        if (dist < bestDist) {
            bestDist = dist;
            best = child;
        }
    }
    return best;
}

int IncrementalVocabulary::countLeafNodes() const {
    int count = 0;
    for (const auto& node : nodes) {
        if (node.supportCount <= 0) continue;
        if (node.children.empty() || node.level == L - 1) count++;
    }
    return count;
}

void IncrementalVocabulary::collectLeafSupport(int nodeIdx, vector<pair<int, int>>& leafSupport) const {
    if (nodeIdx >= (int)nodes.size()) return;
    const VocabNode& node = nodes[nodeIdx];
    if (node.supportCount <= 0) return;
    if (node.children.empty() || node.level == L - 1) {
        leafSupport.push_back({node.supportCount, nodeIdx});
    } else {
        for (int child : node.children) collectLeafSupport(child, leafSupport);
    }
}

// --------------------------- Replay buffer ---------------------------

void CoresetBuffer::addWithImportance(const cv::Mat& desc, double score) {
    if ((int)buffer.size() < maxSize) {
        buffer.push_back(desc.clone());
        scores.push_back(score);
    } else {
        auto minIt = min_element(scores.begin(), scores.end());
        if (score > *minIt) {
            int idx = distance(scores.begin(), minIt);
            buffer[idx] = desc.clone();
            scores[idx] = score;
        }
    }
}

void CoresetBuffer::addBatch(const vector<cv::Mat>& descs, const vector<double>& rarities) {
    for (size_t i = 0; i < descs.size(); ++i)
        addWithImportance(descs[i], i < rarities.size() ? rarities[i] : 1.0);
}

void CoresetBuffer::transferTo(CoresetBuffer& other) const {
    for (size_t i = 0; i < buffer.size(); ++i) other.addWithImportance(buffer[i], scores[i]);
}

void CoresetBuffer::clear() {
    buffer.clear();
    scores.clear();
}

vector<double> computeRarityScores(const vector<cv::Mat>& descs, int bins) {
    vector<double> rarities(descs.size(), 1.0);
    if (descs.empty()) return rarities;

    auto binOf = [bins](const cv::Mat& d) {
        int avg = 0;
        for (int i = 0; i < d.cols; ++i) avg += d.at<uchar>(0, i);
        avg /= d.cols;
        return min(avg, bins - 1);
    };

    vector<int> hist(bins, 0);
    for (const auto& d : descs)
        if (!d.empty()) hist[binOf(d)]++;
    for (size_t i = 0; i < descs.size(); ++i)
        if (!descs[i].empty()) rarities[i] = 1.0 / (hist[binOf(descs[i])] + 1.0);
    return rarities;
}

// --------------------------- Distribution shift and growth rule ---------------------------

vector<double> computeDescriptorHistogram(const vector<vector<cv::Mat>>& descs, int bins) {
    vector<double> hist(bins, 0.0);
    int total = 0;
    for (const auto& imgDesc : descs) {
        for (const auto& d : imgDesc) {
            if (d.empty()) continue;
            int avg = 0;
            for (int i = 0; i < d.cols; ++i) avg += d.at<uchar>(0, i);
            avg /= d.cols;
            hist[min(avg, bins - 1)] += 1.0;
            total++;
        }
    }
    for (auto& h : hist) h /= (total + 1e-10);
    return hist;
}

double computeKLDivergence(const vector<double>& p, const vector<double>& q) {
    double kl = 0.0;
    for (size_t i = 0; i < p.size(); ++i)
        if (p[i] > 1e-10 && q[i] > 1e-10) kl += p[i] * log(p[i] / q[i]);
    return max(0.0, kl);
}

double computeHellingerDistance(const vector<double>& p, const vector<double>& q) {
    double sum = 0.0;
    for (size_t i = 0; i < p.size(); ++i) sum += pow(sqrt(p[i]) - sqrt(q[i]), 2.0);
    return sqrt(sum / 2.0);
}

double computeGrowthRatio(double kl, double hellinger, const Config& cfg) {
    double growth = 1.0 + cfg.alpha * kl + cfg.beta * hellinger + cfg.gamma * (kl * hellinger);
    return max(cfg.minGrowth, min(growth, cfg.maxGrowth));
}

int computeTargetVocabSize(int baseSize, double growthRatio, double penalty) {
    return (int)(baseSize * max(1.0, growthRatio - penalty));
}

// --------------------------- Replay and vocabulary update ---------------------------

vector<cv::Mat> sampleExemplarsWithImportance(const vector<vector<cv::Mat>>& allDesc, int targetCount,
                                              mt19937& rng) {
    vector<cv::Mat> descs;
    for (const auto& imgDescs : allDesc)
        for (const auto& d : imgDescs)
            if (!d.empty()) descs.push_back(d);
    if (descs.empty()) return {};

    if (descs.size() <= (size_t)targetCount) {
        shuffle(descs.begin(), descs.end(), rng);
        return descs;
    }

    CoresetBuffer buffer(targetCount);
    buffer.addBatch(descs, computeRarityScores(descs));
    return buffer.getBuffer();
}

void rebuildMatchingVocabulary(const vector<cv::Mat>& stableExemplars,
                               const vector<cv::Mat>& plasticExemplars,
                               const vector<vector<cv::Mat>>& newDescriptors,
                               Vocabulary& voc, int targetSize, int k, int L, const Config& cfg) {
    const size_t chunkSize = 1000;
    vector<vector<cv::Mat>> trainingSet;

    int stableRepeat = cfg.enableStabilityPreservation ? 2 : 1;
    if (!stableExemplars.empty()) {
        for (int rep = 0; rep < stableRepeat; rep++)
            for (size_t i = 0; i < stableExemplars.size(); i += chunkSize)
                trainingSet.emplace_back(stableExemplars.begin() + i,
                                         stableExemplars.begin() + min(i + chunkSize, stableExemplars.size()));
    }
    for (size_t i = 0; i < plasticExemplars.size(); i += chunkSize)
        trainingSet.emplace_back(plasticExemplars.begin() + i,
                                 plasticExemplars.begin() + min(i + chunkSize, plasticExemplars.size()));

    int baseSamples = cfg.enableGrowth ? max(2000, (int)(2000.0 * targetSize / 1000.0)) : 500;
    int sampleRate = max(1, (int)(newDescriptors.size() / baseSamples));
    for (size_t i = 0; i < newDescriptors.size(); i += sampleRate)
        if (!newDescriptors[i].empty()) trainingSet.push_back(newDescriptors[i]);

    cerr << "Training vocabulary on " << trainingSet.size() << " documents (k=" << k << ", L=" << L
         << ", stable x" << stableRepeat << ")\n";
    voc.create(trainingSet, k, L, TF, L1_NORM);
    cerr << "Vocabulary: " << voc.size() << " words\n";
}

void updateIncrementalTree(IncrementalVocabulary& incVoc, const CoresetBuffer& stableBuffer,
                           const CoresetBuffer& plasticBuffer, int targetSize, int step, const Config& cfg) {
    incVoc.setCurrentStep(step);
    if (cfg.enableRehearsal) incVoc.batchInsert(stableBuffer.getBuffer(), cfg.enableStabilityPreservation);
    incVoc.batchInsert(plasticBuffer.getBuffer(), false);
    if (cfg.enableGrowth) incVoc.pruneToTarget(targetSize);
    cerr << "Incremental tree: " << incVoc.size() << " leaves, " << incVoc.getFrozenNodeCount()
         << " frozen, " << incVoc.getPlasticNodeCount() << " plastic nodes\n";
}
