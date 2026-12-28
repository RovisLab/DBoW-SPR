// DBoW+SPR run configuration and protocol constants.
// Copyright (c) 2026 Nakshbandi Mohammad-maher. Released under the MIT License.
#pragma once

#include <string>
#include <vector>

struct Config {
    // Growth rule: 1 + alpha*KL + beta*H + gamma*KL*H, clipped to [minGrowth, maxGrowth].
    double alpha = 1.0;
    double beta = 0.5;
    double gamma = 0.3;
    double minGrowth = 1.0;
    double maxGrowth = 2.0;
    double lambda = 0.001;  // size penalty
    double frozenThreshold = 0.7;

    bool enableGrowth = true;
    bool enableRehearsal = true;
    bool enableStabilityPreservation = true;
    bool enableIncremental = true;
    std::string staticVocabPath;

    int orbFeatures = 1500;
    int vocabK = 10;  // retrieval vocabulary
    int vocabL = 3;
    int treeK = 10;   // incremental tree
    int treeL = 12;
    int stableBufferSize = 50000;
    int plasticBufferSize = 50000;
    int queryTopK = 5;
    int temporalWindow = 50;

    double scoreThreshold = 0.57;
    double gtDistThreshold = 10.0;
    std::vector<double> gtDistPerSeq;  // set only by --manifest
    std::vector<double> scorePerSeq;
    unsigned int seed = 42;

    Config forSeq(int s) const {
        Config c = *this;
        if (s >= 0 && s < (int)gtDistPerSeq.size()) c.gtDistThreshold = gtDistPerSeq[s];
        if (s >= 0 && s < (int)scorePerSeq.size()) c.scoreThreshold = scorePerSeq[s];
        return c;
    }
};
