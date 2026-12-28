// Loop-closure evaluation of one sequence against the ground truth.
// Copyright (c) 2026 Nakshbandi Mohammad-maher. Released under the MIT License.
#pragma once

#include <string>
#include <vector>

#include <opencv2/core/core.hpp>

#include "DBoW3.h"
#include "config.h"

struct LoopStats {
    int verified;
    int totalCandidates;
    double avgMs;
};

// Each frame is queried against all frames at least temporalWindow + 1 frames older,
// then added to the database. One row per query is written with its best match.
LoopStats evaluateSequence(DBoW3::Vocabulary& voc, const std::vector<std::string>& imagePaths,
                           const std::vector<std::vector<cv::Mat>>& allDescriptors,
                           const std::vector<cv::Mat>& gtPoses, const std::string& outputFile, const Config& cfg);
