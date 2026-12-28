// Copyright (c) 2026 Nakshbandi Mohammad-maher. Released under the MIT License.
#include "evaluation.h"

#include <chrono>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>

#include "dataset.h"

using namespace std;
using namespace DBoW3;

namespace {

bool verifyWithGT(const vector<cv::Mat>& poses, int id1, int id2, double thr) {
    if (poses.empty() || id1 >= (int)poses.size() || id2 >= (int)poses.size()) return false;
    return calcPoseDist(poses[id1], poses[id2]) < thr;
}

}  // namespace

LoopStats evaluateSequence(Vocabulary& voc, const vector<string>& imagePaths,
                           const vector<vector<cv::Mat>>& allDescriptors, const vector<cv::Mat>& gtPoses,
                           const string& outputFile, const Config& cfg) {
    Database db(voc, false, 0);
    ofstream out(outputFile);
    out << "query_id\tquery_image\tmatch_id\tmatch_image\tloop_detected\tgt_correct\tscore\tgt_dist\n";

    int verified = 0, totalCandidates = 0;
    long long numQueries = 0;
    chrono::duration<double, milli> totalQueryTime(0.0);

    for (size_t i = 0; i < allDescriptors.size(); ++i) {
        if (!allDescriptors[i].empty() && i >= (size_t)cfg.temporalWindow) {
            QueryResults results;
            auto start = chrono::high_resolution_clock::now();
            // max_id restricts the top-k candidates to frames <= i - temporalWindow.
            db.query(allDescriptors[i], results, cfg.queryTopK, (int)i - cfg.temporalWindow);
            totalQueryTime += chrono::high_resolution_clock::now() - start;
            numQueries++;

            int bestMid = -1;
            double bestScore = -1.0;
            for (const auto& r : results) {
                int mid = (int)r.Id;
                if (abs((int)i - mid) <= cfg.temporalWindow) continue;
                if (r.Score > bestScore) {
                    bestScore = r.Score;
                    bestMid = mid;
                }
            }

            if (bestMid >= 0) {
                bool detected = bestScore >= cfg.scoreThreshold;
                bool ok = verifyWithGT(gtPoses, (int)i, bestMid, cfg.gtDistThreshold);
                double gtDist = calcPoseDist(gtPoses[i], gtPoses[bestMid]);
                if (detected) {
                    totalCandidates++;
                    if (ok) verified++;
                }
                string qn = imagePaths[i].substr(imagePaths[i].find_last_of("/\\") + 1);
                string mn = imagePaths[bestMid].substr(imagePaths[bestMid].find_last_of("/\\") + 1);
                out << i << "\t" << qn << "\t" << bestMid << "\t" << mn << "\t" << (detected ? "YES" : "NO")
                    << "\t" << (ok ? "YES" : "NO") << "\t" << fixed << setprecision(6) << bestScore << "\t"
                    << setprecision(2) << gtDist << "\n";
            }
        }
        db.add(allDescriptors[i]);
    }

    double avgMs = numQueries > 0 ? totalQueryTime.count() / numQueries : 0.0;
    cerr << "Detections: " << totalCandidates << ", verified: " << verified << " (avg query " << avgMs
         << " ms)\n";
    return {verified, totalCandidates, avgMs};
}
