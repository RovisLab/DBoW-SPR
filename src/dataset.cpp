// Copyright (c) 2026 Nakshbandi Mohammad-maher. Released under the MIT License.
#include "dataset.h"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <iostream>
#include <sstream>
#include <utility>

#include <opencv2/features2d/features2d.hpp>
#include <opencv2/imgcodecs/imgcodecs.hpp>

using namespace std;

namespace {

enum PoseFormat { POSE_KITTI, POSE_TUM, POSE_EUROC, POSE_4SEASONS, POSE_UNKNOWN };

PoseFormat parsePoseFormat(const string& name) {
    if (name == "kitti") return POSE_KITTI;
    if (name == "tum") return POSE_TUM;
    if (name == "euroc") return POSE_EUROC;
    if (name == "4seasons") return POSE_4SEASONS;
    return POSE_UNKNOWN;
}

// Used when no format is given explicitly.
PoseFormat detectPoseFormat(const string& posesFile) {
    if (posesFile.find("data.csv") != string::npos || posesFile.find("euroc") != string::npos)
        return POSE_EUROC;
    if (posesFile.find("GNSS") != string::npos || posesFile.find("4seasons") != string::npos)
        return POSE_4SEASONS;
    if (posesFile.find("groundtruth") != string::npos || posesFile.find("TUM") != string::npos ||
        posesFile.find("tum") != string::npos)
        return POSE_TUM;
    return POSE_KITTI;
}

double extractTimestampFromFilename(const string& path) {
    size_t pos = path.find_last_of("/\\");
    string fname = (pos != string::npos) ? path.substr(pos + 1) : path;
    size_t dot = fname.find_last_of('.');
    if (dot != string::npos) fname = fname.substr(0, dot);
    return stod(fname);
}

void extractORBFeatures(const cv::Mat& image, vector<cv::Mat>& descriptors, int nfeatures) {
    cv::Ptr<cv::ORB> orb = cv::ORB::create(nfeatures);
    vector<cv::KeyPoint> kps;
    cv::Mat d;
    orb->detectAndCompute(image, cv::Mat(), kps, d);
    descriptors.clear();
    if (d.empty()) return;
    descriptors.reserve(d.rows);
    for (int i = 0; i < d.rows; i++) descriptors.push_back(d.row(i).clone());
}

}  // namespace

vector<string> loadImagePaths(const string& folder) {
    vector<string> paths;
    vector<cv::String> files;
    cv::glob(folder + "/*.png", files, false);
    for (auto& f : files) paths.push_back(string(f));
    cv::glob(folder + "/*.jpg", files, false);
    for (auto& f : files) paths.push_back(string(f));
    sort(paths.begin(), paths.end());
    cerr << "Found " << paths.size() << " images in " << folder << "\n";
    return paths;
}

bool isKnownPoseFormat(const string& name) { return parsePoseFormat(name) != POSE_UNKNOWN; }

vector<cv::Mat> loadGroundTruthPoses(const string& posesFile, const vector<string>& imagePaths,
                                     const string& formatName) {
    vector<cv::Mat> poses;
    ifstream file(posesFile);
    if (!file.is_open()) {
        cerr << "Could not open poses file: " << posesFile << "\n";
        return poses;
    }

    PoseFormat fmt = formatName.empty() ? detectPoseFormat(posesFile) : parsePoseFormat(formatName);
    cerr << "Pose format: "
         << (fmt == POSE_KITTI ? "KITTI" : fmt == POSE_TUM ? "TUM" : fmt == POSE_EUROC ? "EuRoC" : "4Seasons")
         << "\n";

    string line;
    if (fmt == POSE_KITTI) {
        while (getline(file, line)) {
            if (line.empty() || line[0] == '#') continue;
            cv::Mat p = cv::Mat::eye(4, 4, CV_64F);
            istringstream iss(line);
            for (int i = 0; i < 3; i++)
                for (int j = 0; j < 4; j++) iss >> p.at<double>(i, j);
            poses.push_back(p);
        }
        return poses;
    }

    vector<pair<double, cv::Mat>> stamped;
    while (getline(file, line)) {
        if (line.empty() || line[0] == '#') continue;
        if (fmt != POSE_TUM)
            for (auto& c : line)
                if (c == ',') c = ' ';
        istringstream iss(line);
        double ts = 0, x = 0, y = 0, z = 0;
        iss >> ts >> x >> y >> z;
        cv::Mat p = cv::Mat::eye(4, 4, CV_64F);
        p.at<double>(0, 3) = x;
        p.at<double>(1, 3) = y;
        p.at<double>(2, 3) = z;
        stamped.push_back({ts, p});
    }
    sort(stamped.begin(), stamped.end(),
         [](const pair<double, cv::Mat>& a, const pair<double, cv::Mat>& b) { return a.first < b.first; });
    if (stamped.empty()) return poses;

    double maxTimeDiff = 0;
    for (const auto& path : imagePaths) {
        double imgTs = extractTimestampFromFilename(path);
        int lo = 0, hi = (int)stamped.size() - 1;
        while (lo < hi) {
            int mid = (lo + hi) / 2;
            if (stamped[mid].first < imgTs) lo = mid + 1;
            else hi = mid;
        }
        int best = lo;
        if (best > 0 && fabs(stamped[best - 1].first - imgTs) < fabs(stamped[best].first - imgTs)) best--;
        maxTimeDiff = max(maxTimeDiff, fabs(stamped[best].first - imgTs));
        poses.push_back(stamped[best].second);
    }
    cerr << "Associated " << poses.size() << " images with poses (max time offset " << maxTimeDiff << ")\n";
    return poses;
}

double calcPoseDist(const cv::Mat& a, const cv::Mat& b) {
    double dx = a.at<double>(0, 3) - b.at<double>(0, 3);
    double dy = a.at<double>(1, 3) - b.at<double>(1, 3);
    double dz = a.at<double>(2, 3) - b.at<double>(2, 3);
    return sqrt(dx * dx + dy * dy + dz * dz);
}

int computeTotalGTLoops(const vector<cv::Mat>& poses, int temporalWindow, double thr) {
    int total = 0;
    for (int i = temporalWindow; i < (int)poses.size(); ++i)
        for (int j = 0; j <= i - temporalWindow - 1; ++j)
            if (calcPoseDist(poses[i], poses[j]) < thr) total++;
    return total;
}

int computeGTQueryCount(const vector<cv::Mat>& poses, int temporalWindow, double thr) {
    int count = 0;
    for (int i = temporalWindow; i < (int)poses.size(); ++i)
        for (int j = 0; j <= i - temporalWindow - 1; ++j)
            if (calcPoseDist(poses[i], poses[j]) < thr) {
                count++;
                break;
            }
    return count;
}

void extractAllDescriptors(const vector<string>& imagePaths, vector<vector<cv::Mat>>& allDescriptors,
                           int nfeatures) {
    allDescriptors.resize(imagePaths.size());
    for (size_t i = 0; i < imagePaths.size(); ++i) {
        cv::Mat im = cv::imread(imagePaths[i], cv::IMREAD_GRAYSCALE);
        if (!im.empty()) extractORBFeatures(im, allDescriptors[i], nfeatures);
        if ((i + 1) % 100 == 0) cerr << "  " << (i + 1) << "/" << imagePaths.size() << "\n";
    }
}
