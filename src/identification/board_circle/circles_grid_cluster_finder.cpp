/*M///////////////////////////////////////////////////////////////////////////////////////
 //
 //  IMPORTANT: READ BEFORE DOWNLOADING, COPYING, INSTALLING OR USING.
 //
 //  By downloading, copying, installing or using the software you agree to this license.
 //  If you do not agree to this license, do not download, install,
 //  copy or use the software.
 //
 //
 //                           License Agreement
 //                For Open Source Computer Vision Library
 //
 // Copyright (C) 2000-2008, Intel Corporation, all rights reserved.
 // Copyright (C) 2009, Willow Garage Inc., all rights reserved.
 // Third party copyrights are property of their respective owners.
 //
 // Redistribution and use in source and binary forms, with or without modification,
 // are permitted provided that the following conditions are met:
 //
 //   * Redistribution's of source code must retain the above copyright notice,
 //     this list of conditions and the following disclaimer.
 //
 //   * Redistribution's in binary form must reproduce the above copyright notice,
 //     this list of conditions and the following disclaimer in the documentation
 //     and/or other materials provided with the distribution.
 //
 //   * The name of the copyright holders may not be used to endorse or promote products
 //     derived from this software without specific prior written permission.
 //
 // This software is provided by the copyright holders and contributors "as is" and
 // any express or implied warranties, including, but not limited to, the implied
 // warranties of merchantability and fitness for a particular purpose are disclaimed.
 // In no event shall the Intel Corporation or contributors be liable for any direct,
 // indirect, incidental, special, exemplary, or consequential damages
 // (including, but not limited to, procurement of substitute goods or services;
 // loss of use, data, or profits; or business interruption) however caused
 // and on any theory of liability, whether in contract, strict liability,
 // or tort (including negligence or otherwise) arising in any way out of
 // the use of this software, even if advised of the possibility of such damage.
 //
 //M*/

#include "circles_grid_cluster_finder.hpp"

#include <algorithm>
#include <cmath>
#include <list>
#include <numeric>

#include <opencv2/imgproc.hpp>

#include "grid_placement.hpp"

namespace identification::circlegrid
{
namespace
{

using cv::Mat;
using cv::Point;
using cv::Point2f;
using cv::Scalar;
using cv::Size;
using cv::Vec3f;
using cv::Vec4f;

class CirclesGridClusterFinder
{
   public:
    CirclesGridClusterFinder(const cv::CirclesGridFinderParameters& parameters, const bool isAsymmetric)
        : squareSize(parameters.squareSize),
          maxRectifiedDistance(parameters.maxRectifiedDistance),
          isAsymmetricGrid(isAsymmetric)
    {
    }

    void findGrid(const std::vector<Point2f>& points, const Size& gridSize, std::vector<Point2f>& centers);

   private:
    void hierarchicalClustering(const std::vector<Point2f>& points, const Size& patternSz,
                                std::vector<Point2f>& patternPoints) const;
    void findCorners(const std::vector<Point2f>& hull2f, std::vector<Point2f>& corners) const;
    void findOutsideCorners(const std::vector<Point2f>& corners, std::vector<Point2f>& outsideCorners) const;
    void getSortedCorners(const std::vector<Point2f>& hull2f, const std::vector<Point2f>& patternPoints,
                          const std::vector<Point2f>& corners, const std::vector<Point2f>& outsideCorners,
                          std::vector<Point2f>& sortedCorners) const;
    void rectifyPatternPoints(const std::vector<Point2f>& patternPoints, const std::vector<Point2f>& sortedCorners,
                              std::vector<Point2f>& rectifiedPatternPoints) const;
    void parsePatternPoints(const std::vector<Point2f>& patternPoints,
                            const std::vector<Point2f>& rectifiedPatternPoints, std::vector<Point2f>& centers) const;
    Point2f idealPoint(const int row, const int col) const;

    float squareSize;
    float maxRectifiedDistance;
    bool isAsymmetricGrid;
    Size patternSize;
};

void CirclesGridClusterFinder::hierarchicalClustering(const std::vector<Point2f>& points, const Size& patternSz,
                                                      std::vector<Point2f>& patternPoints) const
{
    const int n = static_cast<int>(points.size());
    const size_t pn = static_cast<size_t>(patternSz.area());

    patternPoints.clear();
    if (pn >= points.size())
    {
        if (pn == points.size())
        {
            patternPoints = points;
        }
        return;
    }

    Mat dists(n, n, CV_32FC1, Scalar(0));
    Mat distsMask(dists.size(), CV_8UC1, Scalar(0));
    for (int i = 0; i < n; i++)
    {
        for (int j = i + 1; j < n; j++)
        {
            dists.at<float>(i, j) = static_cast<float>(cv::norm(points[i] - points[j]));
            distsMask.at<uchar>(i, j) = 255;
            distsMask.at<uchar>(j, i) = 255;
            dists.at<float>(j, i) = dists.at<float>(i, j);
        }
    }

    std::vector<std::list<size_t>> clusters(points.size());
    for (size_t i = 0; i < points.size(); i++)
    {
        clusters[i].push_back(i);
    }

    int patternClusterIdx = 0;
    while (clusters[patternClusterIdx].size() < pn)
    {
        Point minLoc;
        cv::minMaxLoc(dists, nullptr, nullptr, &minLoc, nullptr, distsMask);
        const int minIdx = std::min(minLoc.x, minLoc.y);
        const int maxIdx = std::max(minLoc.x, minLoc.y);

        distsMask.row(maxIdx).setTo(0);
        distsMask.col(maxIdx).setTo(0);
        Mat tmpRow = dists.row(minIdx);
        Mat tmpCol = dists.col(minIdx);
        cv::min(dists.row(minLoc.x), dists.row(minLoc.y), tmpRow);
        tmpRow = tmpRow.t();
        tmpRow.copyTo(tmpCol);

        clusters[minIdx].splice(clusters[minIdx].end(), clusters[maxIdx]);
        patternClusterIdx = minIdx;
    }

    // the largest cluster can have more than pn points -- we need to filter out such situations
    if (clusters[patternClusterIdx].size() != pn)
    {
        return;
    }
    std::transform(clusters[patternClusterIdx].begin(), clusters[patternClusterIdx].end(),
                   std::back_inserter(patternPoints), [&points](const size_t index) { return points[index]; });
}

void CirclesGridClusterFinder::findGrid(const std::vector<Point2f>& points, const Size& gridSize,
                                        std::vector<Point2f>& centers)
{
    patternSize = gridSize;
    centers.clear();
    if (points.empty())
    {
        return;
    }

    std::vector<Point2f> patternPoints;
    hierarchicalClustering(points, patternSize, patternPoints);
    if (patternPoints.empty())
    {
        return;
    }

    std::vector<Point2f> hull2f;
    cv::convexHull(patternPoints, hull2f, false);
    const size_t cornersCount = isAsymmetricGrid ? 6 : 4;
    if (hull2f.size() < cornersCount)
    {
        return;
    }

    std::vector<Point2f> corners;
    findCorners(hull2f, corners);
    if (corners.size() != cornersCount)
    {
        return;
    }

    std::vector<Point2f> outsideCorners;
    std::vector<Point2f> sortedCorners;
    if (isAsymmetricGrid)
    {
        findOutsideCorners(corners, outsideCorners);
        const size_t outsideCornersCount = 2;
        if (outsideCorners.size() != outsideCornersCount)
        {
            return;
        }
    }
    getSortedCorners(hull2f, patternPoints, corners, outsideCorners, sortedCorners);
    if (sortedCorners.size() != cornersCount)
    {
        return;
    }

    std::vector<Point2f> rectifiedPatternPoints;
    rectifyPatternPoints(patternPoints, sortedCorners, rectifiedPatternPoints);
    if (patternPoints.size() != rectifiedPatternPoints.size())
    {
        return;
    }
    parsePatternPoints(patternPoints, rectifiedPatternPoints, centers);
}

void CirclesGridClusterFinder::findCorners(const std::vector<Point2f>& hull2f, std::vector<Point2f>& corners) const
{
    // find angles (cosines) of vertices in convex hull
    std::vector<float> angles;
    for (size_t i = 0; i < hull2f.size(); i++)
    {
        const Point2f vec1 = hull2f[(i + 1) % hull2f.size()] - hull2f[i];
        const Point2f vec2 = hull2f[(i + hull2f.size() - 1) % hull2f.size()] - hull2f[i];
        angles.push_back(static_cast<float>(vec1.ddot(vec2) / (cv::norm(vec1) * cv::norm(vec2))));
    }

    // corners are the sharpest angles
    Mat sortedIndices;
    cv::sortIdx(Mat(angles), sortedIndices, cv::SORT_EVERY_COLUMN + cv::SORT_DESCENDING);
    const int cornersCount = isAsymmetricGrid ? 6 : 4;
    Mat cornersIndices;
    cv::sort(sortedIndices.rowRange(0, cornersCount), cornersIndices, cv::SORT_EVERY_COLUMN + cv::SORT_ASCENDING);
    corners.clear();
    for (int i = 0; i < cornersCount; i++)
    {
        corners.push_back(hull2f[cornersIndices.at<int>(i, 0)]);
    }
}

void CirclesGridClusterFinder::findOutsideCorners(const std::vector<Point2f>& corners,
                                                  std::vector<Point2f>& outsideCorners) const
{
    outsideCorners.clear();
    const int n = static_cast<int>(corners.size());
    std::vector<Point2f> tangentVectors(n);
    for (int k = 0; k < n; k++)
    {
        const Point2f diff = corners[(k + 1) % n] - corners[k];
        tangentVectors[k] = diff * (1.0f / cv::norm(diff));
    }

    // compute angles between all sides
    Mat cosAngles(n, n, CV_32FC1, 0.0f);
    for (int i = 0; i < n; i++)
    {
        for (int j = i + 1; j < n; j++)
        {
            const float val = std::fabs(tangentVectors[i].dot(tangentVectors[j]));
            cosAngles.at<float>(i, j) = val;
            cosAngles.at<float>(j, i) = val;
        }
    }

    // find two parallel sides to which outside corners belong
    Point maxLoc;
    cv::minMaxLoc(cosAngles, nullptr, nullptr, nullptr, &maxLoc);
    const int diffBetweenFalseLines = 3;
    if (std::abs(maxLoc.x - maxLoc.y) == diffBetweenFalseLines)
    {
        cosAngles.row(maxLoc.x).setTo(0.0f);
        cosAngles.col(maxLoc.x).setTo(0.0f);
        cosAngles.row(maxLoc.y).setTo(0.0f);
        cosAngles.col(maxLoc.y).setTo(0.0f);
        cv::minMaxLoc(cosAngles, nullptr, nullptr, nullptr, &maxLoc);
    }

    int maxIdx = std::max(maxLoc.x, maxLoc.y);
    int minIdx = std::min(maxLoc.x, maxLoc.y);
    const int bigDiff = 4;
    if (maxIdx - minIdx == bigDiff)
    {
        minIdx += n;
        std::swap(maxIdx, minIdx);
    }
    if (maxIdx - minIdx != n - bigDiff)
    {
        return;
    }

    const int outsidersSegmentIdx = (minIdx + maxIdx) / 2;
    outsideCorners.push_back(corners[outsidersSegmentIdx % n]);
    outsideCorners.push_back(corners[(outsidersSegmentIdx + 1) % n]);
}

double pointLineDistance(const Point2f& point, const Vec4f& line)
{
    const Vec3f pa(line[0], line[1], 1);
    const Vec3f pb(line[2], line[3], 1);
    const Vec3f normal = pa.cross(pb);
    return std::abs(point.x * normal[0] + point.y * normal[1] + normal[2]) /
           std::sqrt(static_cast<double>(normal[0] * normal[0] + normal[1] * normal[1]));
}

void CirclesGridClusterFinder::getSortedCorners(const std::vector<Point2f>& hull2f,
                                                const std::vector<Point2f>& patternPoints,
                                                const std::vector<Point2f>& corners,
                                                const std::vector<Point2f>& outsideCorners,
                                                std::vector<Point2f>& sortedCorners) const
{
    Point2f firstCorner = corners[0];
    if (isAsymmetricGrid)
    {
        Point2f center = std::accumulate(corners.begin(), corners.end(), Point2f(0.0f, 0.0f));
        center *= 1.0 / corners.size();
        const Point2f first = outsideCorners[0] - center;
        const Point2f second = outsideCorners[1] - center;
        // y axis is inverted in computer vision so we check > 0
        const bool isClockwise = first.x * second.y - first.y * second.x > 0;
        firstCorner = isClockwise ? outsideCorners[1] : outsideCorners[0];
    }

    std::vector<Point2f> rotatedHull = hull2f;
    std::rotate(rotatedHull.begin(), std::find(rotatedHull.begin(), rotatedHull.end(), firstCorner),
                rotatedHull.end());
    sortedCorners.clear();
    std::copy_if(rotatedHull.begin(), rotatedHull.end(), std::back_inserter(sortedCorners),
                 [&corners](const Point2f& point)
                 { return std::find(corners.begin(), corners.end(), point) != corners.end(); });
    if (isAsymmetricGrid)
    {
        return;
    }

    // Half the average distance between circles on the shorter side decides whether a point lies on an edge.
    const double dist01 = cv::norm(sortedCorners[0] - sortedCorners[1]);
    const double dist12 = cv::norm(sortedCorners[1] - sortedCorners[2]);
    const double thresh = std::min(dist01, dist12) / std::min(patternSize.width, patternSize.height) / 2;
    const Vec4f line01(sortedCorners[0].x, sortedCorners[0].y, sortedCorners[1].x, sortedCorners[1].y);
    const Vec4f line12(sortedCorners[1].x, sortedCorners[1].y, sortedCorners[2].x, sortedCorners[2].y);
    const auto circleCount01 =
        std::count_if(patternPoints.begin(), patternPoints.end(), [&line01, thresh](const Point2f& point)
                      { return pointLineDistance(point, line01) < thresh; });
    const auto circleCount12 =
        std::count_if(patternPoints.begin(), patternPoints.end(), [&line12, thresh](const Point2f& point)
                      { return pointLineDistance(point, line12) < thresh; });

    // Ensure that the edge from sortedCorners[0] to sortedCorners[1] is the pattern's width.
    if ((circleCount01 > circleCount12 && patternSize.height > patternSize.width) ||
        (circleCount01 < circleCount12 && patternSize.height < patternSize.width))
    {
        std::rotate(sortedCorners.begin(), sortedCorners.begin() + 1, sortedCorners.end());
    }
}

Point2f CirclesGridClusterFinder::idealPoint(const int row, const int col) const
{
    return isAsymmetricGrid ? Point2f((2 * col + row % 2) * squareSize, row * squareSize)
                            : Point2f(col * squareSize, row * squareSize);
}

void CirclesGridClusterFinder::rectifyPatternPoints(const std::vector<Point2f>& patternPoints,
                                                    const std::vector<Point2f>& sortedCorners,
                                                    std::vector<Point2f>& rectifiedPatternPoints) const
{
    std::vector<Point2f> idealPoints{idealPoint(0, 0), idealPoint(0, patternSize.width - 1)};
    if (isAsymmetricGrid)
    {
        idealPoints.push_back(idealPoint(1, patternSize.width - 1));
        idealPoints.push_back(idealPoint(patternSize.height - 2, patternSize.width - 1));
    }
    idealPoints.push_back(idealPoint(patternSize.height - 1, patternSize.width - 1));
    idealPoints.push_back(idealPoint(patternSize.height - 1, 0));

    const Mat homography = cv::findHomography(sortedCorners, idealPoints, 0);
    rectifiedPatternPoints.clear();
    if (homography.empty())
    {
        return;
    }
    Mat rectifiedPointsMat;
    cv::transform(patternPoints, rectifiedPointsMat, homography);
    cv::convertPointsFromHomogeneous(rectifiedPointsMat, rectifiedPatternPoints);
}

void CirclesGridClusterFinder::parsePatternPoints(const std::vector<Point2f>& patternPoints,
                                                  const std::vector<Point2f>& rectifiedPatternPoints,
                                                  std::vector<Point2f>& centers) const
{
    centers.clear();
    for (int i = 0; i < patternSize.height; i++)
    {
        for (int j = 0; j < patternSize.width; j++)
        {
            const Point2f idealPt = idealPoint(i, j);
            const auto nearest =
                std::min_element(rectifiedPatternPoints.begin(), rectifiedPatternPoints.end(),
                                 [&idealPt](const Point2f& left, const Point2f& right)
                                 {
                                     const Point2f toLeft = left - idealPt;
                                     const Point2f toRight = right - idealPt;
                                     return toLeft.dot(toLeft) < toRight.dot(toRight);
                                 });
            const Point2f offset = *nearest - idealPt;
            centers.push_back(patternPoints[std::distance(rectifiedPatternPoints.begin(), nearest)]);
            if (offset.dot(offset) > maxRectifiedDistance)
            {
                centers.clear();
                return;
            }
        }
    }
}

}  // namespace

std::vector<cv::Point2f> find_circles_grid_by_clustering(const std::vector<cv::Point2f>& points,
                                                         const BoardCircleGrid& board,
                                                         const cv::CirclesGridFinderParameters& parameters)
{
    std::vector<cv::Point2f> centers;
    CirclesGridClusterFinder(parameters, board.is_asymetric_)
        .findGrid(points, cv::Size(board.cols_, board.rows_), centers);
    return centers.empty() ? order_full_grid(points, board).value_or(std::vector<cv::Point2f>{}) : centers;
}

}  // namespace identification::circlegrid
