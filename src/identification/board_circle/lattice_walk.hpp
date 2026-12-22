#pragma once

#include <map>
#include <optional>
#include <utility>
#include <vector>

#include <opencv2/core.hpp>

namespace identification::circlegrid
{

struct CellLess
{
    bool operator()(const cv::Point& left, const cv::Point& right) const
    {
        return std::pair(left.x, left.y) < std::pair(right.x, right.y);
    }
};

/// Index of the circle at each visited cell. Cells count steps along two lattice directions from the start circle.
using PointAt = std::map<cv::Point, std::size_t, CellLess>;

struct Walk
{
    PointAt point_at;
    bool is_clockwise;  // the second lattice direction lies clockwise of the first, as seen in the image
};

struct Nearest
{
    std::size_t point_index;
    float distance;
};

Nearest find_nearest(const std::vector<cv::Point2f>& points, const cv::Point2f& position);

/// \brief Give circles of a grid relative positions, without assuming straight rows.
///
/// Steps from circle to neighbouring circle, predicting each from the circles already visited around it, so lens
/// distortion that bends the grid does not matter. Circles that no prediction reaches are left out.
///
/// \param points detected circle centres, in pixels
/// \param start  circle to start from; its two nearest neighbours must be detected
std::optional<Walk> walk_lattice(const std::vector<cv::Point2f>& points, std::size_t start);

/// Position of a cell, in pixels, from a surface fitted to the closest visited circles other than its own.
std::optional<cv::Point2f> predict_cell(const std::vector<cv::Point2f>& points, const PointAt& point_at,
                                        const cv::Point& cell);

/// Remove, worst first, circles that lie away from where the circles around them predict their cell.
void drop_misplaced(const std::vector<cv::Point2f>& points, PointAt& point_at);

/// Distance, in pixels, from a position to the closest circle in a cell next to `cell`.
float distance_to_neighbours(const std::vector<cv::Point2f>& points, const PointAt& point_at, const cv::Point& cell,
                             const cv::Point2f& position);

}  // namespace identification::circlegrid
