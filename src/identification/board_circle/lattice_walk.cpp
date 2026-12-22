#include "lattice_walk.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <iterator>
#include <limits>
#include <set>

#include <Eigen/Dense>
#include <opencv2/core.hpp>

namespace identification::circlegrid
{
namespace
{

constexpr float kMaxPredictionError = 0.35f;  // in distances to the closest visited neighbour
constexpr float kMaxPlacedError = 0.25f;      // the same, once the circles all around are placed
constexpr float kMinBasisSine = 0.5f;
constexpr std::size_t kFitCircles = 12;  // visited circles a prediction is fitted to
constexpr std::size_t kQuadraticFitCircles = 9;
constexpr int kRefitExtent = 3;  // a new circle changes predictions this many cells around it
constexpr double kRankThreshold = 1e-6;

const std::array<cv::Point, 4> kNeighbours{cv::Point(-1, 0), cv::Point(1, 0), cv::Point(0, -1), cv::Point(0, 1)};

using Predictions = std::map<cv::Point, std::optional<cv::Point2f>, CellLess>;

struct Step
{
    float error;
    cv::Point cell;
    std::size_t point_index;
};

/// The start circle, its nearest neighbour, and the nearest one in a clearly different direction.
std::optional<Walk> start_walk(const std::vector<cv::Point2f>& points, const std::size_t start)
{
    const cv::Point2f& origin = points.at(start);
    std::vector<cv::Point2f> offsets;
    offsets.reserve(points.size());
    std::transform(points.begin(), points.end(), std::back_inserter(offsets),
                   [&origin](const cv::Point2f& point) { return point - origin; });
    std::sort(offsets.begin(), offsets.end(),
              [](const cv::Point2f& left, const cv::Point2f& right) { return cv::norm(left) < cv::norm(right); });
    if (offsets.size() < 3)
    {
        return std::nullopt;
    }
    const cv::Point2f first = offsets.at(1);  // offsets.front() is the start itself
    const auto second =
        std::find_if(offsets.begin() + 2, offsets.end(), [&first](const cv::Point2f& offset)
                     { return std::abs(first.cross(offset)) > kMinBasisSine * cv::norm(first) * cv::norm(offset); });
    if (second == offsets.end())
    {
        return std::nullopt;
    }
    return Walk{{{cv::Point(0, 0), start},
                 {cv::Point(1, 0), find_nearest(points, origin + first).point_index},
                 {cv::Point(0, 1), find_nearest(points, origin + *second).point_index}},
                first.cross(*second) > 0.f};
}

std::vector<std::pair<cv::Point, std::size_t>> closest_visited(const PointAt& point_at, const cv::Point& cell)
{
    std::vector<std::pair<cv::Point, std::size_t>> visited;
    visited.reserve(point_at.size());
    std::copy_if(point_at.begin(), point_at.end(), std::back_inserter(visited),
                 [&cell](const auto& entry) { return entry.first != cell; });
    std::vector<std::pair<cv::Point, std::size_t>> closest(std::min(kFitCircles, visited.size()));
    std::partial_sort_copy(visited.begin(), visited.end(), closest.begin(), closest.end(),
                           [&cell](const auto& left, const auto& right)
                           {
                               const cv::Point left_offset = left.first - cell;
                               const cv::Point right_offset = right.first - cell;
                               return left_offset.dot(left_offset) < right_offset.dot(right_offset);
                           });
    return closest;
}

void add_missing_predictions(Predictions& predictions, const std::vector<cv::Point2f>& points, const PointAt& point_at)
{
    for (const auto& [cell, point_index] : point_at)
    {
        for (const cv::Point& offset : kNeighbours)
        {
            const cv::Point target = cell + offset;
            if (!point_at.contains(target) && !predictions.contains(target))
            {
                predictions.emplace(target, predict_cell(points, point_at, target));
            }
        }
    }
}

std::optional<Step> find_best_step(const Predictions& predictions, const std::vector<cv::Point2f>& points,
                                   const PointAt& point_at, const std::set<std::size_t>& visited)
{
    std::optional<Step> best;
    for (const auto& [cell, predicted] : predictions)
    {
        if (!predicted)
        {
            continue;
        }
        const Nearest nearest = find_nearest(points, *predicted);
        if (visited.contains(nearest.point_index))
        {
            continue;
        }
        const float error =
            nearest.distance / distance_to_neighbours(points, point_at, cell, points.at(nearest.point_index));
        if (error < kMaxPredictionError && (!best || error < best->error))
        {
            best = Step{error, cell, nearest.point_index};
        }
    }
    return best;
}

}  // namespace

Nearest find_nearest(const std::vector<cv::Point2f>& points, const cv::Point2f& position)
{
    const auto nearest =
        std::min_element(points.begin(), points.end(), [&position](const cv::Point2f& left, const cv::Point2f& right)
                         { return cv::norm(left - position) < cv::norm(right - position); });
    return {static_cast<std::size_t>(std::distance(points.begin(), nearest)),
            static_cast<float>(cv::norm(*nearest - position))};
}

std::optional<cv::Point2f> predict_cell(const std::vector<cv::Point2f>& points, const PointAt& point_at,
                                        const cv::Point& cell)
{
    const auto closest = closest_visited(point_at, cell);
    const Eigen::Index count = static_cast<Eigen::Index>(closest.size());
    Eigen::MatrixXd terms(count, 6);
    Eigen::MatrixX2d positions(count, 2);
    for (Eigen::Index row = 0; row < count; ++row)
    {
        const auto& [visited, point_index] = closest.at(row);
        const cv::Point2d offset = visited - cell;
        const double weight = 1.0 / cv::norm(offset);
        terms.row(row) << 1.0, offset.x, offset.y, offset.x * offset.x, offset.x * offset.y, offset.y * offset.y;
        terms.row(row) *= weight;
        positions.row(row) << points.at(point_index).x * weight, points.at(point_index).y * weight;
    }

    for (const int term_count : {6, 3})
    {
        if (count < term_count || (term_count == 6 && closest.size() < kQuadraticFitCircles))
        {
            continue;
        }
        Eigen::ColPivHouseholderQR<Eigen::MatrixXd> solver;
        solver.setThreshold(kRankThreshold);
        solver.compute(terms.leftCols(term_count));
        if (solver.rank() == term_count)
        {
            const Eigen::MatrixXd surface = solver.solve(positions);
            return cv::Point2f(static_cast<float>(surface(0, 0)), static_cast<float>(surface(0, 1)));
        }
    }
    return std::nullopt;
}

float distance_to_neighbours(const std::vector<cv::Point2f>& points, const PointAt& point_at, const cv::Point& cell,
                             const cv::Point2f& position)
{
    float closest = std::numeric_limits<float>::max();
    for (const cv::Point& offset : kNeighbours)
    {
        const auto neighbour = point_at.find(cell + offset);
        if (neighbour != point_at.end())
        {
            closest = std::min(closest, static_cast<float>(cv::norm(position - points.at(neighbour->second))));
        }
    }
    return closest;
}

std::optional<Walk> walk_lattice(const std::vector<cv::Point2f>& points, const std::size_t start)
{
    std::optional<Walk> walk = start_walk(points, start);
    if (!walk)
    {
        return std::nullopt;
    }
    std::set<std::size_t> visited;
    for (const auto& [cell, point_index] : walk->point_at)
    {
        visited.insert(point_index);
    }

    Predictions predictions;
    add_missing_predictions(predictions, points, walk->point_at);
    while (const std::optional<Step> step = find_best_step(predictions, points, walk->point_at, visited))
    {
        walk->point_at.emplace(step->cell, step->point_index);
        visited.insert(step->point_index);
        std::erase_if(predictions,
                      [&step](const auto& prediction)
                      {
                          const cv::Point offset = prediction.first - step->cell;
                          return std::max(std::abs(offset.x), std::abs(offset.y)) <= kRefitExtent;
                      });
        add_missing_predictions(predictions, points, walk->point_at);
    }
    return walk;
}

void drop_misplaced(const std::vector<cv::Point2f>& points, PointAt& point_at)
{
    while (point_at.size() > kFitCircles)
    {
        float worst_error = kMaxPlacedError;
        auto worst = point_at.end();
        for (auto entry = point_at.begin(); entry != point_at.end(); ++entry)
        {
            const cv::Point2f& point = points.at(entry->second);
            const std::optional<cv::Point2f> predicted = predict_cell(points, point_at, entry->first);
            const float error = predicted ? static_cast<float>(cv::norm(point - *predicted)) /
                                                distance_to_neighbours(points, point_at, entry->first, point)
                                          : 0.f;
            if (error > worst_error)
            {
                worst_error = error;
                worst = entry;
            }
        }
        if (worst == point_at.end())
        {
            return;
        }
        point_at.erase(worst);
    }
}

}  // namespace identification::circlegrid
