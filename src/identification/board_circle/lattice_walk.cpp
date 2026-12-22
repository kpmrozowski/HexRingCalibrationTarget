#include "lattice_walk.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <iterator>
#include <limits>
#include <map>
#include <set>
#include <utility>

#include <Eigen/Dense>
#include <opencv2/core.hpp>

namespace identification::circlegrid
{
namespace
{

constexpr float kMaxPredictionError = 0.35f;  // in distances to the closest visited neighbour
constexpr float kMinBasisSine = 0.5f;
constexpr int kMaxBasisExtent = 3;       // longest board offset, in half columns or rows, a first step may span
constexpr int kCellArea = 2;             // half columns times rows per circle
constexpr std::size_t kFitCircles = 12;  // visited circles a prediction is fitted to
constexpr std::size_t kQuadraticFitCircles = 9;
constexpr int kRefitExtent = 3;  // a new circle changes predictions this many cells around it
constexpr double kRankThreshold = 1e-6;

const std::array<cv::Point, 4> kNeighbours{cv::Point(-1, 0), cv::Point(1, 0), cv::Point(0, -1), cv::Point(0, 1)};

struct CellLess
{
    bool operator()(const cv::Point& left, const cv::Point& right) const
    {
        return std::pair(left.x, left.y) < std::pair(right.x, right.y);
    }
};

using PointAt = std::map<cv::Point, std::size_t, CellLess>;
using Predictions = std::map<cv::Point, std::optional<cv::Point2f>, CellLess>;

struct Walk
{
    PointAt point_at;
    bool is_clockwise;
};

struct Nearest
{
    std::size_t point_index;
    float distance;
};

struct Step
{
    float error;
    cv::Point cell;
    std::size_t point_index;
};

Nearest find_nearest(const std::vector<cv::Point2f>& points, const cv::Point2f& position)
{
    const auto nearest = std::min_element(points.begin(), points.end(),
                                          [&position](const cv::Point2f& left, const cv::Point2f& right)
                                          { return cv::norm(left - position) < cv::norm(right - position); });
    return {static_cast<std::size_t>(std::distance(points.begin(), nearest)),
            static_cast<float>(cv::norm(*nearest - position))};
}

/// The start circle, its nearest neighbour, and the nearest one in a clearly different direction.
std::optional<Walk> start_walk(const std::vector<cv::Point2f>& points)
{
    const cv::Scalar mean = cv::mean(points);
    const std::size_t start =
        find_nearest(points, cv::Point2f(static_cast<float>(mean[0]), static_cast<float>(mean[1]))).point_index;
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
    const auto second = std::find_if(offsets.begin() + 2, offsets.end(),
                                     [&first](const cv::Point2f& offset)
                                     {
                                         return std::abs(first.cross(offset)) >
                                                kMinBasisSine * cv::norm(first) * cv::norm(offset);
                                     });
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
    std::vector<std::pair<cv::Point, std::size_t>> closest(std::min(kFitCircles, point_at.size()));
    std::partial_sort_copy(point_at.begin(), point_at.end(), closest.begin(), closest.end(),
                           [&cell](const auto& left, const auto& right)
                           {
                               const cv::Point left_offset = left.first - cell;
                               const cv::Point right_offset = right.first - cell;
                               return left_offset.dot(left_offset) < right_offset.dot(right_offset);
                           });
    return closest;
}

/// Position of an unvisited cell, from a surface fitted to the closest visited circles.
std::optional<cv::Point2f> predict(const std::vector<cv::Point2f>& points, const PointAt& point_at,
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
        if (term_count == 6 && closest.size() < kQuadraticFitCircles)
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

float closest_neighbour_distance(const std::vector<cv::Point2f>& points, const PointAt& point_at, const Step& step)
{
    float closest = std::numeric_limits<float>::max();
    for (const cv::Point& offset : kNeighbours)
    {
        const auto neighbour = point_at.find(step.cell + offset);
        if (neighbour != point_at.end())
        {
            const cv::Point2f difference = points.at(step.point_index) - points.at(neighbour->second);
            closest = std::min(closest, static_cast<float>(cv::norm(difference)));
        }
    }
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
                predictions.emplace(target, predict(points, point_at, target));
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
        Step step{0.f, cell, nearest.point_index};
        step.error = nearest.distance / closest_neighbour_distance(points, point_at, step);
        if (step.error < kMaxPredictionError && (!best || step.error < best->error))
        {
            best = step;
        }
    }
    return best;
}

std::optional<Walk> walk_lattice(const std::vector<cv::Point2f>& points)
{
    std::optional<Walk> walk = start_walk(points);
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

std::vector<cv::Point> board_offsets()
{
    std::vector<cv::Point> offsets;
    for (int rows = -kMaxBasisExtent; rows <= kMaxBasisExtent; ++rows)
    {
        for (int half_cols = -kMaxBasisExtent; half_cols <= kMaxBasisExtent; ++half_cols)
        {
            if ((rows + half_cols) % 2 == 0)
            {
                offsets.emplace_back(half_cols, rows);
            }
        }
    }
    return offsets;
}

/// Centres in id order when `first` and `second` as board offsets of the walk's steps place every circle on the board.
std::optional<std::vector<cv::Point2f>> place_on_board(const std::vector<cv::Point2f>& points, const Walk& walk,
                                                       const BoardCircleGrid& board, const cv::Point& first,
                                                       const cv::Point& second)
{
    std::vector<std::pair<cv::Point, std::size_t>> placed;
    placed.reserve(walk.point_at.size());
    std::transform(walk.point_at.begin(), walk.point_at.end(), std::back_inserter(placed),
                   [&first, &second](const auto& entry)
                   { return std::pair{entry.first.x * first + entry.first.y * second, entry.second}; });
    cv::Point low = placed.front().first;
    for (const auto& [position, point_index] : placed)
    {
        low = cv::Point(std::min(low.x, position.x), std::min(low.y, position.y));
    }

    std::vector<cv::Point2f> centres(placed.size());
    for (const auto& [position, point_index] : placed)
    {
        const cv::Point shifted = position - low;
        const int half_cols = shifted.x - shifted.y % 2;
        if (shifted.y >= board.rows_ || half_cols < 0 || half_cols % 2 != 0 || half_cols / 2 >= board.cols_)
        {
            return std::nullopt;
        }
        centres.at(shifted.y * board.cols_ + half_cols / 2) = points.at(point_index);
    }
    return centres;
}

}  // namespace

std::optional<std::vector<cv::Point2f>> order_full_grid(const std::vector<cv::Point2f>& points,
                                                        const BoardCircleGrid& board)
{
    const std::size_t total = static_cast<std::size_t>(board.rows_) * board.cols_;
    if (!board.is_asymetric_ || points.size() < total)
    {
        return std::nullopt;
    }
    const std::optional<Walk> walk = walk_lattice(points);
    if (!walk || walk->point_at.size() != total)
    {
        return std::nullopt;
    }

    const int signed_area = walk->is_clockwise ? kCellArea : -kCellArea;
    const std::vector<cv::Point> offsets = board_offsets();
    std::optional<std::vector<cv::Point2f>> best;
    float best_row_direction = std::numeric_limits<float>::max();
    for (const cv::Point& first : offsets)
    {
        for (const cv::Point& second : offsets)
        {
            if (first.cross(second) != signed_area)
            {
                continue;
            }
            const auto centres = place_on_board(points, *walk, board, first, second);
            if (!centres)
            {
                continue;
            }
            const float row_direction = centres->at(board.cols_ - 1).x - centres->front().x;
            if (row_direction < best_row_direction)
            {
                best = centres;
                best_row_direction = row_direction;
            }
        }
    }
    return best;
}

}  // namespace identification::circlegrid
