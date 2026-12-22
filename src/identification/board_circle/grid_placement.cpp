#include "grid_placement.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <iterator>
#include <limits>
#include <numeric>
#include <set>

#include <opencv2/core.hpp>

#include "board_view.hpp"
#include "lattice_walk.hpp"

namespace identification::circlegrid
{
namespace
{

constexpr int kMaxBasisExtent = 3;  // longest grid offset, in half columns or rows, a walk's direction may span
constexpr int kCellArea = 2;        // half columns times rows per circle
constexpr float kGoodWalkShare = 0.9f;
constexpr int kMaxStarts = 6;
constexpr std::size_t kMaxBases = 5;
constexpr int kMaxOffBoard = 3;     // circles on the grid but off the board
constexpr int kOffBoardWeight = 4;  // such a circle, in positions in view without a circle
constexpr int kClearlyFewer = 4;    // positions without a circle by which one place beats another
constexpr float kMaxUnexplainedShare = 0.1f;  // of the circles, that a place may leave beyond kClearlyFewer
constexpr float kMaxUnexplainedShareExpected = 0.5f;  // the same, for a place the frame before supports
constexpr int kMaxOffBoardIncomplete = 1;  // circles off the board, for a place with many positions left empty
constexpr float kMaxExpectedOffset = 0.6f;    // median distance to the expected positions, in circle spacings
constexpr float kClearlyCloser = 0.6f;        // ratio of that distance between the best and the next place
constexpr std::size_t kMinExpected = 8;
constexpr float kMaxFollowedOffset = 0.3f;  // from its expected position to a followed circle, in circle spacings
constexpr std::size_t kMinFollowed = 4;
constexpr float kMinFollowedShare = 0.75f;  // of the circles seen

/// The walk's two directions as grid offsets, in half columns and rows.
struct Basis
{
    cv::Point first;
    cv::Point second;

    cv::Point operator()(const cv::Point& cell) const { return cell.x * first + cell.y * second; }
};

/// A quarter-turn count and a shift that take grid positions onto the board.
struct Placement
{
    int quarter_turns;
    cv::Point shift;
    int off_board;    // circles on the grid but off the board
    int unexplained;  // board positions in view without a circle, plus circles off the board, weighted
    float offset;     // median distance to the expected positions, in circle spacings
};

cv::Point turn(const cv::Point& position, const int quarter_turns)
{
    switch (quarter_turns)
    {
        case 1:
            return {-position.y, position.x};
        case 2:
            return {-position.x, -position.y};
        case 3:
            return {position.y, -position.x};
        default:
            return position;
    }
}

std::optional<int> id_at(const cv::Point& position, const BoardCircleGrid& board)
{
    if (position.y < 0 || position.y >= board.rows_)
    {
        return std::nullopt;
    }
    const int half_cols = position.x - position.y % 2;
    if (half_cols < 0 || half_cols % 2 != 0 || half_cols / 2 >= board.cols_)
    {
        return std::nullopt;
    }
    return position.y * board.cols_ + half_cols / 2;
}

cv::Point position_of(const int id, const BoardCircleGrid& board)
{
    const int row = id / board.cols_;
    return {2 * (id % board.cols_) + row % 2, row};
}

/// The position closest to the mean of all.
cv::Point middle_of(const std::set<cv::Point, CellLess>& positions)
{
    const cv::Point sum = std::accumulate(positions.begin(), positions.end(), cv::Point(0, 0));
    const cv::Point2d mean = cv::Point2d(sum) / static_cast<double>(positions.size());
    return *std::min_element(positions.begin(), positions.end(), [&mean](const cv::Point& left, const cv::Point& right)
                             { return cv::norm(cv::Point2d(left) - mean) < cv::norm(cv::Point2d(right) - mean); });
}

/// Every pair of grid offsets the walk's directions may stand for, the shortest first.
std::vector<Basis> find_bases(const bool is_clockwise)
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
    const int signed_area = is_clockwise ? kCellArea : -kCellArea;
    std::vector<Basis> bases;
    for (const cv::Point& first : offsets)
    {
        for (const cv::Point& second : offsets)
        {
            if (first.cross(second) == signed_area)
            {
                bases.push_back({first, second});
            }
        }
    }
    std::stable_sort(bases.begin(), bases.end(),
                     [](const Basis& left, const Basis& right)
                     {
                         return left.first.dot(left.first) + left.second.dot(left.second) <
                                right.first.dot(right.first) + right.second.dot(right.second);
                     });
    return bases;
}

std::vector<std::vector<cv::Point2f>> order_on_board(const std::vector<cv::Point2f>& points, const Walk& walk,
                                                     const BoardCircleGrid& board)
{
    std::vector<std::vector<cv::Point2f>> orders;
    for (const Basis& basis : find_bases(walk.is_clockwise))
    {
        cv::Point low(std::numeric_limits<int>::max(), std::numeric_limits<int>::max());
        for (const auto& [cell, point_index] : walk.point_at)
        {
            const cv::Point position = basis(cell);
            low = cv::Point(std::min(low.x, position.x), std::min(low.y, position.y));
        }
        std::vector<cv::Point2f> centres(walk.point_at.size());
        const bool is_whole_board = std::all_of(walk.point_at.begin(), walk.point_at.end(),
                                                [&centres, &points, &basis, &low, &board](const auto& entry)
                                                {
                                                    const std::optional<int> id =
                                                        id_at(basis(entry.first) - low, board);
                                                    if (id)
                                                    {
                                                        centres.at(*id) = points.at(entry.second);
                                                    }
                                                    return id.has_value();
                                                });
        if (is_whole_board)
        {
            orders.push_back(std::move(centres));
        }
    }
    return orders;
}

std::optional<Walk> find_longest_walk(const std::vector<cv::Point2f>& points)
{
    const cv::Scalar mean = cv::mean(points);
    const cv::Point2f centre(static_cast<float>(mean[0]), static_cast<float>(mean[1]));
    std::vector<std::size_t> starts(points.size());
    std::iota(starts.begin(), starts.end(), 0);
    std::sort(starts.begin(), starts.end(), [&points, &centre](const std::size_t left, const std::size_t right)
              { return cv::norm(points.at(left) - centre) < cv::norm(points.at(right) - centre); });
    starts.resize(std::min<std::size_t>(starts.size(), kMaxStarts));

    std::optional<Walk> longest;
    for (const std::size_t start : starts)
    {
        const std::optional<Walk> walk = walk_lattice(points, start);
        if (walk && (!longest || walk->point_at.size() > longest->point_at.size()))
        {
            longest = walk;
        }
        if (longest && longest->point_at.size() >= kGoodWalkShare * points.size())
        {
            break;
        }
    }
    if (longest)
    {
        drop_misplaced(points, longest->point_at);
    }
    return longest;
}

bool is_turned(const Basis& basis, const Basis& other)
{
    const std::array<int, 3> turns{1, 2, 3};
    return std::any_of(turns.begin(), turns.end(), [&basis, &other](const int quarter_turns)
                       { return turn(other.first, quarter_turns) == basis.first &&
                                turn(other.second, quarter_turns) == basis.second; });
}

/// Grid positions of the walked circles, one set per meaning the walk's directions may have, the likeliest first.
std::vector<std::vector<std::optional<cv::Point>>> positions_of_walk(const Walk& walk, const std::size_t point_count)
{
    std::vector<Basis> bases;
    for (const Basis& basis : find_bases(walk.is_clockwise))
    {
        if (bases.size() < kMaxBases && std::none_of(bases.begin(), bases.end(), [&basis](const Basis& earlier)
                                                     { return is_turned(basis, earlier); }))
        {
            bases.push_back(basis);
        }
    }
    std::vector<std::vector<std::optional<cv::Point>>> sets;
    for (const Basis& basis : bases)
    {
        std::vector<std::optional<cv::Point>>& positions = sets.emplace_back(point_count);
        for (const auto& [cell, point_index] : walk.point_at)
        {
            positions.at(point_index) = basis(cell);
        }
    }
    return sets;
}

/// Median distance, in circle spacings, between the circles and where their ids are expected.
float expected_offset(const std::vector<cv::Point2f>& points, const std::vector<int>& ids,
                      const std::vector<std::optional<cv::Point2f>>& expected)
{
    std::vector<float> offsets;
    for (std::size_t point_index = 0; point_index < points.size(); ++point_index)
    {
        const int id = ids.at(point_index);
        if (id < 0 || static_cast<std::size_t>(id) >= expected.size() || !expected.at(id))
        {
            continue;
        }
        float spacing = std::numeric_limits<float>::max();
        for (std::size_t other = 0; other < points.size(); ++other)
        {
            if (other != point_index)
            {
                spacing = std::min(spacing, static_cast<float>(cv::norm(points.at(other) - points.at(point_index))));
            }
        }
        offsets.push_back(static_cast<float>(cv::norm(points.at(point_index) - *expected.at(id))) / spacing);
    }
    if (offsets.size() < kMinExpected)
    {
        return std::numeric_limits<float>::max();
    }
    const auto middle = offsets.begin() + static_cast<std::ptrdiff_t>(offsets.size() / 2);
    std::nth_element(offsets.begin(), middle, offsets.end());
    return *middle;
}

int max_unexplained_of(const std::size_t point_count, const float share)
{
    return kClearlyFewer + static_cast<int>(share * static_cast<float>(point_count));
}

std::vector<int> place(const SeenGrid& grid, const Placement& placement, const BoardCircleGrid& board)
{
    std::vector<int> ids;
    ids.reserve(grid.positions.size());
    std::transform(grid.positions.begin(), grid.positions.end(), std::back_inserter(ids),
                   [&placement, &board](const std::optional<cv::Point>& position)
                   {
                       return position ? id_at(turn(*position, placement.quarter_turns) + placement.shift, board)
                                             .value_or(-1)
                                       : -1;
                   });
    return ids;
}

/// Every place that keeps the grid's circles on the board, but for a few.
std::vector<Placement> find_placements(const SeenGrid& grid, const BoardCircleGrid& board, const cv::Size& image_size)
{
    std::set<cv::Point, CellLess> taken;
    for (const std::optional<cv::Point>& position : grid.positions)
    {
        if (position)
        {
            taken.insert(*position);
        }
    }
    const cv::Point anchor = middle_of(taken);
    std::map<cv::Point, bool, CellLess> in_view;
    std::vector<Placement> placements;
    for (int quarter_turns = 0; quarter_turns < 4; ++quarter_turns)
    {
        for (int anchor_id = 0; anchor_id < board.rows_ * board.cols_; ++anchor_id)
        {
            const cv::Point shift = position_of(anchor_id, board) - turn(anchor, quarter_turns);
            const auto off_board =
                std::count_if(taken.begin(), taken.end(), [&board, &shift, quarter_turns](const cv::Point& position)
                              { return !id_at(turn(position, quarter_turns) + shift, board); });
            if (off_board > kMaxOffBoard)
            {
                continue;
            }
            int unexplained = kOffBoardWeight * static_cast<int>(off_board);
            for (int id = 0; id < board.rows_ * board.cols_; ++id)
            {
                const cv::Point position = turn(position_of(id, board) - shift, (4 - quarter_turns) % 4);
                if (taken.contains(position))
                {
                    continue;
                }
                const auto [entry, is_new] = in_view.try_emplace(position, false);
                if (is_new)
                {
                    entry->second = is_in_view(grid.view, position, image_size);
                }
                unexplained += entry->second;
            }
            placements.push_back({quarter_turns, shift, static_cast<int>(off_board), unexplained, 0.f});
        }
    }
    return placements;
}

/// Whether the circles off the board may be stray ones: they are few, or the board is complete without them.
bool may_be_strays(const Placement& placement)
{
    const int empty = placement.unexplained - kOffBoardWeight * placement.off_board;
    return placement.off_board <= kMaxOffBoardIncomplete || empty < kClearlyFewer;
}

/// The place leaving clearly the least unexplained, or among near equals the one closest to the expected positions.
std::optional<Placement> choose_placement(std::vector<Placement> placements, const SeenGrid& grid,
                                          const std::vector<cv::Point2f>& points, const BoardCircleGrid& board,
                                          const std::vector<std::optional<cv::Point2f>>& expected)
{
    const int fewest = std::min_element(placements.begin(), placements.end(),
                                        [](const Placement& left, const Placement& right)
                                        { return left.unexplained < right.unexplained; })
                           ->unexplained;
    std::erase_if(placements, [fewest](const Placement& placement)
                  { return placement.unexplained >= fewest + kClearlyFewer; });
    if (placements.size() == 1 && fewest <= max_unexplained_of(points.size(), kMaxUnexplainedShare))
    {
        return placements.front();
    }
    std::erase_if(placements, [](const Placement& placement) { return !may_be_strays(placement); });
    if (placements.empty())
    {
        return std::nullopt;
    }
    for (Placement& placement : placements)
    {
        placement.offset = expected_offset(points, place(grid, placement, board), expected);
    }
    std::sort(placements.begin(), placements.end(),
              [](const Placement& left, const Placement& right) { return left.offset < right.offset; });
    if (placements.front().offset < kMaxExpectedOffset &&
        (placements.size() == 1 || placements.front().offset < kClearlyCloser * placements.at(1).offset))
    {
        return placements.front();
    }
    return std::nullopt;
}

/// The board position expected closest to each circle, when no other circle is closer to it.
std::vector<std::optional<cv::Point>> positions_of_nearest(const std::vector<cv::Point2f>& points,
                                                           const std::vector<std::optional<cv::Point2f>>& expected,
                                                           const BoardCircleGrid& board)
{
    std::vector<std::optional<cv::Point>> positions(points.size());
    std::vector<float> distances(points.size(), std::numeric_limits<float>::max());
    for (std::size_t id = 0; id < expected.size(); ++id)
    {
        if (!expected.at(id))
        {
            continue;
        }
        const Nearest nearest = find_nearest(points, *expected.at(id));
        if (nearest.distance < distances.at(nearest.point_index))
        {
            distances.at(nearest.point_index) = nearest.distance;
            positions.at(nearest.point_index) = position_of(static_cast<int>(id), board);
        }
    }
    return positions;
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
    const cv::Scalar mean = cv::mean(points);
    const cv::Point2f centre(static_cast<float>(mean[0]), static_cast<float>(mean[1]));
    const std::optional<Walk> walk = walk_lattice(points, find_nearest(points, centre).point_index);
    if (!walk || walk->point_at.size() != total)
    {
        return std::nullopt;
    }
    const std::vector<std::vector<cv::Point2f>> orders = order_on_board(points, *walk, board);
    if (orders.empty())
    {
        return std::nullopt;
    }
    const std::size_t row_end = board.cols_ - 1;
    return *std::min_element(orders.begin(), orders.end(), [row_end](const auto& left, const auto& right)
                             { return left.at(row_end).x - left.front().x < right.at(row_end).x - right.front().x; });
}

std::optional<std::vector<int>> identify_partial_grid(const std::vector<cv::Point2f>& points,
                                                      const BoardCircleGrid& board, const cv::Size& image_size,
                                                      const std::vector<std::optional<cv::Point2f>>& expected)
{
    const std::size_t min_circles = 1 + std::max(board.rows_, board.cols_);
    if (!board.is_asymetric_ || points.size() < min_circles)
    {
        return std::nullopt;
    }
    const std::optional<Walk> walk = find_longest_walk(points);
    std::vector<std::vector<std::optional<cv::Point>>> starting_sets;
    if (walk && walk->point_at.size() >= min_circles)
    {
        starting_sets = positions_of_walk(*walk, points.size());
    }
    starting_sets.push_back(positions_of_nearest(points, expected, board));

    const int max_unexplained = max_unexplained_of(points.size(), kMaxUnexplainedShareExpected);
    for (const std::vector<std::optional<cv::Point>>& starting : starting_sets)
    {
        const std::optional<SeenGrid> grid = see_grid(points, starting, image_size);
        if (!grid)
        {
            continue;
        }
        std::vector<Placement> placements = find_placements(*grid, board, image_size);
        std::erase_if(placements, [max_unexplained](const Placement& placement)
                      { return placement.unexplained > max_unexplained; });
        if (!placements.empty())
        {
            const std::optional<Placement> placement =
                choose_placement(std::move(placements), *grid, points, board, expected);
            return placement ? std::optional(place(*grid, *placement, board)) : std::nullopt;
        }
    }
    return std::nullopt;
}

std::optional<std::vector<int>> confirm_ids(const std::vector<cv::Point2f>& points, const std::vector<int>& ids,
                                            const BoardCircleGrid& board, const cv::Size& image_size)
{
    std::vector<std::optional<cv::Point>> positions;
    positions.reserve(ids.size());
    std::transform(ids.begin(), ids.end(), std::back_inserter(positions), [&board](const int id)
                   { return id < 0 ? std::nullopt : std::optional(position_of(id, board)); });
    const std::optional<SeenGrid> grid = see_grid(points, positions, image_size);
    if (!grid)
    {
        return std::nullopt;
    }
    const std::vector<Placement> placements = find_placements(*grid, board, image_size);
    const auto as_given = std::find_if(placements.begin(), placements.end(), [](const Placement& placement)
                                       { return placement.quarter_turns == 0 && placement.shift == cv::Point(0, 0); });
    if (as_given == placements.end() || !may_be_strays(*as_given) ||
        as_given->unexplained > max_unexplained_of(points.size(), kMaxUnexplainedShareExpected))
    {
        return std::nullopt;
    }
    const bool is_clearly_beaten =
        std::any_of(placements.begin(), placements.end(), [&as_given](const Placement& placement)
                    { return placement.unexplained + kClearlyFewer <= as_given->unexplained; });
    if (as_given->off_board > kMaxOffBoardIncomplete && is_clearly_beaten)
    {
        return std::nullopt;
    }
    return place(*grid, *as_given, board);
}

std::vector<std::optional<cv::Point2f>> follow_board(const std::vector<cv::Point2f>& points,
                                                     const std::vector<std::optional<cv::Point2f>>& expected)
{
    std::vector<std::optional<cv::Point2f>> followed(expected.size());
    std::vector<float> col_offsets;
    std::vector<float> row_offsets;
    for (std::size_t id = 0; id < expected.size() && !points.empty(); ++id)
    {
        if (!expected.at(id))
        {
            continue;
        }
        float spacing = std::numeric_limits<float>::max();
        for (std::size_t other = 0; other < expected.size(); ++other)
        {
            if (expected.at(other) && other != id)
            {
                spacing = std::min(spacing, static_cast<float>(cv::norm(*expected.at(other) - *expected.at(id))));
            }
        }
        const Nearest nearest = find_nearest(points, *expected.at(id));
        if (nearest.distance < kMaxFollowedOffset * spacing)
        {
            followed.at(id) = points.at(nearest.point_index);
            col_offsets.push_back(followed.at(id)->x - expected.at(id)->x);
            row_offsets.push_back(followed.at(id)->y - expected.at(id)->y);
        }
    }
    if (col_offsets.size() < kMinFollowed || col_offsets.size() < kMinFollowedShare * points.size())
    {
        return {};
    }
    const auto middle = static_cast<std::ptrdiff_t>(col_offsets.size() / 2);
    std::nth_element(col_offsets.begin(), col_offsets.begin() + middle, col_offsets.end());
    std::nth_element(row_offsets.begin(), row_offsets.begin() + middle, row_offsets.end());
    const cv::Point2f motion(col_offsets.at(middle), row_offsets.at(middle));
    std::transform(expected.begin(), expected.end(), followed.begin(), followed.begin(),
                   [&motion](const std::optional<cv::Point2f>& position, const std::optional<cv::Point2f>& circle)
                   { return circle || !position ? circle : std::optional(*position + motion); });
    return followed;
}

}  // namespace identification::circlegrid
