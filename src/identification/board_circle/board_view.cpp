#include "board_view.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <iterator>
#include <limits>

#include <Eigen/Dense>
#include <opencv2/calib3d.hpp>
#include <opencv2/core.hpp>
#include <opencv2/core/eigen.hpp>

namespace identification::circlegrid
{
namespace
{

constexpr std::array<double, 5> kFocalGuesses{0.45, 0.6, 0.9, 1.5, 3.0};  // in image half diagonals
constexpr double kMinFocal = 0.3;                                         // the same
constexpr double kMaxFocal = 8.0;                                         // the same
constexpr double kMaxDistortion = 1.0;
constexpr double kMaxInitialAngle = 1.2;  // rays further off the lens axis are left out of the first pose, in radians
constexpr double kInitialInlierDistance = 0.05;  // on the plane at unit depth
constexpr int kMaxIterations = 40;
constexpr double kOutlierPixels = 2.0;  // residual beyond which a circle loses weight
constexpr double kGoodCostPerCircle = 0.7;  // below which no other focal length is tried; about 2 pixels off
constexpr double kCentreSpread = 0.02;  // how far the lens centre tends to lie from the image's, in half diagonals
constexpr int kCorrectionRounds = 3;
constexpr int kPatchMargin = 6;            // positions tried around the starting ones
constexpr float kMaxMatchDistance = 0.3f;  // in distances to the closest other position
constexpr float kMaxMedianError = 0.08f;
constexpr float kViewMargin = 0.75f;  // from the image border, in circle spacings, where a circle must be seen
constexpr std::size_t kMinCircles = 8;
constexpr double kMinDepth = 1e-3;

using Parameters = PlaneView::Parameters;
using NormalMatrix = Eigen::Matrix<double, PlaneView::kParameterCount, PlaneView::kParameterCount>;

struct Lens
{
    cv::Matx33d camera;
    cv::Vec4d distortion;
};

Lens lens_of(const Parameters& parameters, const cv::Size& image_size)
{
    return {cv::Matx33d(parameters(0), 0.0, 0.5 * image_size.width + parameters(2), 0.0, parameters(0),
                        0.5 * image_size.height + parameters(3), 0.0, 0.0, 1.0),
            cv::Vec4d(parameters(1), 0.0, 0.0, 0.0)};
}

cv::Vec3d rotation_of(const Parameters& parameters)
{
    constexpr int kFirst = PlaneView::kLensCount;
    return {parameters(kFirst), parameters(kFirst + 1), parameters(kFirst + 2)};
}

cv::Vec3d translation_of(const Parameters& parameters)
{
    constexpr int kFirst = PlaneView::kLensCount + 3;
    return {parameters(kFirst), parameters(kFirst + 1), parameters(kFirst + 2)};
}

bool is_plausible_lens(const Parameters& parameters, const cv::Size& image_size)
{
    const double half_diagonal = 0.5 * std::hypot(image_size.width, image_size.height);
    return parameters.allFinite() && parameters(0) > kMinFocal * half_diagonal &&
           parameters(0) < kMaxFocal * half_diagonal && std::abs(parameters(1)) < kMaxDistortion;
}

double weight_of(const Eigen::Vector2d& residual)
{
    return 1.0 / (1.0 + residual.squaredNorm() / (kOutlierPixels * kOutlierPixels));
}

/// Cost of a view, and with `normal` and `gradient` given, its weighted normal equations.
double evaluate(const Parameters& parameters, const std::vector<cv::Point3d>& positions,
                const std::vector<cv::Point2d>& pixels, const cv::Size& image_size, NormalMatrix* normal,
                Parameters* gradient)
{
    const Lens lens = lens_of(parameters, image_size);
    std::vector<cv::Point2d> projected;
    cv::Mat jacobian;
    cv::fisheye::projectPoints(positions, projected, rotation_of(parameters), translation_of(parameters), lens.camera,
                               lens.distortion, 0.0, jacobian);
    Eigen::MatrixXd derivatives;
    cv::cv2eigen(jacobian, derivatives);

    const double centre_spread = kCentreSpread * 0.5 * std::hypot(image_size.width, image_size.height);
    double cost = parameters.segment<2>(2).squaredNorm() / (centre_spread * centre_spread);
    if (normal != nullptr && gradient != nullptr)
    {
        const double weight = kOutlierPixels * kOutlierPixels / (centre_spread * centre_spread);
        normal->diagonal().segment<2>(2).array() += weight;
        gradient->segment<2>(2) -= weight * parameters.segment<2>(2);
    }
    for (std::size_t index = 0; index < pixels.size(); ++index)
    {
        const Eigen::Vector2d residual(pixels.at(index).x - projected.at(index).x,
                                       pixels.at(index).y - projected.at(index).y);
        if (!residual.allFinite())
        {
            return std::numeric_limits<double>::max();
        }
        cost += std::log1p(residual.squaredNorm() / (kOutlierPixels * kOutlierPixels));
        if (normal != nullptr && gradient != nullptr)
        {
            const Eigen::Index row = 2 * static_cast<Eigen::Index>(index);
            Eigen::Matrix<double, 2, PlaneView::kParameterCount> slope;
            slope.col(0) = derivatives.block<2, 1>(row, 0) + derivatives.block<2, 1>(row, 1);
            slope.col(1) = derivatives.block<2, 1>(row, 4);
            slope.middleCols<2>(2) = derivatives.block<2, 2>(row, 2);
            slope.rightCols<6>() = derivatives.block<2, 6>(row, 8);
            const double weight = weight_of(residual);
            *normal += weight * slope.transpose() * slope;
            *gradient += weight * slope.transpose() * residual;
        }
    }
    return cost;
}

PlaneView refine(const Parameters& start, const std::vector<cv::Point3d>& positions,
                 const std::vector<cv::Point2d>& pixels, const cv::Size& image_size)
{
    PlaneView view{start, evaluate(start, positions, pixels, image_size, nullptr, nullptr)};
    double damping = 1e-3;
    for (int iteration = 0; iteration < kMaxIterations; ++iteration)
    {
        NormalMatrix normal = NormalMatrix::Zero();
        Parameters gradient = Parameters::Zero();
        evaluate(view.parameters, positions, pixels, image_size, &normal, &gradient);
        normal.diagonal() *= 1.0 + damping;
        const Parameters candidate = view.parameters + normal.partialPivLu().solve(gradient);
        const double cost = is_plausible_lens(candidate, image_size)
                                ? evaluate(candidate, positions, pixels, image_size, nullptr, nullptr)
                                : std::numeric_limits<double>::max();
        if (cost >= view.cost)
        {
            damping *= 10.0;
            if (damping > 1e6)
            {
                break;
            }
            continue;
        }
        const bool has_converged = view.cost - cost < 1e-6 * view.cost;
        view = {candidate, cost};
        damping = std::max(0.1 * damping, 1e-9);
        if (has_converged)
        {
            break;
        }
    }
    return view;
}

/// A first pose for one focal length, from the homography between the plane and the circles' rays.
std::optional<Parameters> guess_view(const double focal, const std::vector<cv::Point3d>& positions,
                                     const std::vector<cv::Point2d>& pixels, const cv::Size& image_size)
{
    const cv::Point2d centre(0.5 * image_size.width, 0.5 * image_size.height);
    std::vector<cv::Point2d> on_plane;
    std::vector<cv::Point2d> rays;
    for (std::size_t index = 0; index < pixels.size(); ++index)
    {
        const cv::Point2d offset = pixels.at(index) - centre;
        const double radius = cv::norm(offset);
        const double angle = radius / focal;
        if (angle < kMaxInitialAngle)
        {
            on_plane.emplace_back(positions.at(index).x, positions.at(index).y);
            rays.push_back(radius > 0.0 ? offset * (std::tan(angle) / radius) : offset);
        }
    }
    if (rays.size() < kMinCircles)
    {
        return std::nullopt;
    }
    const cv::Mat homography = cv::findHomography(on_plane, rays, cv::RANSAC, kInitialInlierDistance);
    if (homography.empty())
    {
        return std::nullopt;
    }
    Eigen::Matrix3d columns;
    cv::cv2eigen(homography, columns);
    columns *= 2.0 / (columns.col(0).norm() + columns.col(1).norm());
    const cv::Scalar middle = cv::mean(on_plane);
    if (columns.row(2).dot(Eigen::Vector3d(middle[0], middle[1], 1.0)) < 0.0)  // the circles lie before the camera
    {
        columns = -columns;
    }
    Eigen::Matrix3d axes;
    axes << columns.col(0), columns.col(1), columns.col(0).cross(columns.col(1));
    const Eigen::JacobiSVD<Eigen::Matrix3d> decomposition(axes, Eigen::ComputeFullU | Eigen::ComputeFullV);
    const Eigen::Matrix3d orthogonal = decomposition.matrixU() * decomposition.matrixV().transpose();
    const Eigen::AngleAxisd turn(orthogonal);
    Parameters parameters;
    parameters << focal, 0.0, 0.0, 0.0, turn.angle() * turn.axis(), columns.col(2);
    return parameters;
}

std::optional<PlaneView> fit_view(const std::vector<cv::Point3d>& positions, const std::vector<cv::Point2d>& pixels,
                                  const cv::Size& image_size)
{
    const double half_diagonal = 0.5 * std::hypot(image_size.width, image_size.height);
    std::optional<PlaneView> best;
    for (const double guess : kFocalGuesses)
    {
        const std::optional<Parameters> start = guess_view(guess * half_diagonal, positions, pixels, image_size);
        if (!start)
        {
            continue;
        }
        const PlaneView view = refine(*start, positions, pixels, image_size);
        if (!best || view.cost < best->cost)
        {
            best = view;
        }
        if (best->cost < kGoodCostPerCircle * static_cast<double>(pixels.size()))
        {
            break;
        }
    }
    return best;
}

/// Image position of every plane position, or nothing for those behind the camera.
std::vector<std::optional<cv::Point2f>> project(const PlaneView& view, const std::vector<cv::Point>& positions,
                                                const cv::Size& image_size)
{
    const Lens lens = lens_of(view.parameters, image_size);
    const cv::Vec3d rotation = rotation_of(view.parameters);
    const cv::Vec3d translation = translation_of(view.parameters);
    std::vector<cv::Point3d> on_plane;
    on_plane.reserve(positions.size());
    std::transform(positions.begin(), positions.end(), std::back_inserter(on_plane),
                   [](const cv::Point& position) { return cv::Point3d(position.x, position.y, 0.0); });
    std::vector<cv::Point2d> pixels;
    cv::fisheye::projectPoints(on_plane, pixels, rotation, translation, lens.camera, lens.distortion);
    cv::Matx33d turn;
    cv::Rodrigues(rotation, turn);
    std::vector<std::optional<cv::Point2f>> projected(positions.size());
    for (std::size_t index = 0; index < positions.size(); ++index)
    {
        const cv::Vec3d in_camera = turn * cv::Vec3d(on_plane.at(index).x, on_plane.at(index).y, 0.0) + translation;
        if (in_camera(2) > kMinDepth && std::isfinite(pixels.at(index).x) && std::isfinite(pixels.at(index).y))
        {
            projected.at(index) = cv::Point2f(pixels.at(index));
        }
    }
    return projected;
}

/// Distance, in pixels, from one projected position to the closest other one.
float distance_to_next(const std::vector<std::optional<cv::Point2f>>& projected, const std::size_t index)
{
    float closest = std::numeric_limits<float>::max();
    for (std::size_t other = 0; other < projected.size(); ++other)
    {
        if (projected.at(other) && other != index)
        {
            closest = std::min(closest, static_cast<float>(cv::norm(*projected.at(other) - *projected.at(index))));
        }
    }
    return closest;
}

/// Grid positions covering the starting ones with a margin.
std::vector<cv::Point> patch_around(const std::vector<std::optional<cv::Point>>& starting)
{
    cv::Point low(std::numeric_limits<int>::max(), std::numeric_limits<int>::max());
    cv::Point high(std::numeric_limits<int>::min(), std::numeric_limits<int>::min());
    for (const std::optional<cv::Point>& position : starting)
    {
        if (position)
        {
            low = cv::Point(std::min(low.x, position->x), std::min(low.y, position->y));
            high = cv::Point(std::max(high.x, position->x), std::max(high.y, position->y));
        }
    }
    std::vector<cv::Point> patch;
    for (int row = low.y - kPatchMargin; row <= high.y + kPatchMargin; ++row)
    {
        for (int half_col = low.x - kPatchMargin; half_col <= high.x + kPatchMargin; ++half_col)
        {
            if ((row + half_col) % 2 == 0)
            {
                patch.emplace_back(half_col, row);
            }
        }
    }
    return patch;
}

/// Puts every circle on the patch position projecting closest to it.
void match_circles(SeenGrid& grid, const std::vector<cv::Point2f>& points, const std::vector<cv::Point>& patch,
                   const cv::Size& image_size)
{
    const std::vector<std::optional<cv::Point2f>> projected = project(grid.view, patch, image_size);
    std::vector<std::optional<std::size_t>> circle_at(patch.size());
    std::vector<float> errors(points.size(), std::numeric_limits<float>::max());
    grid.positions.assign(points.size(), std::nullopt);
    for (std::size_t point_index = 0; point_index < points.size(); ++point_index)
    {
        std::optional<std::size_t> nearest;
        float distance = std::numeric_limits<float>::max();
        for (std::size_t index = 0; index < patch.size(); ++index)
        {
            const float candidate = projected.at(index)
                                        ? static_cast<float>(cv::norm(*projected.at(index) - points.at(point_index)))
                                        : std::numeric_limits<float>::max();
            if (candidate < distance)
            {
                distance = candidate;
                nearest = index;
            }
        }
        if (!nearest)
        {
            continue;
        }
        const float error = distance / distance_to_next(projected, *nearest);
        std::optional<std::size_t>& holder = circle_at.at(*nearest);
        if (error > kMaxMatchDistance || (holder && errors.at(*holder) <= error))
        {
            continue;
        }
        if (holder)
        {
            grid.positions.at(*holder) = std::nullopt;
            errors.at(*holder) = std::numeric_limits<float>::max();
        }
        holder = point_index;
        errors.at(point_index) = error;
        grid.positions.at(point_index) = patch.at(*nearest);
    }

    std::erase(errors, std::numeric_limits<float>::max());
    grid.median_error = std::numeric_limits<float>::max();
    if (!errors.empty())
    {
        const auto middle = errors.begin() + static_cast<std::ptrdiff_t>(errors.size() / 2);
        std::nth_element(errors.begin(), middle, errors.end());
        grid.median_error = *middle;
    }
}

}  // namespace

std::optional<SeenGrid> see_grid(const std::vector<cv::Point2f>& points,
                                 const std::vector<std::optional<cv::Point>>& starting, const cv::Size& image_size)
{
    const std::vector<cv::Point> patch = patch_around(starting);
    std::optional<SeenGrid> grid;
    std::vector<std::optional<cv::Point>> current = starting;
    for (int round = 0; round < kCorrectionRounds; ++round)
    {
        std::vector<cv::Point3d> on_plane;
        std::vector<cv::Point2d> pixels;
        for (std::size_t point_index = 0; point_index < points.size(); ++point_index)
        {
            if (current.at(point_index))
            {
                on_plane.emplace_back(current.at(point_index)->x, current.at(point_index)->y, 0.0);
                pixels.emplace_back(points.at(point_index));
            }
        }
        if (pixels.size() < kMinCircles)
        {
            return std::nullopt;
        }
        const std::optional<PlaneView> view = grid ? refine(grid->view.parameters, on_plane, pixels, image_size)
                                                   : fit_view(on_plane, pixels, image_size);
        if (!view)
        {
            return std::nullopt;
        }
        grid = SeenGrid{{}, *view, 0.f};
        match_circles(*grid, points, patch, image_size);
        if (grid->positions == current)
        {
            break;
        }
        current = grid->positions;
    }
    return grid && grid->median_error < kMaxMedianError ? grid : std::nullopt;
}

bool is_in_view(const PlaneView& view, const cv::Point& position, const cv::Size& image_size)
{
    const std::vector<cv::Point> around{position, position + cv::Point(1, 1), position + cv::Point(1, -1),
                                        position + cv::Point(-1, 1), position + cv::Point(-1, -1)};
    const std::vector<std::optional<cv::Point2f>> projected = project(view, around, image_size);
    if (!projected.front())
    {
        return false;
    }
    const float margin = kViewMargin * distance_to_next(projected, 0);
    const cv::Point2f& pixel = *projected.front();
    return pixel.x > margin && pixel.y > margin && pixel.x < image_size.width - margin &&
           pixel.y < image_size.height - margin;
}

}  // namespace identification::circlegrid
