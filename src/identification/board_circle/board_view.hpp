#pragma once

#include <optional>
#include <vector>

#include <Eigen/Core>
#include <opencv2/core.hpp>

namespace identification::circlegrid
{

/// \brief How a camera sees the plane of the circles: a simple lens and the plane's pose.
///
/// Positions on the plane are in half columns and rows, one circle spacing each.
struct PlaneView
{
    static constexpr int kLensCount = 4;  // focal length, one distortion term, lens centre from the image's middle
    static constexpr int kParameterCount = kLensCount + 6;  // the lens, rotation vector and translation
    using Parameters = Eigen::Matrix<double, kParameterCount, 1>;

    Parameters parameters;
    double cost;
};

/// The circles of one grid as seen in an image.
struct SeenGrid
{
    std::vector<std::optional<cv::Point>> positions;  // per circle, nothing for circles off the grid
    PlaneView view;
    float median_error;  // distance between circles and their positions, in circle spacings
};

/// \brief Give every circle its position on the plane, starting from positions of which most are right.
///
/// A view is fitted to the starting positions, tolerating wrong ones. Each circle then takes the grid position that
/// projects closest to it, so slipped circles are put right and circles without a position gain one.
///
/// \param points     detected circle centres, in pixels
/// \param starting   position per circle, nothing where unknown
/// \param image_size image the circles were detected in; the lens is taken as centred near its middle
/// \return nothing when no view explains the starting positions
std::optional<SeenGrid> see_grid(const std::vector<cv::Point2f>& points,
                                 const std::vector<std::optional<cv::Point>>& starting, const cv::Size& image_size);

/// Whether a circle at a position on the plane would lie well inside the image.
bool is_in_view(const PlaneView& view, const cv::Point& position, const cv::Size& image_size);

}  // namespace identification::circlegrid
