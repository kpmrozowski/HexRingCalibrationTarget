#pragma once

#include <optional>
#include <vector>

#include <opencv2/core.hpp>

#include "board.hpp"

namespace identification::circlegrid
{

/// \brief Order the circles of a fully visible asymmetric grid without assuming straight rows.
///
/// Steps from circle to neighbouring circle, predicting each from the circles already visited around it, so lens
/// distortion that bends the board's edges does not matter. The grid is accepted only when the visited positions are exactly the board's positions.
///
/// \param points detected circle centres, in pixels; stray ones are skipped, unless close to the points' mean, where
///               the walk starts and a stray makes it fail
/// \param board  board geometry
/// \return one centre per board position in id order, or nothing when the circles do not form the whole board.
///         A board that looks the same turned by 180 degrees is returned with its rows pointing to the image's left, as
///         OpenCV's clustering finder returns it.
std::optional<std::vector<cv::Point2f>> order_full_grid(const std::vector<cv::Point2f>& points,
                                                        const BoardCircleGrid& board);

}  // namespace identification::circlegrid
