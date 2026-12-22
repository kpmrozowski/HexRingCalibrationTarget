#pragma once

#include <vector>

#include <opencv2/calib3d.hpp>
#include <opencv2/core.hpp>

#include "board.hpp"

namespace identification::circlegrid
{

/// \brief Fork of the clustering grid finder of OpenCV 4.2.0 (modules/calib3d/src/circlesgrid.cpp).
///
/// Used in place of cv::findCirclesGrid with CALIB_CB_CLUSTERING. OpenCV lays the grid out through one homography
/// from the corners of the points' outline, which needs straight board edges. Where that fails, this fork orders the
/// points of an asymmetric grid with order_full_grid.
///
/// \param points     detected circle centres, in pixels
/// \param board      board geometry
/// \param parameters OpenCV's finder parameters; only squareSize and maxRectifiedDistance are read
/// \return one centre per board position, or empty when the points do not form the whole board
std::vector<cv::Point2f> find_circles_grid_by_clustering(const std::vector<cv::Point2f>& points,
                                                         const BoardCircleGrid& board,
                                                         const cv::CirclesGridFinderParameters& parameters);

}  // namespace identification::circlegrid
