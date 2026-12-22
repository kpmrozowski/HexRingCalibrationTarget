#pragma once

#include <optional>
#include <vector>

#include <opencv2/core.hpp>

#include "board.hpp"

namespace identification::circlegrid
{

/// \brief Order the circles of a fully visible asymmetric grid by walking the lattice.
///
/// \param points detected circle centres, in pixels; stray ones are skipped, unless close to the points' mean, where
///               the walk starts and a stray makes it fail
/// \param board  board geometry
/// \return one centre per board position in id order, or nothing when the circles do not form the whole board.
///         A board that looks the same turned by 180 degrees is returned with its rows pointing to the image's left, as
///         OpenCV's clustering finder returns it.
std::optional<std::vector<cv::Point2f>> order_full_grid(const std::vector<cv::Point2f>& points,
                                                        const BoardCircleGrid& board);

/// \brief Give global ids to the circles of a partly visible asymmetric grid.
///
/// The circles' relative positions come from walk_lattice. Their place on the board is the one that keeps every circle
/// on the board and leaves the fewest empty positions where a circle would be in view; `expected` settles what the
/// board's outline leaves open.
///
/// \param points     detected circle centres, in pixels
/// \param board      board geometry
/// \param image_size image the circles were detected in
/// \param expected   where each global id is expected in this image, from the frame before; empty when unknown
/// \return one global id per point, -1 for circles off the grid, or nothing when the place on the board stays open
std::optional<std::vector<int>> identify_partial_grid(const std::vector<cv::Point2f>& points,
                                                      const BoardCircleGrid& board, const cv::Size& image_size,
                                                      const std::vector<std::optional<cv::Point2f>>& expected);

/// \brief Check ids found by other means against one view of the board.
///
/// \param points     detected circle centres, in pixels
/// \param ids        global id per point, -1 for none
/// \param board      board geometry, an asymmetric grid
/// \param image_size image the circles were detected in
/// \return the ids, slipped ones put right and missing ones filled in, or nothing when they do not fit the board
std::optional<std::vector<int>> confirm_ids(const std::vector<cv::Point2f>& points, const std::vector<int>& ids,
                                            const BoardCircleGrid& board, const cv::Size& image_size);

/// \brief Follow the board into an image showing too little of it to identify.
///
/// \param points   detected circle centres, in pixels
/// \param expected where each global id is expected in this image, from the frame before; empty when unknown
/// \return where each expected id is now: at its circle, or moved along with the others where none is seen. Empty when
///         most circles lie off the expected positions.
std::vector<std::optional<cv::Point2f>> follow_board(const std::vector<cv::Point2f>& points,
                                                     const std::vector<std::optional<cv::Point2f>>& expected);

}  // namespace identification::circlegrid
