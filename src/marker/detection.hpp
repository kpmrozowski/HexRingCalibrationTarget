#pragma once

#include <filesystem>
#include <optional>
#include <vector>

#include "board.hpp"
#include "calibration.hpp"
#include "detection_parameters.hpp"

class BoardCircleGrid;

namespace identification::circlegrid
{
struct TrackingState;
}

namespace marker::detection
{
std::optional<base::ImageDecoding> detect_and_identify(cv::Mat1b &input, const DetectionParameters &parameters,
                                                       const std::unique_ptr<Board> &board, const int image_idx,
                                                       const std::filesystem::path &output_path = {});

/// \brief One brightness scale's worth of blob detection.
struct BlobAttempt
{
    float brightness_scale = 1.0f;
    /// Whether cv::findCirclesGrid found a grid in these markers. Computed by
    /// the stateless half of findCirclesGrid, so it carries no tracking state.
    bool fcg_found = false;
    std::vector<base::MarkerCoding> coding_markers;
};

/// \brief Everything one frame's pixels contribute to identifying it.
///
/// Blob detection is a pure function of the image and the parameters, so this
/// can be computed in a forked worker and handed to the process that does
/// identification. A marker is seven four-byte fields, so a frame's worth of
/// them is a few kilobytes against 0.31 MB of pixels at 640x512 and 2.0 MB at
/// 1640x1232.
///
/// Every brightness scale is recorded, not only the winning one. Choosing
/// between them needs the *stateful* half of findCirclesGrid, and only the
/// identification process may run that; keeping all of them lets that process
/// reproduce the same choice the single-threaded code makes, including "this
/// scale failed, try the next one".
struct CirclegridBlobResult
{
    int image_idx = -1;
    int image_rows = 0;
    int image_cols = 0;
    /// Index into `attempts` that identification settled on, or -1. Written by
    /// identify_circlegrid_from_blobs; the debug renderer needs to draw the same
    /// markers identification used.
    mutable int chosen_attempt = -1;
    std::vector<BlobAttempt> attempts;
};

/// \brief The half of detection that reads pixels. Stateless; safe in a worker.
CirclegridBlobResult detect_circlegrid_blobs(
    const cv::Mat1b &input, const DetectionParameters &parameters, const BoardCircleGrid &board, const int image_idx,
    const std::optional<std::vector<base::MarkerCoding>> &prebuilt_coding_markers = std::nullopt);

/// \brief The half that assigns global ids. Reads markers, never pixels.
///
/// `input` is used only to rebuild the chosen brightness scale's imagery for the
/// returned ImageDecoding and the marker JSON; pass an empty Mat when neither is
/// wanted, as the parallel path does. Identification itself needs only
/// `blobs.image_rows` and `blobs.image_cols`.
base::ImageDecoding identify_circlegrid_from_blobs(
    const CirclegridBlobResult &blobs, cv::Mat1b &input, const DetectionParameters &parameters,
    const BoardCircleGrid &board, identification::circlegrid::TrackingState &tracker_state,
    const std::filesystem::path &output_path = {});

/// \brief The two halves above, composed. Unchanged behaviour for every caller.
base::ImageDecoding detect_and_identify_circlegrid(
    cv::Mat1b &input, const DetectionParameters &parameters, const BoardCircleGrid &board,
    identification::circlegrid::TrackingState &tracker_state, const int image_idx,
    const std::filesystem::path &output_path = {},
    const std::optional<std::vector<base::MarkerCoding>> &prebuilt_coding_markers = std::nullopt);

}  // namespace marker::detection
