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
    /// label_ring, row, col, width_ring, height_ring, black_value, white_value.
    static constexpr size_t kFieldsPerMarker = 7;

    float brightness_scale = 1.0f;
    /// Whether cv::findCirclesGrid found a grid in these markers. Computed by
    /// the stateless half of findCirclesGrid, so it carries no tracking state.
    bool fcg_found = false;

    /// The markers, seven floats each, in base::MarkerCoding declaration order.
    ///
    /// Flat floats rather than a vector of structs for two reasons, both about
    /// crossing a process boundary: base::MarkerCoding has no default
    /// constructor, so boost::serialization cannot reconstruct a vector of them
    /// without being taught how, and a flat float buffer maps straight onto a
    /// numpy array of shape (marker_count, 7) with no per-element conversion.
    std::vector<float> marker_fields;

    size_t marker_count() const { return marker_fields.size() / kFieldsPerMarker; }

    /// \brief The markers as structs again, for the identification cascade.
    std::vector<base::MarkerCoding> to_markers() const;

    /// \brief Flatten markers into marker_fields, replacing what was there.
    void set_markers(const std::vector<base::MarkerCoding> &markers);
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
    ///
    /// It records the *last* identification run over this result. A caller that
    /// identifies the same frame twice -- the forward and backward sweeps do --
    /// must keep the value it cares about itself, because the second run
    /// overwrites the first. Identification therefore also returns it per call.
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
///
/// `out_tracker_reset`, when given, is set to true if this frame's Hungarian
/// tracking diverged far enough that the tracker was cleared. It is an
/// out-parameter rather than a field on `blobs` because it describes this one
/// call: the same blob result is identified twice, once per sweep direction, and
/// a field would leave the second sweep's answer standing for both.
base::ImageDecoding identify_circlegrid_from_blobs(
    const CirclegridBlobResult &blobs, cv::Mat1b &input, const DetectionParameters &parameters,
    const BoardCircleGrid &board, identification::circlegrid::TrackingState &tracker_state,
    const std::filesystem::path &output_path = {}, bool *out_tracker_reset = nullptr);

/// \brief The two halves above, composed. Unchanged behaviour for every caller.
base::ImageDecoding detect_and_identify_circlegrid(
    cv::Mat1b &input, const DetectionParameters &parameters, const BoardCircleGrid &board,
    identification::circlegrid::TrackingState &tracker_state, const int image_idx,
    const std::filesystem::path &output_path = {},
    const std::optional<std::vector<base::MarkerCoding>> &prebuilt_coding_markers = std::nullopt);

}  // namespace marker::detection
