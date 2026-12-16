// Imported from br_feature_demo_express@db58fd554e5a6343b50ee88fbf15e32221aaa81c.
#pragma once
#include <Eigen/Core>
#include <Eigen/Geometry>
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <set>
#include <tuple>
#include <vector>

namespace ik::express_core {
namespace whole_body {

struct WaistSamplingAxis {
    float lower_bound = 0.0f;
    float upper_bound = 0.0f;
    float search_step = 0.0f;
    float search_lower_bound = 0.0f;
    float search_upper_bound = 0.0f;
};

struct WaistSample {
    float base_x = 0.0f;
    float base_y = 0.0f;
    float base_yaw = 0.0f;
    float height = 0.0f;
    float pitch = 0.0f;
    float yaw = 0.0f;
};

inline WaistSamplingAxis makeWaistSamplingAxis(
    float lower_bound,
    float upper_bound,
    float search_step)
{
    return {lower_bound, upper_bound, search_step, lower_bound, upper_bound};
}

inline WaistSamplingAxis makeRelativeWaistSamplingAxis(
    float current,
    float search_lower_bound,
    float search_upper_bound,
    float search_step)
{
    return {
        current + search_lower_bound,
        current + search_upper_bound,
        search_step,
        search_lower_bound,
        search_upper_bound};
}

inline WaistSamplingAxis makeBoundedRelativeWaistSamplingAxis(
    float current,
    float lower_bound,
    float upper_bound,
    float search_lower_bound,
    float search_upper_bound,
    float search_step)
{
    return {
        std::max(lower_bound, current + search_lower_bound),
        std::min(upper_bound, current + search_upper_bound),
        search_step,
        search_lower_bound,
        search_upper_bound};
}

inline bool waistSamplingAxisValid(const WaistSamplingAxis& axis)
{
    return axis.search_step > 0.0f && axis.lower_bound <= axis.upper_bound;
}

inline float clampWaistAxisValue(float value, const WaistSamplingAxis& axis)
{
    return std::max(axis.lower_bound, std::min(axis.upper_bound, value));
}

class WaistSamplingQueue {
public:
    WaistSamplingQueue(
        const WaistSamplingAxis& heightAxis,
        const WaistSamplingAxis& pitchAxis,
        const WaistSamplingAxis& yawAxis,
        float currentHeight,
        float currentPitch,
        float currentYaw)
        : WaistSamplingQueue(
              makeWaistSamplingAxis(0.0f, 0.0f, 1.0f),
              makeWaistSamplingAxis(0.0f, 0.0f, 1.0f),
              makeWaistSamplingAxis(0.0f, 0.0f, 1.0f),
              heightAxis,
              pitchAxis,
              yawAxis,
              0.0f,
              0.0f,
              0.0f,
              currentHeight,
              currentPitch,
              currentYaw)
    {
    }

    WaistSamplingQueue(
        const WaistSamplingAxis& baseXAxis,
        const WaistSamplingAxis& baseYAxis,
        const WaistSamplingAxis& baseYawAxis,
        const WaistSamplingAxis& heightAxis,
        const WaistSamplingAxis& pitchAxis,
        const WaistSamplingAxis& yawAxis,
        float currentBaseX,
        float currentBaseY,
        float currentBaseYaw,
        float currentHeight,
        float currentPitch,
        float currentYaw)
        : baseXAxis_(baseXAxis),
          baseYAxis_(baseYAxis),
          baseYawAxis_(baseYawAxis),
          heightAxis_(heightAxis),
          pitchAxis_(pitchAxis),
          yawAxis_(yawAxis)
    {
        current_.base_x = clampWaistAxisValue(currentBaseX, baseXAxis_);
        current_.base_y = clampWaistAxisValue(currentBaseY, baseYAxis_);
        current_.base_yaw = clampWaistAxisValue(currentBaseYaw, baseYawAxis_);
        current_.height = clampWaistAxisValue(currentHeight, heightAxis_);
        current_.pitch = clampWaistAxisValue(currentPitch, pitchAxis_);
        current_.yaw = clampWaistAxisValue(currentYaw, yawAxis_);
        seedCurrentAndGrid();
    }

    bool next(WaistSample& sample)
    {
        if (pending_.empty()) {
            return false;
        }

        std::stable_sort(
            pending_.begin(),
            pending_.end(),
            [](const QueuedSample& lhs, const QueuedSample& rhs) {
                if (lhs.score == rhs.score) {
                    return lhs.sequence < rhs.sequence;
                }
                return lhs.score < rhs.score;
            });

        sample = pending_.front().sample;
        pending_.erase(pending_.begin());
        return true;
    }

    void addResidualCandidates(
        const WaistSample& from,
        const Eigen::Vector3f& positionErrorBody,
        const Eigen::Vector3f& orientationErrorBody,
        float residualScore,
        bool rotationWaist = false)
    {
        if (!positionErrorBody.allFinite() || !orientationErrorBody.allFinite()) {
            return;
        }

        const float baseScore = std::isfinite(residualScore) ?
            residualScore :
            positionErrorBody.norm() + orientationErrorBody.norm();

        WaistSample predicted;
        predicted.base_x = clampWaistAxisValue(
            from.base_x + clampDelta(positionErrorBody.x(), baseXAxis_.search_step),
            baseXAxis_);
        predicted.base_y = clampWaistAxisValue(
            from.base_y + clampDelta(positionErrorBody.y(), baseYAxis_.search_step),
            baseYAxis_);
        predicted.base_yaw = clampWaistAxisValue(
            from.base_yaw + clampDelta(orientationErrorBody.z(), baseYawAxis_.search_step),
            baseYawAxis_);
        Eigen::Vector3f waistDelta(positionErrorBody.z(), orientationErrorBody.y(), orientationErrorBody.z());
        if (rotationWaist) {
            const Eigen::Matrix3f yawRotation = Eigen::AngleAxisf(
                from.base_yaw + from.height, Eigen::Vector3f::UnitZ()).toRotationMatrix();
            const Eigen::Vector3f pitchAxis = yawRotation * Eigen::Vector3f::UnitY();
            const Eigen::Vector3f rollAxis = yawRotation * Eigen::AngleAxisf(
                from.pitch, Eigen::Vector3f::UnitY()) * Eigen::Vector3f::UnitX();
            waistDelta << orientationErrorBody.z(), orientationErrorBody.dot(pitchAxis),
                          orientationErrorBody.dot(rollAxis);
        }
        predicted.height = clampWaistAxisValue(
            from.height + clampDelta(waistDelta[0], heightAxis_.search_step),
            heightAxis_);
        predicted.pitch = clampWaistAxisValue(
            from.pitch + clampDelta(waistDelta[1], pitchAxis_.search_step),
            pitchAxis_);
        predicted.yaw = clampWaistAxisValue(
            from.yaw + clampDelta(waistDelta[2], yawAxis_.search_step),
            yawAxis_);

        enqueue(predicted, residualCandidateScore(predicted, baseScore));
        enqueueNeighbor(predicted, baseXAxis_.search_step, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, baseScore);
        enqueueNeighbor(predicted, -baseXAxis_.search_step, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, baseScore);
        enqueueNeighbor(predicted, 0.0f, baseYAxis_.search_step, 0.0f, 0.0f, 0.0f, 0.0f, baseScore);
        enqueueNeighbor(predicted, 0.0f, -baseYAxis_.search_step, 0.0f, 0.0f, 0.0f, 0.0f, baseScore);
        enqueueNeighbor(predicted, 0.0f, 0.0f, baseYawAxis_.search_step, 0.0f, 0.0f, 0.0f, baseScore);
        enqueueNeighbor(predicted, 0.0f, 0.0f, -baseYawAxis_.search_step, 0.0f, 0.0f, 0.0f, baseScore);
        enqueueNeighbor(predicted, 0.0f, 0.0f, 0.0f, heightAxis_.search_step, 0.0f, 0.0f, baseScore);
        enqueueNeighbor(predicted, 0.0f, 0.0f, 0.0f, -heightAxis_.search_step, 0.0f, 0.0f, baseScore);
        enqueueNeighbor(predicted, 0.0f, 0.0f, 0.0f, 0.0f, pitchAxis_.search_step, 0.0f, baseScore);
        enqueueNeighbor(predicted, 0.0f, 0.0f, 0.0f, 0.0f, -pitchAxis_.search_step, 0.0f, baseScore);
        enqueueNeighbor(predicted, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, yawAxis_.search_step, baseScore);
        enqueueNeighbor(predicted, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, -yawAxis_.search_step, baseScore);
    }

private:
    using SampleKey = std::tuple<
        std::int64_t,
        std::int64_t,
        std::int64_t,
        std::int64_t,
        std::int64_t,
        std::int64_t>;

    struct QueuedSample {
        WaistSample sample;
        // The clamped pose is unchanged while pending; only its score can change.
        SampleKey key;
        float score = 0.0f;
        std::size_t sequence = 0;
    };

    static float clampDelta(float value, float maxAbsValue)
    {
        return std::max(-maxAbsValue, std::min(maxAbsValue, value));
    }

    static std::int64_t quantize(float value)
    {
        return static_cast<std::int64_t>(std::llround(value * 100000.0f));
    }

    static bool containsValue(const std::vector<float>& values, float value)
    {
        constexpr float kEpsilon = 1e-5f;
        return std::any_of(
            values.begin(),
            values.end(),
            [value](float existing) {
                return std::fabs(existing - value) <= kEpsilon;
            });
    }

    static std::vector<float> centerExpandedValues(
        const WaistSamplingAxis& axis,
        float start)
    {
        std::vector<float> values;
        if (!waistSamplingAxisValid(axis)) {
            return values;
        }

        const float clampedStart = clampWaistAxisValue(start, axis);
        values.push_back(clampedStart);

        const float range = axis.upper_bound - axis.lower_bound;
        for (float distance = axis.search_step;
             distance <= range + axis.search_step + 1e-6f;
             distance += axis.search_step) {
            const float rightValue = clampedStart + distance;
            if (rightValue <= axis.upper_bound + 1e-6f &&
                !containsValue(values, rightValue)) {
                values.push_back(clampWaistAxisValue(rightValue, axis));
            }

            const float leftValue = clampedStart - distance;
            if (leftValue >= axis.lower_bound - 1e-6f &&
                !containsValue(values, leftValue)) {
                values.push_back(clampWaistAxisValue(leftValue, axis));
            }
        }

        if (!containsValue(values, axis.lower_bound)) {
            values.push_back(axis.lower_bound);
        }
        if (!containsValue(values, axis.upper_bound)) {
            values.push_back(axis.upper_bound);
        }

        return values;
    }

    void seedCurrentAndGrid()
    {
        enqueue(current_, 0.0f);

        enqueueAxisLine(baseXAxis_, &WaistSample::base_x);
        enqueueAxisLine(baseYAxis_, &WaistSample::base_y);
        enqueueAxisLine(baseYawAxis_, &WaistSample::base_yaw);
        enqueueAxisLine(heightAxis_, &WaistSample::height);
        enqueueAxisLine(pitchAxis_, &WaistSample::pitch);
        enqueueAxisLine(yawAxis_, &WaistSample::yaw);
    }

    void enqueueAxisLine(const WaistSamplingAxis& axis, float WaistSample::* field)
    {
        const std::vector<float> values = centerExpandedValues(axis, current_.*field);
        for (float value : values) {
            WaistSample sample = current_;
            sample.*field = value;
            enqueue(sample, 1000.0f + normalizedDistanceFromCurrent(sample));
        }
    }

    [[maybe_unused]] void seedCartesianGrid()
    {
        const std::vector<float> heights = centerExpandedValues(heightAxis_, current_.height);
        const std::vector<float> pitches = centerExpandedValues(pitchAxis_, current_.pitch);
        const std::vector<float> yaws = centerExpandedValues(yawAxis_, current_.yaw);

        for (float height : heights) {
            for (float pitch : pitches) {
                for (float yaw : yaws) {
                    WaistSample sample = current_;
                    sample.height = height;
                    sample.pitch = pitch;
                    sample.yaw = yaw;
                    enqueue(sample, 1000.0f + normalizedDistanceFromCurrent(sample));
                }
            }
        }
    }

    void enqueueNeighbor(
        const WaistSample& predicted,
        float baseXOffset,
        float baseYOffset,
        float baseYawOffset,
        float heightOffset,
        float pitchOffset,
        float yawOffset,
        float baseScore)
    {
        WaistSample neighbor;
        neighbor.base_x = clampWaistAxisValue(predicted.base_x + baseXOffset, baseXAxis_);
        neighbor.base_y = clampWaistAxisValue(predicted.base_y + baseYOffset, baseYAxis_);
        neighbor.base_yaw = clampWaistAxisValue(predicted.base_yaw + baseYawOffset, baseYawAxis_);
        neighbor.height = clampWaistAxisValue(predicted.height + heightOffset, heightAxis_);
        neighbor.pitch = clampWaistAxisValue(predicted.pitch + pitchOffset, pitchAxis_);
        neighbor.yaw = clampWaistAxisValue(predicted.yaw + yawOffset, yawAxis_);
        enqueue(neighbor, residualCandidateScore(neighbor, baseScore) + 0.05f);
    }

    float residualCandidateScore(const WaistSample& sample, float baseScore) const
    {
        return baseScore + 0.01f * normalizedDistanceFromCurrent(sample);
    }

    float normalizedDistanceFromCurrent(const WaistSample& sample) const
    {
        return std::fabs(sample.base_x - current_.base_x) / baseXAxis_.search_step +
               std::fabs(sample.base_y - current_.base_y) / baseYAxis_.search_step +
               std::fabs(sample.base_yaw - current_.base_yaw) / baseYawAxis_.search_step +
               std::fabs(sample.height - current_.height) / heightAxis_.search_step +
               std::fabs(sample.pitch - current_.pitch) / pitchAxis_.search_step +
               std::fabs(sample.yaw - current_.yaw) / yawAxis_.search_step;
    }

    SampleKey makeKey(const WaistSample& sample) const
    {
        return {
            quantize(sample.base_x),
            quantize(sample.base_y),
            quantize(sample.base_yaw),
            quantize(sample.height),
            quantize(sample.pitch),
            quantize(sample.yaw)};
    }

    void enqueue(const WaistSample& sample, float score)
    {
        const WaistSample clampedSample{
            clampWaistAxisValue(sample.base_x, baseXAxis_),
            clampWaistAxisValue(sample.base_y, baseYAxis_),
            clampWaistAxisValue(sample.base_yaw, baseYawAxis_),
            clampWaistAxisValue(sample.height, heightAxis_),
            clampWaistAxisValue(sample.pitch, pitchAxis_),
            clampWaistAxisValue(sample.yaw, yawAxis_)};
        const SampleKey key = makeKey(clampedSample);
        if (!seen_.insert(key).second) {
            for (QueuedSample& queuedSample : pending_) {
                if (queuedSample.key == key && score < queuedSample.score) {
                    queuedSample.score = score;
                    break;
                }
            }
            return;
        }

        pending_.push_back({clampedSample, key, score, nextSequence_++});
    }

    WaistSamplingAxis baseXAxis_;
    WaistSamplingAxis baseYAxis_;
    WaistSamplingAxis baseYawAxis_;
    WaistSamplingAxis heightAxis_;
    WaistSamplingAxis pitchAxis_;
    WaistSamplingAxis yawAxis_;
    WaistSample current_;
    std::vector<QueuedSample> pending_;
    std::set<SampleKey> seen_;
    std::size_t nextSequence_ = 0;
};

}  // namespace whole_body
}  // namespace ik::express_core
