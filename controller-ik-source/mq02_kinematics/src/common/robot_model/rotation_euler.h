#ifndef ROTATION_EULER_H
#define ROTATION_EULER_H

#include <cmath>
#include <string>
#include <array>
#include <stdexcept>
#include <algorithm>
#include <Eigen/Dense>

/**
 * C++ implementation of scipy.spatial.transform.Rotation.as_euler
 *
 * Key distinction:
 * - Uppercase letters (e.g., 'ZYX'): Extrinsic rotations (固定坐标系)
 *   Rotations are applied with respect to the fixed (static) reference frame
 *
 * - Lowercase letters (e.g., 'zyx'): Intrinsic rotations (相对坐标系)
 *   Rotations are applied with respect to the rotating (body-fixed) frame
 *
 * Important relationship:
 * Extrinsic 'ZYX' = Intrinsic 'xyz' (reverse order)
 * Extrinsic 'XYZ' = Intrinsic 'zyx' (reverse order)
 */

class RotationEuler {
private:
    // Quaternion representation: [w, x, y, z]
    float qw, qx, qy, qz;

    // Convert quaternion to rotation matrix
    Eigen::Matrix3f toMatrix() const {
        Eigen::Matrix3f R;

        float qw2 = qw * qw;
        float qx2 = qx * qx;
        float qy2 = qy * qy;
        float qz2 = qz * qz;

        R(0, 0) = qw2 + qx2 - qy2 - qz2;
        R(0, 1) = 2 * (qx * qy - qw * qz);
        R(0, 2) = 2 * (qx * qz + qw * qy);

        R(1, 0) = 2 * (qx * qy + qw * qz);
        R(1, 1) = qw2 - qx2 + qy2 - qz2;
        R(1, 2) = 2 * (qy * qz - qw * qx);

        R(2, 0) = 2 * (qx * qz - qw * qy);
        R(2, 1) = 2 * (qy * qz + qw * qx);
        R(2, 2) = qw2 - qx2 - qy2 + qz2;

        return R;
    }

    // Safe asin with clamping to avoid numerical errors
    float safe_asin(float x) const {
        if (x >= 1.0f) return M_PI / 2.0f;
        if (x <= -1.0f) return -M_PI / 2.0f;
        return std::asin(x);
    }

    // Safe atan2 that handles zero division
    float safe_atan2(float y, float x) const {
        return std::atan2(y, x);
    }

    // Extract Euler angles for intrinsic rotation sequence
    std::array<float, 3> extractIntrinsic(const std::string& seq) const {
        auto R = toMatrix();
        std::array<float, 3> angles;

        // Convert to uppercase for processing
        std::string upper_seq = seq;
        std::transform(upper_seq.begin(), upper_seq.end(), upper_seq.begin(), ::toupper);

        // Intrinsic rotations: 'xyz' means rotate around x, then new y, then new z
        // This is equivalent to extrinsic 'ZYX' (reverse order)

        if (upper_seq == "XYZ") {
            // Intrinsic XYZ = Extrinsic ZYX
            // R = Rx(α) * Ry(β) * Rz(γ) in intrinsic
            float cy = std::sqrt(R(0, 0) * R(0, 0) + R(1, 0) * R(1, 0));

            if (cy > 1e-6f) {
                angles[0] = safe_atan2(R(2, 1), R(2, 2));  // α around X
                angles[1] = safe_atan2(-R(2, 0), cy);       // β around Y
                angles[2] = safe_atan2(R(1, 0), R(0, 0));  // γ around Z
            } else {
                // Gimbal lock
                angles[0] = safe_atan2(-R(1, 2), R(1, 1));
                angles[1] = safe_atan2(-R(2, 0), cy);
                angles[2] = 0.0f;
            }
        }
        else if (upper_seq == "ZYX") {
            // Intrinsic ZYX = Extrinsic XYZ
            // R = Rz(α) * Ry(β) * Rx(γ) in intrinsic
            float cy = std::sqrt(R(0, 0) * R(0, 0) + R(0, 1) * R(0, 1));

            if (cy > 1e-6f) {
                angles[0] = safe_atan2(R(1, 2), R(2, 2));  // α around Z
                angles[1] = safe_atan2(-R(0, 2), cy);       // β around Y
                angles[2] = safe_atan2(R(0, 1), R(0, 0));  // γ around X
            } else {
                // Gimbal lock
                angles[0] = safe_atan2(-R(2, 1), R(1, 1));
                angles[1] = safe_atan2(-R(0, 2), cy);
                angles[2] = 0.0f;
            }
        }
        else if (upper_seq == "XZY") {
            float cz = std::sqrt(R(0, 0) * R(0, 0) + R(2, 0) * R(2, 0));

            if (cz > 1e-6f) {
                angles[0] = safe_atan2(-R(1, 2), R(1, 1));
                angles[1] = safe_atan2(R(1, 0), cz);
                angles[2] = safe_atan2(-R(2, 0), R(0, 0));
            } else {
                angles[0] = safe_atan2(R(2, 1), R(2, 2));
                angles[1] = safe_atan2(R(1, 0), cz);
                angles[2] = 0.0f;
            }
        }
        else if (upper_seq == "YXZ") {
            float cx = std::sqrt(R(1, 1) * R(1, 1) + R(1, 2) * R(1, 2));

            if (cx > 1e-6f) {
                angles[0] = safe_atan2(R(0, 2), R(2, 2));
                angles[1] = safe_atan2(-R(1, 2), cx);
                angles[2] = safe_atan2(R(1, 0), R(1, 1));
            } else {
                angles[0] = safe_atan2(-R(2, 0), R(0, 0));
                angles[1] = safe_atan2(-R(1, 2), cx);
                angles[2] = 0.0f;
            }
        }
        else if (upper_seq == "YZX") {
            float cz = std::sqrt(R(1, 1) * R(1, 1) + R(2, 1) * R(2, 1));

            if (cz > 1e-6f) {
                angles[0] = safe_atan2(-R(0, 1), R(1, 1));
                angles[1] = safe_atan2(R(2, 1), cz);
                angles[2] = safe_atan2(-R(2, 0), R(2, 2));
            } else {
                angles[0] = safe_atan2(R(0, 2), R(0, 0));
                angles[1] = safe_atan2(R(2, 1), cz);
                angles[2] = 0.0f;
            }
        }
        else if (upper_seq == "ZXY") {
            float cx = std::sqrt(R(2, 2) * R(2, 2) + R(2, 0) * R(2, 0));

            if (cx > 1e-6f) {
                angles[0] = safe_atan2(-R(0, 1), R(1, 1));
                angles[1] = safe_atan2(R(2, 1), cx);
                angles[2] = safe_atan2(-R(2, 0), R(2, 2));
            } else {
                angles[0] = safe_atan2(R(1, 0), R(0, 0));
                angles[1] = safe_atan2(R(2, 1), cx);
                angles[2] = 0.0f;
            }
        }
        else {
            throw std::invalid_argument("Unsupported Euler sequence: " + seq);
        }

        return angles;
    }

    // Extract Euler angles for extrinsic rotation sequence
    std::array<float, 3> extractExtrinsic(const std::string& seq) const {
        // Extrinsic 'ZYX' = Intrinsic 'xyz' (reverse order and lowercase)
        // Convert to intrinsic sequence by reversing order
        std::string intrinsic_seq;
        for (int i = seq.length() - 1; i >= 0; i--) {
            intrinsic_seq += std::tolower(seq[i]);
        }

        auto angles = extractIntrinsic(intrinsic_seq);

        // Reverse the angle order to match extrinsic convention
        std::reverse(angles.begin(), angles.end());

        return angles;
    }

public:
    // Constructor from quaternion [w, x, y, z]
    RotationEuler(float w, float x, float y, float z)
        : qw(w), qx(x), qy(y), qz(z) {
        // Normalize quaternion
        float norm = std::sqrt(qw*qw + qx*qx + qy*qy + qz*qz);
        qw /= norm;
        qx /= norm;
        qy /= norm;
        qz /= norm;
    }

    // Constructor from rotation matrix
    RotationEuler(const Eigen::Matrix3f& R) {
        // Convert rotation matrix to quaternion
        float trace = R(0, 0) + R(1, 1) + R(2, 2);

        if (trace > 0) {
            float s = 0.5f / std::sqrt(trace + 1.0f);
            qw = 0.25f / s;
            qx = (R(2, 1) - R(1, 2)) * s;
            qy = (R(0, 2) - R(2, 0)) * s;
            qz = (R(1, 0) - R(0, 1)) * s;
        } else if (R(0, 0) > R(1, 1) && R(0, 0) > R(2, 2)) {
            float s = 2.0f * std::sqrt(1.0f + R(0, 0) - R(1, 1) - R(2, 2));
            qw = (R(2, 1) - R(1, 2)) / s;
            qx = 0.25f * s;
            qy = (R(0, 1) + R(1, 0)) / s;
            qz = (R(0, 2) + R(2, 0)) / s;
        } else if (R(1, 1) > R(2, 2)) {
            float s = 2.0f * std::sqrt(1.0f + R(1, 1) - R(0, 0) - R(2, 2));
            qw = (R(0, 2) - R(2, 0)) / s;
            qx = (R(0, 1) + R(1, 0)) / s;
            qy = 0.25f * s;
            qz = (R(1, 2) + R(2, 1)) / s;
        } else {
            float s = 2.0f * std::sqrt(1.0f + R(2, 2) - R(0, 0) - R(1, 1));
            qw = (R(1, 0) - R(0, 1)) / s;
            qx = (R(0, 2) + R(2, 0)) / s;
            qy = (R(1, 2) + R(2, 1)) / s;
            qz = 0.25f * s;
        }
    }

    /**
     * Convert rotation to Euler angles
     *
     * @param seq: Sequence of axes for rotations
     *             - Uppercase (e.g., 'ZYX'): Extrinsic rotations (固定坐标系)
     *             - Lowercase (e.g., 'zyx'): Intrinsic rotations (相对坐标系)
     * @param degrees: If true, return angles in degrees; otherwise radians
     * @return: Array of three Euler angles [angle1, angle2, angle3]
     *
     * Examples:
     *   as_euler("ZYX") - Extrinsic: rotate around fixed Z, then fixed Y, then fixed X
     *   as_euler("zyx") - Intrinsic: rotate around z, then new y, then new x
     */
    std::array<float, 3> as_euler(const std::string& seq, bool degrees = false) const {
        if (seq.length() != 3) {
            throw std::invalid_argument("Sequence must be 3 characters");
        }

        std::array<float, 3> angles;

        // Check if uppercase (extrinsic) or lowercase (intrinsic)
        bool is_extrinsic = std::isupper(seq[0]);

        // Verify all characters are consistent
        // for (char c : seq) {
        //     if (is_extrinsic != std::isupper(c)) {
        //         throw std::invalid_argument("Sequence must be all uppercase or all lowercase");
        //     }
        // }

        if (is_extrinsic) {
            angles = extractExtrinsic(seq);
        } else {
            angles = extractIntrinsic(seq);
        }

        // Convert to degrees if requested
        if (degrees) {
            for (auto& angle : angles) {
                angle = angle * 180.0f / M_PI;
            }
        }

        return angles;
    }
};

#endif // ROTATION_EULER_H
