#include "common/robot_model/rotation_euler.h"

#include <array>
#include <iostream>
#include <stdexcept>

namespace {
constexpr float kPi = 3.14159265358979323846f;
constexpr float kTwoPi = 2.0f * kPi;
constexpr float kTolerance = 1e-5f;

void require(bool condition, const char* message)
{
    if (!condition) throw std::runtime_error(message);
}

Eigen::Matrix3f xyzMatrix(const std::array<float, 3>& angles)
{
    return (Eigen::AngleAxisf(angles[2], Eigen::Vector3f::UnitZ()) *
            Eigen::AngleAxisf(angles[1], Eigen::Vector3f::UnitY()) *
            Eigen::AngleAxisf(angles[0], Eigen::Vector3f::UnitX())).toRotationMatrix();
}

void checkQuaternionAndMatrixAgreement()
{
    constexpr std::array<std::array<float, 3>, 6> kAngles{{
        {{0.2f, -0.3f, 0.4f}}, {{0.0f, kPi / 2.0f, 0.0f}},
        {{0.0f, -kPi / 2.0f, 0.0f}}, {{kPi, 0.0f, 0.0f}},
        {{0.0f, 0.0f, kPi}}, {{0.0f, kPi, 0.0f}}
    }};
    constexpr std::array<const char*, 12> kSequences{{
        "xyz", "xzy", "yxz", "yzx", "zxy", "zyx",
        "XYZ", "XZY", "YXZ", "YZX", "ZXY", "ZYX"
    }};
    constexpr float kQuaternionScale = 3.0f;
    for (const auto& angles : kAngles) {
        const auto matrix = xyzMatrix(angles);
        const Eigen::Quaternionf quaternion(matrix);
        const RotationEuler from_matrix(matrix);
        const RotationEuler from_quaternion(kQuaternionScale * quaternion.w(),
            kQuaternionScale * quaternion.x(), kQuaternionScale * quaternion.y(),
            kQuaternionScale * quaternion.z());
        for (const auto* sequence : kSequences) {
            const auto actual = from_matrix.as_euler(sequence);
            const auto normalized = from_quaternion.as_euler(sequence);
            for (std::size_t axis = 0; axis < actual.size(); ++axis) {
                require(std::abs(std::remainder(actual[axis] - normalized[axis], kTwoPi)) < kTolerance,
                        "Matrix and scaled-quaternion constructors disagree");
            }
        }
        const auto actual = from_matrix.as_euler("xyz");
        require(xyzMatrix(actual).isApprox(matrix, kTolerance),
                "XYZ angles failed independent rotation reconstruction");
    }
}

void checkUnitsIdentityAndRejectedSequences()
{
    const RotationEuler identity(1.0f, 0.0f, 0.0f, 0.0f);
    for (const char* sequence : {"xyz", "xzy", "yxz", "yzx", "zxy", "zyx"}) {
        const auto angles = identity.as_euler(sequence);
        for (const float angle : angles) require(std::abs(angle) < kTolerance, "Identity not zero");
    }
    const RotationEuler quarter_turn(xyzMatrix({kPi / 2.0f, 0.0f, 0.0f}));
    const auto radians = quarter_turn.as_euler("xyz");
    const auto degrees = quarter_turn.as_euler("xyz", true);
    constexpr float kDegreeScale = 180.0f / kPi;
    for (std::size_t axis = 0; axis < radians.size(); ++axis) {
        require(std::abs(degrees[axis] - radians[axis] * kDegreeScale) < kTolerance,
                "Degree output does not match radian conversion");
    }
    for (const char* invalid : {"", "xy", "xyzx", "xxx", "XYX", "abc"}) {
        bool rejected = false;
        try {
            identity.as_euler(invalid);
        } catch (const std::invalid_argument&) {
            rejected = true;
        }
        require(rejected, "Unsupported Euler sequence accepted");
    }
}
}  // namespace

int main()
{
    try {
        checkQuaternionAndMatrixAgreement();
        checkUnitsIdentityAndRejectedSequences();
        std::cout << "Euler constructor, XYZ reconstruction and sequence contracts passed\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "rotation_euler_contract_test: " << error.what() << '\n';
        return 1;
    }
}
