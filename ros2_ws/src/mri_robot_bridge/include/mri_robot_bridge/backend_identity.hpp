// Copyright 2026 CortexNav contributors
// SPDX-License-Identifier: Apache-2.0

#ifndef MRI_ROBOT_BRIDGE__BACKEND_IDENTITY_HPP_
#define MRI_ROBOT_BRIDGE__BACKEND_IDENTITY_HPP_

#include <string>
#include <vector>

namespace mri_robot_bridge
{

/// The only ros2_control hardware plugin this project may run on. It is a constant on
/// purpose: there is no parameter that selects another backend.
inline constexpr char kMockHardwarePlugin[] = "mock_components/GenericSystem";

/// One `<ros2_control>` block of a robot description.
struct DescribedHardware
{
  std::string name;
  std::string type;
  std::string plugin;
};

/// One hardware component as reported by the controller manager.
struct LoadedHardware
{
  std::string name;
  std::string type;
  std::string plugin;
  std::string state;
};

/// Outcome of the backend identity check.
struct BackendVerdict
{
  /// Both sources were read.
  bool complete = false;
  /// Every described and every loaded hardware component is the mock plugin, and at least
  /// one of each exists.
  bool verified = false;
  /// A hardware plugin other than the mock one was found. This is never cleared.
  bool violation = false;
  /// The plugin found (the offending one when there is a violation).
  std::string plugin;
  std::string detail;
};

/// Parse the `<ros2_control>` hardware blocks out of URDF text.
/// Returns false and sets `error` when the text is not well-formed XML with a robot root.
bool parseDescribedHardware(
  const std::string & urdf_xml, std::vector<DescribedHardware> & hardware, std::string & error);

/// Decide whether the described and the loaded hardware are the mock backend.
BackendVerdict evaluateBackend(
  const std::vector<DescribedHardware> & described, const std::vector<LoadedHardware> & loaded);

}  // namespace mri_robot_bridge

#endif  // MRI_ROBOT_BRIDGE__BACKEND_IDENTITY_HPP_
