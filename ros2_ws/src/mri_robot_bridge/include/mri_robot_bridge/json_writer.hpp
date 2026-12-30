// Copyright 2026 CortexNav contributors
// SPDX-License-Identifier: Apache-2.0

#ifndef MRI_ROBOT_BRIDGE__JSON_WRITER_HPP_
#define MRI_ROBOT_BRIDGE__JSON_WRITER_HPP_

#include <cstdint>
#include <string>
#include <vector>

namespace mri_robot_bridge
{

/// Escape a string for use inside a JSON string literal (without the quotes).
std::string jsonEscape(const std::string & text);

/// Format a finite double as a JSON number; non-finite values become null.
std::string jsonNumber(double value);

/// Builder for a flat JSON object, used for the detail payload of bridge events.
class JsonObject
{
public:
  JsonObject & add(const std::string & key, const std::string & value);
  JsonObject & add(const std::string & key, const char * value);
  JsonObject & add(const std::string & key, double value);
  JsonObject & add(const std::string & key, std::int64_t value);
  JsonObject & add(const std::string & key, bool value);
  JsonObject & add(const std::string & key, const std::vector<std::string> & values);
  JsonObject & add(const std::string & key, const std::vector<double> & values);
  /// Serialise. An object with no members gives an empty string.
  std::string str() const;

private:
  std::vector<std::string> members_;
};

}  // namespace mri_robot_bridge

#endif  // MRI_ROBOT_BRIDGE__JSON_WRITER_HPP_
