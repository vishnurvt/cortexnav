// Copyright 2026 CortexNav contributors
// SPDX-License-Identifier: Apache-2.0

#include "mri_robot_bridge/json_writer.hpp"

#include <cmath>
#include <cstdio>

namespace mri_robot_bridge
{

std::string jsonEscape(const std::string & text)
{
  std::string out;
  out.reserve(text.size() + 8);
  for (const unsigned char c : text) {
    switch (c) {
      case '"': out += "\\\""; break;
      case '\\': out += "\\\\"; break;
      case '\n': out += "\\n"; break;
      case '\r': out += "\\r"; break;
      case '\t': out += "\\t"; break;
      default:
        if (c < 0x20) {
          char buffer[8];
          std::snprintf(buffer, sizeof(buffer), "\\u%04x", c);
          out += buffer;
        } else {
          out += static_cast<char>(c);
        }
    }
  }
  return out;
}

std::string jsonNumber(double value)
{
  if (!std::isfinite(value)) {
    return "null";
  }
  char buffer[40];
  std::snprintf(buffer, sizeof(buffer), "%.17g", value);
  return buffer;
}

JsonObject & JsonObject::add(const std::string & key, const std::string & value)
{
  members_.push_back("\"" + jsonEscape(key) + "\":\"" + jsonEscape(value) + "\"");
  return *this;
}

JsonObject & JsonObject::add(const std::string & key, const char * value)
{
  return add(key, std::string(value == nullptr ? "" : value));
}

JsonObject & JsonObject::add(const std::string & key, double value)
{
  members_.push_back("\"" + jsonEscape(key) + "\":" + jsonNumber(value));
  return *this;
}

JsonObject & JsonObject::add(const std::string & key, std::int64_t value)
{
  members_.push_back("\"" + jsonEscape(key) + "\":" + std::to_string(value));
  return *this;
}

JsonObject & JsonObject::add(const std::string & key, bool value)
{
  members_.push_back("\"" + jsonEscape(key) + "\":" + (value ? "true" : "false"));
  return *this;
}

JsonObject & JsonObject::add(const std::string & key, const std::vector<std::string> & values)
{
  std::string array = "[";
  for (std::size_t i = 0; i < values.size(); ++i) {
    if (i > 0) {
      array += ",";
    }
    array += "\"" + jsonEscape(values[i]) + "\"";
  }
  array += "]";
  members_.push_back("\"" + jsonEscape(key) + "\":" + array);
  return *this;
}

JsonObject & JsonObject::add(const std::string & key, const std::vector<double> & values)
{
  std::string array = "[";
  for (std::size_t i = 0; i < values.size(); ++i) {
    if (i > 0) {
      array += ",";
    }
    array += jsonNumber(values[i]);
  }
  array += "]";
  members_.push_back("\"" + jsonEscape(key) + "\":" + array);
  return *this;
}

std::string JsonObject::str() const
{
  if (members_.empty()) {
    return {};
  }
  std::string out = "{";
  for (std::size_t i = 0; i < members_.size(); ++i) {
    if (i > 0) {
      out += ",";
    }
    out += members_[i];
  }
  out += "}";
  return out;
}

}  // namespace mri_robot_bridge
