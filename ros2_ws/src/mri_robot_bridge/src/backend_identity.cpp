// Copyright 2026 CortexNav contributors
// SPDX-License-Identifier: Apache-2.0

#include "mri_robot_bridge/backend_identity.hpp"

#include <tinyxml2.h>

#include <sstream>

namespace mri_robot_bridge
{
namespace
{

std::string trimmed(const char * text)
{
  if (text == nullptr) {
    return {};
  }
  std::string value(text);
  const auto first = value.find_first_not_of(" \t\r\n");
  if (first == std::string::npos) {
    return {};
  }
  const auto last = value.find_last_not_of(" \t\r\n");
  return value.substr(first, last - first + 1);
}

std::string attribute(const tinyxml2::XMLElement * element, const char * name)
{
  const char * value = element->Attribute(name);
  return value == nullptr ? std::string() : std::string(value);
}

}  // namespace

bool parseDescribedHardware(
  const std::string & urdf_xml, std::vector<DescribedHardware> & hardware, std::string & error)
{
  hardware.clear();
  tinyxml2::XMLDocument document;
  if (document.Parse(urdf_xml.c_str(), urdf_xml.size()) != tinyxml2::XML_SUCCESS) {
    error = "the robot description is not well-formed XML";
    return false;
  }
  const tinyxml2::XMLElement * robot = document.FirstChildElement("robot");
  if (robot == nullptr) {
    error = "the robot description has no <robot> root element";
    return false;
  }
  for (const tinyxml2::XMLElement * control = robot->FirstChildElement("ros2_control");
    control != nullptr; control = control->NextSiblingElement("ros2_control"))
  {
    DescribedHardware item;
    item.name = attribute(control, "name");
    item.type = attribute(control, "type");
    const tinyxml2::XMLElement * hw = control->FirstChildElement("hardware");
    if (hw != nullptr) {
      // A block may only name one plugin. Several <plugin> elements are joined so that an
      // unexpected extra one is seen and rejected by the comparison.
      std::string joined;
      for (const tinyxml2::XMLElement * plugin = hw->FirstChildElement("plugin");
        plugin != nullptr; plugin = plugin->NextSiblingElement("plugin"))
      {
        if (!joined.empty()) {
          joined += ",";
        }
        joined += trimmed(plugin->GetText());
      }
      item.plugin = joined;
    }
    hardware.push_back(item);
  }
  error.clear();
  return true;
}

BackendVerdict evaluateBackend(
  const std::vector<DescribedHardware> & described, const std::vector<LoadedHardware> & loaded)
{
  BackendVerdict verdict;
  verdict.complete = true;
  const std::string expected(kMockHardwarePlugin);

  for (const auto & item : described) {
    if (item.plugin != expected) {
      verdict.violation = true;
      verdict.plugin = item.plugin;
      std::ostringstream text;
      text << "the loaded robot description declares hardware plugin '" << item.plugin <<
        "' for ros2_control block '" << item.name << "'; only '" << expected << "' is allowed";
      verdict.detail = text.str();
      return verdict;
    }
  }
  for (const auto & item : loaded) {
    if (item.plugin != expected) {
      verdict.violation = true;
      verdict.plugin = item.plugin;
      std::ostringstream text;
      text << "the controller manager has loaded hardware component '" << item.name <<
        "' with plugin '" << item.plugin << "'; only '" << expected << "' is allowed";
      verdict.detail = text.str();
      return verdict;
    }
  }
  if (described.empty()) {
    verdict.detail = "the loaded robot description has no ros2_control hardware block";
    return verdict;
  }
  if (loaded.empty()) {
    verdict.detail = "the controller manager reports no hardware component";
    return verdict;
  }
  verdict.verified = true;
  verdict.plugin = expected;
  std::ostringstream text;
  text << described.size() << " described and " << loaded.size() <<
    " loaded hardware component(s), all '" << expected << "'";
  verdict.detail = text.str();
  return verdict;
}

}  // namespace mri_robot_bridge
