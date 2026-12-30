// Copyright 2026 CortexNav contributors
// SPDX-License-Identifier: Apache-2.0

/// \file
/// Survey which pairs of robot links can collide, to decide which self-collision checks
/// the semantic description may disable.
///
/// The method is the one of the setup tool that ships with MoveIt, written out so that it can be
/// run and repeated from the command line with a fixed random seed:
///
///   1. Pairs of links joined through joints with no collision geometry in between are
///      "Adjacent" and are not checked.
///   2. Random joint configurations are drawn uniformly inside the joint position limits
///      of the description. For each one, MoveIt's collision checker (FCL) reports every
///      colliding pair among the remaining pairs.
///   3. A pair never seen in collision is "Never". A pair in collision in at least the
///      given fraction of configurations is "Always". Every other pair stays checked.
///
/// Usage:
///   collision_pair_survey --urdf <robot.urdf> --srdf <groups.srdf>
///                         [--trials 20000] [--seed 20260101] [--always-fraction 0.95]
///
/// The report is written to standard output as JSON. Exit code 0 on success.

#include <algorithm>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <iterator>
#include <map>
#include <memory>
#include <set>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

#include <moveit/collision_detection/collision_common.h>
#include <moveit/collision_detection/collision_matrix.h>
#include <moveit/planning_scene/planning_scene.h>
#include <moveit/robot_model/robot_model.h>
#include <moveit/robot_state/robot_state.h>
#include <random_numbers/random_numbers.h>
#include <srdfdom/model.h>
#include <urdf/model.h>

#include "mri_robot_bridge/json_writer.hpp"

namespace
{

using LinkPair = std::pair<std::string, std::string>;

struct Options
{
  std::string urdf_path;
  std::string srdf_path;
  std::uint32_t trials = 20000;
  std::uint32_t seed = 20260101;
  double always_fraction = 0.95;
};

LinkPair orderedPair(const std::string & a, const std::string & b)
{
  return a < b ? LinkPair(a, b) : LinkPair(b, a);
}

bool readFile(const std::string & path, std::string & text)
{
  std::ifstream stream(path);
  if (!stream) {
    return false;
  }
  text.assign(std::istreambuf_iterator<char>(stream), std::istreambuf_iterator<char>());
  return true;
}

bool parseOptions(int argc, char ** argv, Options & options, std::string & error)
{
  for (int i = 1; i < argc; ++i) {
    const std::string flag = argv[i];
    if (i + 1 >= argc) {
      error = "missing value for " + flag;
      return false;
    }
    const std::string value = argv[++i];
    try {
      if (flag == "--urdf") {
        options.urdf_path = value;
      } else if (flag == "--srdf") {
        options.srdf_path = value;
      } else if (flag == "--trials") {
        options.trials = static_cast<std::uint32_t>(std::stoul(value));
      } else if (flag == "--seed") {
        options.seed = static_cast<std::uint32_t>(std::stoul(value));
      } else if (flag == "--always-fraction") {
        options.always_fraction = std::stod(value);
      } else {
        error = "unknown option " + flag;
        return false;
      }
    } catch (const std::exception &) {
      error = "the value of " + flag + " is not a number";
      return false;
    }
  }
  if (options.urdf_path.empty() || options.srdf_path.empty()) {
    error = "--urdf and --srdf are required";
    return false;
  }
  if (options.trials == 0 || options.always_fraction <= 0.0 || options.always_fraction > 1.0) {
    error = "--trials must be positive and --always-fraction must be in (0, 1]";
    return false;
  }
  return true;
}

/// Links with collision geometry that are joined through joints with no collision
/// geometry in between.
std::set<LinkPair> adjacentPairs(const moveit::core::RobotModel & model)
{
  std::set<LinkPair> pairs;
  for (const moveit::core::LinkModel * link : model.getLinkModelsWithCollisionGeometry()) {
    const moveit::core::LinkModel * ancestor = link->getParentLinkModel();
    while (ancestor != nullptr && ancestor->getShapes().empty()) {
      ancestor = ancestor->getParentLinkModel();
    }
    if (ancestor != nullptr) {
      pairs.insert(orderedPair(link->getName(), ancestor->getName()));
    }
  }
  return pairs;
}

}  // namespace

int main(int argc, char ** argv)
{
  Options options;
  std::string error;
  if (!parseOptions(argc, argv, options, error)) {
    std::cerr << "collision_pair_survey: " << error << "\n";
    return 2;
  }
  std::string urdf_xml;
  std::string srdf_xml;
  if (!readFile(options.urdf_path, urdf_xml) || !readFile(options.srdf_path, srdf_xml)) {
    std::cerr << "collision_pair_survey: cannot read the URDF or the SRDF file\n";
    return 1;
  }
  auto urdf_model = std::make_shared<urdf::Model>();
  auto srdf_model = std::make_shared<srdf::Model>();
  if (!urdf_model->initString(urdf_xml) || !srdf_model->initString(*urdf_model, srdf_xml)) {
    std::cerr << "collision_pair_survey: the URDF or the SRDF could not be parsed\n";
    return 1;
  }
  const auto robot_model = std::make_shared<moveit::core::RobotModel>(urdf_model, srdf_model);
  planning_scene::PlanningScene scene(robot_model);

  std::vector<std::string> links;
  for (const moveit::core::LinkModel * link : robot_model->getLinkModelsWithCollisionGeometry()) {
    links.push_back(link->getName());
  }
  std::sort(links.begin(), links.end());

  // Only the pairs under survey are checked: adjacent pairs are allowed to touch.
  const std::set<LinkPair> adjacent = adjacentPairs(*robot_model);
  collision_detection::AllowedCollisionMatrix matrix(links, false);
  for (const LinkPair & pair : adjacent) {
    matrix.setEntry(pair.first, pair.second, true);
  }

  std::map<LinkPair, std::uint32_t> collisions;
  for (std::size_t i = 0; i < links.size(); ++i) {
    for (std::size_t j = i + 1; j < links.size(); ++j) {
      const LinkPair pair(links[i], links[j]);
      if (adjacent.count(pair) == 0) {
        collisions[pair] = 0;
      }
    }
  }

  collision_detection::CollisionRequest request;
  request.contacts = true;
  request.max_contacts = collisions.size();
  request.max_contacts_per_pair = 1;

  random_numbers::RandomNumberGenerator generator(options.seed);
  moveit::core::RobotState state(robot_model);
  state.setToDefaultValues();
  std::vector<double> positions;
  for (std::uint32_t trial = 0; trial < options.trials; ++trial) {
    for (const moveit::core::JointModel * joint : robot_model->getActiveJointModels()) {
      positions.resize(joint->getVariableCount());
      joint->getVariableRandomPositions(generator, positions.data());
      state.setJointPositions(joint, positions.data());
    }
    state.update();
    collision_detection::CollisionResult result;
    scene.checkSelfCollision(request, result, state, matrix);
    for (const auto & contact : result.contacts) {
      const auto found = collisions.find(orderedPair(contact.first.first, contact.first.second));
      if (found != collisions.end()) {
        ++found->second;
      }
    }
  }

  std::ostringstream out;
  out << "{\n  \"method\": \"uniform random joint configurations inside the URDF position limits, "
      << "FCL self-collision check per configuration\",\n";
  out << "  \"trials\": " << options.trials << ",\n  \"seed\": " << options.seed << ",\n";
  out << "  \"always_fraction\": " << mri_robot_bridge::jsonNumber(options.always_fraction) << ",\n";
  out << "  \"links_with_collision_geometry\": [";
  for (std::size_t i = 0; i < links.size(); ++i) {
    out << (i ? ", " : "") << "\"" << mri_robot_bridge::jsonEscape(links[i]) << "\"";
  }
  out << "],\n  \"pairs\": [\n";
  bool first = true;
  const auto emit = [&](const LinkPair & pair, const std::string & verdict, std::uint32_t count, bool counted) {
      out << (first ? "" : ",\n") << "    {\"link1\": \"" << mri_robot_bridge::jsonEscape(pair.first)
          << "\", \"link2\": \"" << mri_robot_bridge::jsonEscape(pair.second) << "\", \"verdict\": \""
          << verdict << "\"";
      if (counted) {
        out << ", \"collisions\": " << count << ", \"fraction\": "
            << mri_robot_bridge::jsonNumber(static_cast<double>(count) / options.trials);
      }
      out << "}";
      first = false;
    };
  for (const LinkPair & pair : adjacent) {
    emit(pair, "Adjacent", 0, false);
  }
  for (const auto & entry : collisions) {
    const double fraction = static_cast<double>(entry.second) / options.trials;
    const std::string verdict =
      entry.second == 0 ? "Never" : (fraction >= options.always_fraction ? "Always" : "Checked");
    emit(entry.first, verdict, entry.second, true);
  }
  out << "\n  ]\n}\n";
  std::cout << out.str();
  return 0;
}
