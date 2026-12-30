// Copyright 2026 CortexNav contributors
// SPDX-License-Identifier: Apache-2.0

#include <gtest/gtest.h>

#include <string>
#include <vector>

#include "mri_robot_bridge/backend_identity.hpp"
#include "mri_robot_bridge/json_writer.hpp"

using mri_robot_bridge::DescribedHardware;
using mri_robot_bridge::LoadedHardware;

namespace
{

std::string urdfWithPlugin(const std::string & plugin)
{
  return "<?xml version=\"1.0\"?><robot name=\"r\"><link name=\"a\"/>"
         "<ros2_control name=\"arm\" type=\"system\"><hardware><plugin> " + plugin +
         " </plugin></hardware></ros2_control></robot>";
}

}  // namespace

TEST(BackendIdentity, ParsesMockPlugin)
{
  std::vector<DescribedHardware> hardware;
  std::string error;
  ASSERT_TRUE(mri_robot_bridge::parseDescribedHardware(
      urdfWithPlugin("mock_components/GenericSystem"), hardware, error));
  ASSERT_EQ(hardware.size(), 1u);
  EXPECT_EQ(hardware[0].name, "arm");
  EXPECT_EQ(hardware[0].type, "system");
  EXPECT_EQ(hardware[0].plugin, "mock_components/GenericSystem");
}

TEST(BackendIdentity, RejectsMalformedXml)
{
  std::vector<DescribedHardware> hardware;
  std::string error;
  EXPECT_FALSE(mri_robot_bridge::parseDescribedHardware("<robot><link", hardware, error));
  EXPECT_FALSE(error.empty());
  EXPECT_FALSE(mri_robot_bridge::parseDescribedHardware("<other/>", hardware, error));
}

TEST(BackendIdentity, VerifiesOnlyWhenBothSourcesAreMock)
{
  const std::vector<DescribedHardware> described{{"arm", "system", "mock_components/GenericSystem"}};
  const std::vector<LoadedHardware> loaded{
    {"arm", "system", "mock_components/GenericSystem", "active"}};
  const auto verdict = mri_robot_bridge::evaluateBackend(described, loaded);
  EXPECT_TRUE(verdict.verified);
  EXPECT_FALSE(verdict.violation);
  EXPECT_EQ(verdict.plugin, "mock_components/GenericSystem");
}

TEST(BackendIdentity, FlagsRealDriverInDescription)
{
  std::vector<DescribedHardware> described;
  std::string error;
  ASSERT_TRUE(mri_robot_bridge::parseDescribedHardware(
      urdfWithPlugin("ur_robot_driver/URPositionHardwareInterface"), described, error));
  const std::vector<LoadedHardware> loaded{
    {"arm", "system", "mock_components/GenericSystem", "active"}};
  const auto verdict = mri_robot_bridge::evaluateBackend(described, loaded);
  EXPECT_FALSE(verdict.verified);
  EXPECT_TRUE(verdict.violation);
  EXPECT_EQ(verdict.plugin, "ur_robot_driver/URPositionHardwareInterface");
}

TEST(BackendIdentity, FlagsRealDriverInLoadedComponents)
{
  const std::vector<DescribedHardware> described{{"arm", "system", "mock_components/GenericSystem"}};
  const std::vector<LoadedHardware> loaded{
    {"arm", "system", "ur_robot_driver/URPositionHardwareInterface", "active"}};
  const auto verdict = mri_robot_bridge::evaluateBackend(described, loaded);
  EXPECT_FALSE(verdict.verified);
  EXPECT_TRUE(verdict.violation);
}

TEST(BackendIdentity, TwoPluginsInOneBlockAreRejected)
{
  const std::string urdf =
    "<robot name=\"r\"><ros2_control name=\"arm\" type=\"system\"><hardware>"
    "<plugin>mock_components/GenericSystem</plugin><plugin>other/Driver</plugin>"
    "</hardware></ros2_control></robot>";
  std::vector<DescribedHardware> described;
  std::string error;
  ASSERT_TRUE(mri_robot_bridge::parseDescribedHardware(urdf, described, error));
  const std::vector<LoadedHardware> loaded{
    {"arm", "system", "mock_components/GenericSystem", "active"}};
  EXPECT_TRUE(mri_robot_bridge::evaluateBackend(described, loaded).violation);
}

TEST(BackendIdentity, EmptySourcesAreNotVerified)
{
  const std::vector<DescribedHardware> described{{"arm", "system", "mock_components/GenericSystem"}};
  const std::vector<LoadedHardware> loaded{
    {"arm", "system", "mock_components/GenericSystem", "active"}};
  EXPECT_FALSE(mri_robot_bridge::evaluateBackend({}, loaded).verified);
  EXPECT_FALSE(mri_robot_bridge::evaluateBackend(described, {}).verified);
  EXPECT_FALSE(mri_robot_bridge::evaluateBackend({}, {}).violation);
}

TEST(JsonWriter, EscapesAndFormats)
{
  mri_robot_bridge::JsonObject object;
  object.add("text", std::string("a\"b\\c\nd"))
  .add("number", 0.5)
  .add("stamp_ns", std::int64_t{9007199254740993})
  .add("flag", true)
  .add("names", std::vector<std::string>{"x", "y"})
  .add("values", std::vector<double>{1.0, 2.5});
  EXPECT_EQ(
    object.str(),
    "{\"text\":\"a\\\"b\\\\c\\nd\",\"number\":0.5,\"stamp_ns\":9007199254740993,\"flag\":true,"
    "\"names\":[\"x\",\"y\"],\"values\":[1,2.5]}");
  EXPECT_EQ(mri_robot_bridge::JsonObject().str(), "");
}

int main(int argc, char ** argv)
{
  ::testing::InitGoogleTest(&argc, argv);
  return RUN_ALL_TESTS();
}
