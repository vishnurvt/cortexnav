// Copyright 2026 CortexNav contributors
// SPDX-License-Identifier: Apache-2.0

/// \file
/// Publishes ROS time on /clock from CLOCK_MONOTONIC_RAW.
///
/// Trajectory execution follows ROS time: the trajectory controller samples the
/// trajectory at "now". By default ROS time is the wall clock, and a wall clock can be
/// stepped (time synchronisation; some virtual machines step it by seconds at a time). A
/// step in the middle of a trajectory makes the simulated robot jump along it, or makes
/// the controller abort it. The nodes of the robot stack therefore run with use_sim_time
/// and take their time from this node:
///
///   ROS time = wall clock when this node started + CLOCK_MONOTONIC_RAW elapsed since then
///
/// so ROS time looks like wall time, never steps, and advances at the hardware rate.
///
/// Parameter: rate_hz (default 500), the publishing rate. ROS time is as fine-grained as
/// this rate.

#include <time.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <memory>
#include <thread>

#include <rclcpp/rclcpp.hpp>
#include <rosgraph_msgs/msg/clock.hpp>

namespace
{

std::int64_t readClockNs(clockid_t clock)
{
  timespec now{};
  clock_gettime(clock, &now);
  return static_cast<std::int64_t>(now.tv_sec) * 1000000000LL + static_cast<std::int64_t>(now.tv_nsec);
}

}  // namespace

int main(int argc, char ** argv)
{
  rclcpp::init(argc, argv);
  auto node = std::make_shared<rclcpp::Node>("cortexnav_clock");
  if (node->get_parameter("use_sim_time").as_bool()) {
    RCLCPP_FATAL(node->get_logger(), "the clock publisher must not run with use_sim_time");
    rclcpp::shutdown();
    return 1;
  }
  const double rate_hz = std::clamp(node->declare_parameter("rate_hz", 500.0), 10.0, 5000.0);
  auto publisher = node->create_publisher<rosgraph_msgs::msg::Clock>("/clock", rclcpp::ClockQoS());

  const std::int64_t wall_start_ns = readClockNs(CLOCK_REALTIME);
  const std::int64_t raw_start_ns = readClockNs(CLOCK_MONOTONIC_RAW);
  RCLCPP_INFO(
    node->get_logger(), "publishing /clock from CLOCK_MONOTONIC_RAW at %.0f Hz", rate_hz);

  std::atomic<bool> running{true};
  std::thread ticker([&]() {
      const auto period = std::chrono::nanoseconds(static_cast<std::int64_t>(1.0e9 / rate_hz));
      rosgraph_msgs::msg::Clock message;
      while (running.load() && rclcpp::ok()) {
        const std::int64_t now_ns = wall_start_ns + (readClockNs(CLOCK_MONOTONIC_RAW) - raw_start_ns);
        message.clock.sec = static_cast<std::int32_t>(now_ns / 1000000000LL);
        message.clock.nanosec = static_cast<std::uint32_t>(now_ns % 1000000000LL);
        publisher->publish(message);
        std::this_thread::sleep_for(period);
      }
    });

  rclcpp::spin(node);
  running.store(false);
  ticker.join();
  rclcpp::shutdown();
  return 0;
}
