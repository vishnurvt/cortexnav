// Copyright 2026 CortexNav contributors
// SPDX-License-Identifier: Apache-2.0

// MoveIt bridge node of the CortexNav navigation simulator.
//
// The node plans pointer-tip motions with MoveGroupInterface, stores each plan together
// with the start state and the scene revision it was made for, executes a stored plan
// only while both still hold, and stops an execution on request. It owns the workcell
// collision scene and its revision label. It runs on ros2_control mock hardware only and
// refuses to plan or execute until it has verified that.
//
// Conventions: lengths in metres, angles in radians. A pose named T_A_from_B maps points
// expressed in frame B into frame A. Monotonic times are seconds on CLOCK_MONOTONIC.

#include <Eigen/Geometry>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <functional>
#include <iomanip>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <random>
#include <set>
#include <sstream>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include <action_msgs/msg/goal_status.hpp>
#include <action_msgs/msg/goal_status_array.hpp>
#include <controller_manager_msgs/srv/list_controllers.hpp>
#include <controller_manager_msgs/srv/list_hardware_components.hpp>
#include <geometry_msgs/msg/pose.hpp>
#include <moveit/move_group_interface/move_group_interface.h>
#include <moveit/robot_model/robot_model.h>
#include <moveit/robot_model_loader/robot_model_loader.h>
#include <moveit/robot_state/conversions.h>
#include <moveit/robot_state/robot_state.h>
#include <moveit/utils/moveit_error_code.h>
#include <moveit_msgs/msg/collision_object.hpp>
#include <moveit_msgs/msg/planner_interface_description.hpp>
#include <moveit_msgs/msg/planning_scene.hpp>
#include <moveit_msgs/msg/planning_scene_components.hpp>
#include <moveit_msgs/srv/apply_planning_scene.hpp>
#include <moveit_msgs/srv/get_planning_scene.hpp>
#include <moveit_msgs/srv/get_position_ik.hpp>
#include <moveit_msgs/srv/get_state_validity.hpp>
#include <moveit_msgs/srv/query_planner_interfaces.hpp>
#include <rclcpp/rclcpp.hpp>
#include <rclcpp_action/rclcpp_action.hpp>
#include <sensor_msgs/msg/joint_state.hpp>
#include <shape_msgs/msg/mesh.hpp>
#include <shape_msgs/msg/solid_primitive.hpp>
#include <tf2_eigen/tf2_eigen.hpp>
#include <visualization_msgs/msg/marker_array.hpp>

#include "mri_robot_bridge/backend_identity.hpp"
#include "mri_robot_bridge/json_writer.hpp"
#include "mri_robot_msgs/action/execute_plan.hpp"
#include "mri_robot_msgs/msg/bridge_event.hpp"
#include "mri_robot_msgs/msg/bridge_status.hpp"
#include "mri_robot_msgs/msg/execution_timing.hpp"
#include "mri_robot_msgs/msg/scene_object.hpp"
#include "mri_robot_msgs/srv/get_state.hpp"
#include "mri_robot_msgs/srv/plan_to_pose.hpp"
#include "mri_robot_msgs/srv/set_scene.hpp"
#include "mri_robot_msgs/srv/stop_motion.hpp"

namespace mri_robot_bridge
{

using ExecutePlan = mri_robot_msgs::action::ExecutePlan;
using ExecuteGoalHandle = rclcpp_action::ServerGoalHandle<ExecutePlan>;
using moveit::planning_interface::MoveGroupInterface;
using mri_robot_msgs::msg::BridgeEvent;
using mri_robot_msgs::msg::BridgeStatus;
using mri_robot_msgs::msg::ExecutionTiming;
using mri_robot_msgs::msg::SceneObject;
using mri_robot_msgs::srv::GetState;
using mri_robot_msgs::srv::PlanToPose;
using mri_robot_msgs::srv::SetScene;
using mri_robot_msgs::srv::StopMotion;

namespace exec_state
{
constexpr char kPlanning[] = "PLANNING";
constexpr char kReady[] = "READY";
constexpr char kExecuting[] = "EXECUTING";
constexpr char kStopping[] = "STOPPING";
constexpr char kStopped[] = "STOPPED";
constexpr char kSucceeded[] = "SUCCEEDED";
constexpr char kAborted[] = "ABORTED";
constexpr char kUnknown[] = "UNKNOWN";
}  // namespace exec_state

namespace error_code
{
constexpr char kInvalidInput[] = "INVALID_INPUT";
constexpr char kRobotNotReady[] = "ROBOT_NOT_READY";
constexpr char kRobotBusy[] = "ROBOT_BUSY";
constexpr char kSceneRevisionMismatch[] = "SCENE_REVISION_MISMATCH";
constexpr char kSceneRejected[] = "SCENE_REJECTED";
constexpr char kTargetUnreachable[] = "TARGET_UNREACHABLE";
constexpr char kPlanNotFound[] = "PLAN_NOT_FOUND";
constexpr char kPlanInvalidated[] = "PLAN_INVALIDATED";
constexpr char kExecutionFailed[] = "EXECUTION_FAILED";
}  // namespace error_code

namespace
{

/// Reading of CLOCK_MONOTONIC_RAW in nanoseconds. Every age, timeout and measured duration
/// in this node uses this clock: it is not steered, and it is the same for every process
/// on the machine.
std::int64_t monoRawNs()
{
  timespec now{};
  clock_gettime(CLOCK_MONOTONIC_RAW, &now);
  return static_cast<std::int64_t>(now.tv_sec) * 1000000000LL + static_cast<std::int64_t>(now.tv_nsec);
}

/// Seconds from one CLOCK_MONOTONIC_RAW reading to a later one.
double secondsBetween(std::int64_t earlier_ns, std::int64_t later_ns)
{
  return static_cast<double>(later_ns - earlier_ns) * 1.0e-9;
}

std::string randomHex(std::size_t digits)
{
  static const char * kHex = "0123456789abcdef";
  std::random_device device;
  std::uniform_int_distribution<int> pick(0, 15);
  std::string out;
  for (std::size_t i = 0; i < digits; ++i) {
    out += kHex[pick(device)];
  }
  return out;
}

bool isFinite(const geometry_msgs::msg::Pose & pose)
{
  return std::isfinite(pose.position.x) && std::isfinite(pose.position.y) &&
         std::isfinite(pose.position.z) && std::isfinite(pose.orientation.x) &&
         std::isfinite(pose.orientation.y) && std::isfinite(pose.orientation.z) &&
         std::isfinite(pose.orientation.w);
}

double quaternionNorm(const geometry_msgs::msg::Quaternion & q)
{
  return std::sqrt(q.x * q.x + q.y * q.y + q.z * q.z + q.w * q.w);
}

/// Accept a quaternion whose norm is within 1e-6 of one and renormalise it exactly.
bool normaliseOrientation(geometry_msgs::msg::Pose & pose)
{
  const double norm = quaternionNorm(pose.orientation);
  if (!std::isfinite(norm) || std::abs(norm - 1.0) > 1e-6) {
    return false;
  }
  pose.orientation.x /= norm;
  pose.orientation.y /= norm;
  pose.orientation.z /= norm;
  pose.orientation.w /= norm;
  return true;
}

Eigen::Isometry3d toIsometry(const geometry_msgs::msg::Pose & pose)
{
  Eigen::Isometry3d out;
  tf2::fromMsg(pose, out);
  return out;
}

/// Position error (metres) and rotation angle (radians) between two poses.
std::pair<double, double> poseError(const Eigen::Isometry3d & actual, const Eigen::Isometry3d & expected)
{
  const double position = (actual.translation() - expected.translation()).norm();
  const Eigen::AngleAxisd delta(expected.linear().transpose() * actual.linear());
  return {position, std::abs(delta.angle())};
}

bool validIdentifier(const std::string & text, std::size_t max_length)
{
  if (text.empty() || text.size() > max_length) {
    return false;
  }
  return std::all_of(
    text.begin(), text.end(), [](unsigned char c) {
      return std::isalnum(c) != 0 || c == '_' || c == '-' || c == '.' || c == ':';
    });
}

struct PlanParameters
{
  std::string planner_id;
  double planning_time_s = 0.0;
  int planning_attempts = 0;
  double velocity_scaling = 0.0;
  double acceleration_scaling = 0.0;
  double position_tolerance_m = 0.0;
  double orientation_tolerance_rad = 0.0;
};

struct StoredPlan
{
  std::string id;
  std::uint64_t order = 0;
  moveit_msgs::msg::RobotTrajectory trajectory;
  std::vector<std::string> start_joint_names;
  std::vector<double> start_positions;
  std::string scene_revision;
  geometry_msgs::msg::Pose target;
  double trajectory_duration_s = 0.0;
  std::int64_t created_mono_raw_ns = 0;
  bool invalidated = false;
  std::string invalidated_reason;
};

struct JointSnapshot
{
  bool valid = false;
  std::vector<std::string> names;
  std::vector<double> positions;
  std::vector<double> velocities;
  std::int64_t received_mono_raw_ns = 0;
};

struct IkOutcome
{
  bool answered = false;
  bool ok = false;
  int moveit_code = 0;
  moveit_msgs::msg::RobotState solution;
  std::string error;
};

struct ValidityOutcome
{
  bool answered = false;
  bool valid = false;
  std::vector<std::string> contact_pairs;
  std::string error;
};

std::string joinStrings(const std::vector<std::string> & items, const std::string & separator)
{
  std::string out;
  for (std::size_t i = 0; i < items.size(); ++i) {
    if (i > 0) {
      out += separator;
    }
    out += items[i];
  }
  return out;
}

std::string formatNumber(double value, int precision)
{
  std::ostringstream text;
  text << std::fixed << std::setprecision(precision) << value;
  return text.str();
}

}  // namespace

class BridgeNode
{
public:
  explicit BridgeNode(const rclcpp::Node::SharedPtr & node)
  : node_(node), logger_(node->get_logger()), instance_id_(randomHex(12))
  {
    declareParameters();
    loadRobotModel();
    createInterfaces();
    init_thread_ = std::thread([this]() {initialise();});
    monitor_thread_ = std::thread([this]() {monitorLoop();});
  }

  ~BridgeNode() {shutdown();}

  void shutdown()
  {
    if (shutting_down_.exchange(true)) {
      return;
    }
    if (move_group_) {
      bool executing = false;
      {
        std::lock_guard<std::mutex> lock(mutex_);
        executing = state_ == exec_state::kExecuting || state_ == exec_state::kStopping;
      }
      if (executing) {
        try {
          move_group_->stop();
        } catch (const std::exception & error) {
          RCLCPP_WARN(logger_, "could not publish a stop during shutdown: %s", error.what());
        }
      }
    }
    if (init_thread_.joinable()) {
      init_thread_.join();
    }
    if (monitor_thread_.joinable()) {
      monitor_thread_.join();
    }
    const std::int64_t deadline_ns = monoRawNs() + 3000000000LL;
    while (active_execution_threads_.load() > 0 && monoRawNs() < deadline_ns) {
      std::this_thread::sleep_for(std::chrono::milliseconds(20));
    }
  }

  /// True when an execution thread is still blocked in MoveIt after shutdown() returned.
  bool executionThreadsLeft() const {return active_execution_threads_.load() > 0;}

private:
  // ------------------------------------------------------------------ setup

  template<typename T>
  T parameter(const std::string & name, const T & default_value)
  {
    if (!node_->has_parameter(name)) {
      node_->declare_parameter<T>(name, default_value);
    }
    return node_->get_parameter(name).get_value<T>();
  }

  void declareParameters()
  {
    group_ = parameter<std::string>("planning_group", "ur_manipulator");
    base_frame_ = parameter<std::string>("base_frame", "base_link");
    tip_frame_ = parameter<std::string>("tip_frame", "pointer_tip");
    controller_manager_ = parameter<std::string>("controller_manager", "/controller_manager");
    trajectory_controller_ =
      parameter<std::string>("trajectory_controller", "joint_trajectory_controller");
    state_broadcaster_ = parameter<std::string>("state_broadcaster", "joint_state_broadcaster");

    defaults_.planner_id = parameter<std::string>("default_planner_id", "RRTConnectkConfigDefault");
    defaults_.planning_time_s = parameter<double>("default_planning_time_s", 2.0);
    defaults_.planning_attempts = static_cast<int>(parameter<int64_t>("default_planning_attempts", 1));
    defaults_.velocity_scaling = parameter<double>("default_velocity_scaling", 0.2);
    defaults_.acceleration_scaling = parameter<double>("default_acceleration_scaling", 0.2);
    defaults_.position_tolerance_m = parameter<double>("default_position_tolerance_m", 1.0e-4);
    defaults_.orientation_tolerance_rad =
      parameter<double>("default_orientation_tolerance_rad", 1.0e-3);

    start_tolerance_rad_ = parameter<double>("start_state_tolerance_rad", 0.005);
    goal_reached_tolerance_rad_ = parameter<double>("goal_reached_tolerance_rad", 0.005);
    joint_state_timeout_s_ = parameter<double>("joint_state_timeout_s", 0.5);
    goal_ik_timeout_s_ = static_cast<int>(parameter<int64_t>("goal_ik_timeout_s", 1));
    max_stored_plans_ = static_cast<std::size_t>(parameter<int64_t>("max_stored_plans", 32));
    status_rate_hz_ = parameter<double>("status_rate_hz", 20.0);
    pointer_ray_length_m_ = parameter<double>("pointer_ray_length_m", 0.15);
  }

  void loadRobotModel()
  {
    model_loader_ = std::make_shared<robot_model_loader::RobotModelLoader>(node_, "robot_description");
    robot_model_ = model_loader_->getModel();
    if (!robot_model_) {
      throw std::runtime_error(
              "the robot model could not be built from the robot_description and "
              "robot_description_semantic parameters");
    }
    joint_group_ = robot_model_->getJointModelGroup(group_);
    if (joint_group_ == nullptr) {
      throw std::runtime_error("planning group '" + group_ + "' is not defined in the SRDF");
    }
    if (!robot_model_->hasLinkModel(base_frame_) || !robot_model_->hasLinkModel(tip_frame_)) {
      throw std::runtime_error(
              "links '" + base_frame_ + "' and '" + tip_frame_ + "' must exist in the robot model");
    }
    group_joint_names_ = joint_group_->getActiveJointModelNames();
    link_names_ = robot_model_->getLinkModelNames();

    // Links that carry collision geometry and cannot move relative to the world.
    const moveit::core::LinkModel * root = robot_model_->getRootLink();
    for (const moveit::core::LinkModel * link : robot_model_->getLinkModelsWithCollisionGeometry()) {
      if (moveit::core::RobotModel::getRigidlyConnectedParentLinkModel(link) == root) {
        fixed_base_links_.push_back(link->getName());
      }
    }
    fk_state_ = std::make_unique<moveit::core::RobotState>(robot_model_);
    fk_state_->setToDefaultValues();
  }

  void createInterfaces()
  {
    services_group_ = node_->create_callback_group(rclcpp::CallbackGroupType::Reentrant);
    clients_group_ = node_->create_callback_group(rclcpp::CallbackGroupType::Reentrant);
    state_group_ = node_->create_callback_group(rclcpp::CallbackGroupType::MutuallyExclusive);
    timer_group_ = node_->create_callback_group(rclcpp::CallbackGroupType::MutuallyExclusive);

    status_pub_ = node_->create_publisher<BridgeStatus>("~/status", rclcpp::QoS(10).reliable());
    event_pub_ = node_->create_publisher<BridgeEvent>(
      "~/events", rclcpp::QoS(500).reliable().transient_local());
    marker_pub_ = node_->create_publisher<visualization_msgs::msg::MarkerArray>(
      "~/markers", rclcpp::QoS(1).reliable().transient_local());

    rclcpp::SubscriptionOptions state_options;
    state_options.callback_group = state_group_;
    joint_state_sub_ = node_->create_subscription<sensor_msgs::msg::JointState>(
      "/joint_states", rclcpp::SensorDataQoS(),
      [this](sensor_msgs::msg::JointState::ConstSharedPtr msg) {onJointState(*msg);}, state_options);
    controller_status_sub_ = node_->create_subscription<action_msgs::msg::GoalStatusArray>(
      "/" + trajectory_controller_ + "/follow_joint_trajectory/_action/status",
      rclcpp::QoS(1).reliable().transient_local(),
      [this](action_msgs::msg::GoalStatusArray::ConstSharedPtr msg) {onControllerStatus(*msg);},
      state_options);

    ik_client_ = node_->create_client<moveit_msgs::srv::GetPositionIK>(
      "/compute_ik", rmw_qos_profile_services_default, clients_group_);
    validity_client_ = node_->create_client<moveit_msgs::srv::GetStateValidity>(
      "/check_state_validity", rmw_qos_profile_services_default, clients_group_);
    scene_client_ = node_->create_client<moveit_msgs::srv::GetPlanningScene>(
      "/get_planning_scene", rmw_qos_profile_services_default, clients_group_);
    apply_scene_client_ = node_->create_client<moveit_msgs::srv::ApplyPlanningScene>(
      "apply_planning_scene", rmw_qos_profile_services_default, clients_group_);
    planners_client_ = node_->create_client<moveit_msgs::srv::QueryPlannerInterfaces>(
      "query_planner_interface", rmw_qos_profile_services_default, clients_group_);
    hardware_client_ = node_->create_client<controller_manager_msgs::srv::ListHardwareComponents>(
      controller_manager_ + "/list_hardware_components", rmw_qos_profile_services_default,
      clients_group_);
    controllers_client_ = node_->create_client<controller_manager_msgs::srv::ListControllers>(
      controller_manager_ + "/list_controllers", rmw_qos_profile_services_default, clients_group_);
    description_client_ = std::make_shared<rclcpp::AsyncParametersClient>(
      node_, controller_manager_, rmw_qos_profile_parameters, clients_group_);

    plan_service_ = node_->create_service<PlanToPose>(
      "~/plan_to_pose",
      [this](const PlanToPose::Request::SharedPtr req, PlanToPose::Response::SharedPtr res) {
        handlePlan(*req, *res);
        res->event_seq = eventSeq();
        publishStatusNow();
      },
      rmw_qos_profile_services_default, services_group_);
    scene_service_ = node_->create_service<SetScene>(
      "~/set_scene",
      [this](const SetScene::Request::SharedPtr req, SetScene::Response::SharedPtr res) {
        handleSetScene(*req, *res);
        res->event_seq = eventSeq();
        publishStatusNow();
      },
      rmw_qos_profile_services_default, services_group_);
    stop_service_ = node_->create_service<StopMotion>(
      "~/stop",
      [this](const StopMotion::Request::SharedPtr req, StopMotion::Response::SharedPtr res) {
        handleStop(*req, *res);
        res->event_seq = eventSeq();
        publishStatusNow();
      },
      rmw_qos_profile_services_default, services_group_);
    state_service_ = node_->create_service<GetState>(
      "~/get_state",
      [this](const GetState::Request::SharedPtr, GetState::Response::SharedPtr res) {
        res->status = buildStatus();
      },
      rmw_qos_profile_services_default, services_group_);

    execute_server_ = rclcpp_action::create_server<ExecutePlan>(
      node_, "~/execute_plan",
      [](const rclcpp_action::GoalUUID &, std::shared_ptr<const ExecutePlan::Goal> goal) {
        return goal->plan_id.empty() ? rclcpp_action::GoalResponse::REJECT :
               rclcpp_action::GoalResponse::ACCEPT_AND_EXECUTE;
      },
      [this](const std::shared_ptr<ExecuteGoalHandle>) {
        requestStop("the execute_plan goal was cancelled");
        return rclcpp_action::CancelResponse::ACCEPT;
      },
      [this](const std::shared_ptr<ExecuteGoalHandle> goal_handle) {
        ++active_execution_threads_;
        std::thread(
          [this, goal_handle]() {
            executeGoal(goal_handle);
            --active_execution_threads_;
          }).detach();
      },
      rcl_action_server_get_default_options(), services_group_);

    const auto period = std::chrono::duration<double>(1.0 / std::max(1.0, status_rate_hz_));
    status_timer_ = node_->create_wall_timer(
      std::chrono::duration_cast<std::chrono::nanoseconds>(period), [this]() {onStatusTimer();},
      timer_group_);
  }

  // --------------------------------------------------------- initialisation

  /// Connect to move_group (waits until it is up) and apply the default workcell scene.
  void initialise()
  {
    RCLCPP_INFO(logger_, "waiting for move_group");
    try {
      MoveGroupInterface::Options options(group_, "robot_description");
      options.robot_model_ = robot_model_;
      auto move_group = std::make_shared<MoveGroupInterface>(
        node_, options, std::shared_ptr<tf2_ros::Buffer>(), rclcpp::Duration::from_seconds(-1.0));
      if (!rclcpp::ok() || shutting_down_.load()) {
        return;
      }
      move_group->setPoseReferenceFrame(base_frame_);
      move_group->setEndEffectorLink(tip_frame_);
      const std::vector<std::string> planner_ids = queryPlannerIds();
      {
        std::lock_guard<std::mutex> lock(mutex_);
        planner_ids_ = planner_ids;
        if (planner_ids.empty()) {
          init_error_ = "move_group did not list any planner configuration for group " + group_;
          return;
        }
        move_group_ = move_group;
      }
    } catch (const std::exception & error) {
      RCLCPP_ERROR(logger_, "could not connect to move_group: %s", error.what());
      std::lock_guard<std::mutex> lock(mutex_);
      init_error_ = error.what();
      return;
    }
    RCLCPP_INFO(logger_, "connected to move_group; planning frame %s", base_frame_.c_str());
    applyDefaultScene();
  }

  /// Names of the planner configurations move_group offers for the planning group.
  ///
  /// The first answer of a service can be lost while the two processes are still finding
  /// each other. MoveIt's own interface classes wait for an answer without a time limit, so
  /// the bridge asks through its own clients, which give up and ask again.
  std::vector<std::string> queryPlannerIds()
  {
    std::vector<std::string> ids;
    std::vector<moveit_msgs::msg::PlannerInterfaceDescription> descriptions;
    for (int attempt = 0; attempt < 20 && rclcpp::ok() && !shutting_down_.load(); ++attempt) {
      std::string error;
      const auto response = callService<moveit_msgs::srv::QueryPlannerInterfaces>(
        planners_client_, std::make_shared<moveit_msgs::srv::QueryPlannerInterfaces::Request>(), 2.0,
        error);
      if (response && !response->planner_interfaces.empty()) {
        descriptions = response->planner_interfaces;
        break;
      }
      if (!error.empty()) {
        RCLCPP_WARN(logger_, "asking move_group for its planners again: %s", error.c_str());
      }
      std::this_thread::sleep_for(std::chrono::milliseconds(250));
    }
    // A configuration of the group is listed as "<group>[<name>]".
    const std::string prefix = group_ + "[";
    for (const auto & description : descriptions) {
      for (const std::string & id : description.planner_ids) {
        if (id.rfind(prefix, 0) == 0 && id.back() == ']') {
          const std::string name = id.substr(prefix.size(), id.size() - prefix.size() - 1);
          if (std::find(ids.begin(), ids.end(), name) == ids.end()) {
            ids.push_back(name);
          }
        }
      }
    }
    std::sort(ids.begin(), ids.end());
    return ids;
  }

  void applyDefaultScene()
  {
    const std::string revision = parameter<std::string>("default_scene.revision", "");
    const auto ids = parameter<std::vector<std::string>>("default_scene.object_ids", {});
    if (revision.empty()) {
      RCLCPP_WARN(logger_, "no default workcell scene is configured; planning needs a scene first");
      return;
    }
    std::vector<SceneObject> objects;
    for (const std::string & id : ids) {
      const std::string prefix = "default_scene." + id + ".";
      SceneObject object;
      object.id = id;
      const std::string type = parameter<std::string>(prefix + "type", "");
      if (type == "box") {
        object.type = SceneObject::BOX;
      } else if (type == "cylinder") {
        object.type = SceneObject::CYLINDER;
      } else if (type == "sphere") {
        object.type = SceneObject::SPHERE;
      } else {
        RCLCPP_ERROR(logger_, "default scene object '%s' has unsupported type '%s'", id.c_str(), type.c_str());
        return;
      }
      object.dimensions = parameter<std::vector<double>>(prefix + "dimensions", {});
      const auto position = parameter<std::vector<double>>(prefix + "position", {0.0, 0.0, 0.0});
      const auto orientation =
        parameter<std::vector<double>>(prefix + "orientation_xyzw", {0.0, 0.0, 0.0, 1.0});
      if (position.size() != 3 || orientation.size() != 4) {
        RCLCPP_ERROR(logger_, "default scene object '%s' has a malformed pose", id.c_str());
        return;
      }
      object.pose.position.x = position[0];
      object.pose.position.y = position[1];
      object.pose.position.z = position[2];
      object.pose.orientation.x = orientation[0];
      object.pose.orientation.y = orientation[1];
      object.pose.orientation.z = orientation[2];
      object.pose.orientation.w = orientation[3];
      object.allowed_base_contact = parameter<bool>(prefix + "allowed_base_contact", false);
      objects.push_back(object);
    }

    std::string error;
    if (!validateSceneObjects(objects, error)) {
      RCLCPP_ERROR(logger_, "the default workcell scene is invalid: %s", error.c_str());
      return;
    }
    // move_group answers the scene services a moment after its actions appear.
    for (int attempt = 0; attempt < 20 && rclcpp::ok() && !shutting_down_.load(); ++attempt) {
      if (applyScene(objects, error)) {
        std::lock_guard<std::mutex> lock(mutex_);
        scene_loaded_ = true;
        scene_revision_ = revision;
        scene_hash_ = "builtin";
        scene_object_ids_ = idsOf(objects);
        emitLocked(
          "SCENE_APPLIED", "", "", "default workcell scene applied",
          JsonObject().add("object_ids", scene_object_ids_).add("source", "default").str());
        RCLCPP_INFO(logger_, "default workcell scene applied, revision %s", revision.c_str());
        return;
      }
      std::this_thread::sleep_for(std::chrono::milliseconds(500));
    }
    RCLCPP_ERROR(logger_, "the default workcell scene could not be applied: %s", error.c_str());
  }

  // ------------------------------------------------------------- monitoring

  template<typename ServiceT>
  std::shared_ptr<typename ServiceT::Response> callService(
    const std::shared_ptr<rclcpp::Client<ServiceT>> & client,
    const std::shared_ptr<typename ServiceT::Request> & request, double timeout_s,
    std::string & error)
  {
    if (!client->service_is_ready()) {
      error = std::string("service ") + client->get_service_name() + " is not available";
      return nullptr;
    }
    auto future = client->async_send_request(request);
    if (future.wait_for(std::chrono::duration<double>(timeout_s)) != std::future_status::ready) {
      client->remove_pending_request(future);
      error = std::string("service ") + client->get_service_name() + " did not answer within " +
        formatNumber(timeout_s, 1) + " s";
      return nullptr;
    }
    return future.get();
  }

  void monitorLoop()
  {
    std::int64_t next_backend_check_ns = 0;
    while (rclcpp::ok() && !shutting_down_.load()) {
      const std::int64_t now = monoRawNs();
      if (now >= next_backend_check_ns) {
        const BackendVerdict verdict = checkBackend();
        bool verified = false;
        {
          std::lock_guard<std::mutex> lock(mutex_);
          if (!backend_.violation) {
            // A violation is latched: once another plugin has been seen, the bridge stays
            // refused until it is restarted.
            backend_ = verdict;
          }
          verified = backend_.verified;
        }
        next_backend_check_ns = now + (verified ? 5000000000LL : 1000000000LL);
      }
      checkControllers();
      {
        std::lock_guard<std::mutex> lock(mutex_);
        move_group_ready_ = move_group_ && move_group_->getMoveGroupClient().action_server_is_ready() &&
          ik_client_->service_is_ready() && scene_client_->service_is_ready();
      }
      for (int i = 0; i < 10 && rclcpp::ok() && !shutting_down_.load(); ++i) {
        std::this_thread::sleep_for(std::chrono::milliseconds(100));
      }
    }
  }

  /// Read the hardware plugin from the description the controller manager loaded and from
  /// its hardware component list, and compare both with the mock plugin.
  BackendVerdict checkBackend()
  {
    BackendVerdict verdict;
    if (!description_client_->service_is_ready()) {
      verdict.detail = "the parameter services of " + controller_manager_ + " are not available";
      return verdict;
    }
    auto parameters = description_client_->get_parameters({"robot_description"});
    if (parameters.wait_for(std::chrono::seconds(2)) != std::future_status::ready) {
      verdict.detail = controller_manager_ + " did not return its robot_description parameter";
      return verdict;
    }
    std::vector<rclcpp::Parameter> values;
    try {
      values = parameters.get();
    } catch (const std::exception & error) {
      verdict.detail = controller_manager_ + " parameter query failed: " + error.what();
      return verdict;
    }
    if (values.empty() || values[0].get_type() != rclcpp::ParameterType::PARAMETER_STRING ||
      values[0].as_string().empty())
    {
      verdict.detail = controller_manager_ + " has no robot_description parameter";
      return verdict;
    }
    std::vector<DescribedHardware> described;
    std::string error;
    if (!parseDescribedHardware(values[0].as_string(), described, error)) {
      verdict.detail = error;
      return verdict;
    }

    auto response = callService<controller_manager_msgs::srv::ListHardwareComponents>(
      hardware_client_,
      std::make_shared<controller_manager_msgs::srv::ListHardwareComponents::Request>(), 2.0, error);
    if (!response) {
      // The description alone can already show a violation.
      verdict = evaluateBackend(described, {});
      if (!verdict.violation) {
        verdict.complete = false;
        verdict.verified = false;
        verdict.detail = error;
      }
      return verdict;
    }
    std::vector<LoadedHardware> loaded;
    for (const auto & component : response->component) {
      loaded.push_back({component.name, component.type, component.class_type, component.state.label});
    }
    return evaluateBackend(described, loaded);
  }

  void checkControllers()
  {
    std::string error;
    auto response = callService<controller_manager_msgs::srv::ListControllers>(
      controllers_client_, std::make_shared<controller_manager_msgs::srv::ListControllers::Request>(),
      2.0, error);
    std::vector<std::string> active;
    if (response) {
      for (const auto & controller : response->controller) {
        if (controller.state == "active") {
          active.push_back(controller.name);
        }
      }
    }
    const bool ready =
      std::find(active.begin(), active.end(), trajectory_controller_) != active.end() &&
      std::find(active.begin(), active.end(), state_broadcaster_) != active.end();
    std::lock_guard<std::mutex> lock(mutex_);
    active_controllers_ = active;
    controllers_ready_ = ready;
  }

  void onJointState(const sensor_msgs::msg::JointState & msg)
  {
    if (msg.name.size() != msg.position.size()) {
      return;
    }
    JointSnapshot snapshot;
    snapshot.names = group_joint_names_;
    snapshot.positions.resize(group_joint_names_.size());
    snapshot.velocities.assign(group_joint_names_.size(), 0.0);
    for (std::size_t i = 0; i < group_joint_names_.size(); ++i) {
      const auto it = std::find(msg.name.begin(), msg.name.end(), group_joint_names_[i]);
      if (it == msg.name.end()) {
        return;
      }
      const std::size_t index = static_cast<std::size_t>(std::distance(msg.name.begin(), it));
      if (!std::isfinite(msg.position[index])) {
        return;
      }
      snapshot.positions[i] = msg.position[index];
      if (index < msg.velocity.size() && std::isfinite(msg.velocity[index])) {
        snapshot.velocities[i] = msg.velocity[index];
      }
    }
    snapshot.valid = true;
    snapshot.received_mono_raw_ns = monoRawNs();
    std::lock_guard<std::mutex> lock(mutex_);
    joints_ = snapshot;
  }

  /// Record when the controller's trajectory goal reaches a terminal status.
  void onControllerStatus(const action_msgs::msg::GoalStatusArray & msg)
  {
    const std::int64_t now = monoRawNs();
    std::lock_guard<std::mutex> lock(mutex_);
    if (!execution_active_ || timing_.controller_goal_status != 0) {
      return;
    }
    for (const auto & status : msg.status_list) {
      const rclcpp::Time accepted(status.goal_info.stamp, RCL_ROS_TIME);
      const bool terminal = status.status == action_msgs::msg::GoalStatus::STATUS_SUCCEEDED ||
        status.status == action_msgs::msg::GoalStatus::STATUS_CANCELED ||
        status.status == action_msgs::msg::GoalStatus::STATUS_ABORTED;
      if (terminal && accepted >= execution_started_ros_) {
        timing_.controller_goal_status = status.status;
        timing_.controller_goal_terminal_mono_raw_ns = now;
      }
    }
  }

  // ----------------------------------------------------------------- status

  bool jointsFreshLocked(std::int64_t now) const
  {
    return joints_.valid && secondsBetween(joints_.received_mono_raw_ns, now) <= joint_state_timeout_s_;
  }

  std::vector<std::string> notReadyReasonsLocked(std::int64_t now) const
  {
    std::vector<std::string> reasons;
    if (!backend_.verified) {
      reasons.push_back(
        "hardware backend not verified as " + std::string(kMockHardwarePlugin) + ": " +
        (backend_.detail.empty() ? std::string("check not finished") : backend_.detail));
    }
    if (!move_group_ready_) {
      reasons.push_back(
        init_error_.empty() ? std::string("move_group is not available") :
        "move_group connection failed: " + init_error_);
    }
    if (!controllers_ready_) {
      reasons.push_back(
        "controllers " + state_broadcaster_ + " and " + trajectory_controller_ + " are not both active");
    }
    if (!jointsFreshLocked(now)) {
      reasons.push_back("no current joint state: the robot state is unknown");
    }
    return reasons;
  }

  std::string effectiveStateLocked(std::int64_t now) const
  {
    const bool transitional = state_ == exec_state::kPlanning || state_ == exec_state::kExecuting ||
      state_ == exec_state::kStopping;
    if (!transitional && (!jointsFreshLocked(now) || !move_group_ready_)) {
      return exec_state::kUnknown;
    }
    return state_;
  }

  BridgeStatus buildStatus()
  {
    BridgeStatus status;
    JointSnapshot joints;
    const std::int64_t now = monoRawNs();
    {
      std::lock_guard<std::mutex> lock(mutex_);
      status.instance_id = instance_id_;
      status.not_ready_reasons = notReadyReasonsLocked(now);
      status.ready = status.not_ready_reasons.empty();
      status.backend_verified = backend_.verified;
      status.backend_check_complete = backend_.complete || backend_.violation;
      status.backend_plugin = backend_.plugin;
      status.backend_detail = backend_.detail;
      status.move_group_ready = move_group_ready_;
      status.controllers_ready = controllers_ready_;
      status.active_controllers = active_controllers_;
      joints = joints_;
      status.robot_state_known = jointsFreshLocked(now);
      status.joint_state_age_s = joints_.valid ? secondsBetween(joints_.received_mono_raw_ns, now) : -1.0;
      status.joint_state_mono_raw_ns = joints_.valid ? joints_.received_mono_raw_ns : 0;
      status.execution_state = effectiveStateLocked(now);
      status.active_plan_id = active_plan_id_;
      status.last_plan_id = last_plan_id_;
      status.last_error_code = last_error_code_;
      status.last_message = last_message_;
      status.scene_loaded = scene_loaded_;
      status.scene_revision = scene_revision_;
      status.scene_object_ids = scene_object_ids_;
      for (const auto & plan : plans_) {
        status.stored_plan_ids.push_back(plan.id);
      }
      status.planner_ids = planner_ids_;
      status.event_seq = event_seq_;
      status.timing = timing_;
    }
    status.stamp = node_->now();
    status.mono_raw_ns = now;
    status.base_frame = base_frame_;
    status.tip_frame = tip_frame_;
    status.joint_names = joints.names;
    status.joint_positions = joints.positions;
    status.joint_velocities = joints.velocities;
    if (joints.valid) {
      std::lock_guard<std::mutex> lock(fk_mutex_);
      fk_state_->setVariablePositions(joints.names, joints.positions);
      fk_state_->update();
      const Eigen::Isometry3d world_from_base = fk_state_->getGlobalLinkTransform(base_frame_);
      const Eigen::Isometry3d base_from_world = world_from_base.inverse();
      status.tip_pose = tf2::toMsg(base_from_world * fk_state_->getGlobalLinkTransform(tip_frame_));
      status.link_names = link_names_;
      status.link_poses.reserve(link_names_.size());
      for (const std::string & link : link_names_) {
        status.link_poses.push_back(tf2::toMsg(base_from_world * fk_state_->getGlobalLinkTransform(link)));
      }
    }
    return status;
  }

  /// Publish a status at once, so that a state change is visible without waiting for the
  /// next timer tick. Statuses are assembled and published one at a time, in order.
  BridgeStatus publishStatusNow()
  {
    std::lock_guard<std::mutex> lock(status_publish_mutex_);
    const BridgeStatus status = buildStatus();
    status_pub_->publish(status);
    return status;
  }

  std::uint64_t eventSeq()
  {
    std::lock_guard<std::mutex> lock(mutex_);
    return event_seq_;
  }

  void onStatusTimer()
  {
    const BridgeStatus status = publishStatusNow();

    std::shared_ptr<ExecuteGoalHandle> goal_handle;
    bool stopping = false;
    auto feedback = std::make_shared<ExecutePlan::Feedback>();
    {
      std::lock_guard<std::mutex> lock(mutex_);
      if (execution_active_) {
        goal_handle = active_goal_;
        feedback->plan_id = active_plan_id_;
        feedback->state = state_;
        feedback->elapsed_s = secondsBetween(timing_.started_mono_raw_ns, status.mono_raw_ns);
        feedback->event_seq = event_seq_;
        feedback->trajectory_duration_s = timing_.trajectory_duration_s;
        stopping = state_ == exec_state::kStopping;
      }
      const bool ready = status.ready;
      if (ready != last_reported_ready_) {
        last_reported_ready_ = ready;
        emitLocked(
          "READINESS_CHANGED", "", ready ? "" : error_code::kRobotNotReady,
          ready ? "the bridge is ready" : "the bridge is not ready: " +
          joinStrings(status.not_ready_reasons, "; "),
          JsonObject().add("ready", ready).add("reasons", status.not_ready_reasons).str());
      }
    }
    if (goal_handle && goal_handle->is_active()) {
      goal_handle->publish_feedback(feedback);
    }
    // A stop published in the instant before MoveIt starts the trajectory would be lost,
    // so it is repeated until the execution action reports its end.
    if (stopping && move_group_ && secondsBetween(last_stop_publish_ns_.load(), status.mono_raw_ns) > 0.1) {
      last_stop_publish_ns_.store(status.mono_raw_ns);
      move_group_->stop();
    }
    if (++marker_divider_ >= static_cast<int>(std::max(1.0, status_rate_hz_ / 2.0))) {
      marker_divider_ = 0;
      publishMarkers();
    }
  }

  void publishMarkers()
  {
    visualization_msgs::msg::MarkerArray array;
    const rclcpp::Time stamp = node_->now();

    // Pointer ray: from the tip along pointer_tip +z.
    visualization_msgs::msg::Marker ray;
    ray.header.frame_id = tip_frame_;
    ray.header.stamp = stamp;
    ray.ns = "pointer_ray";
    ray.id = 0;
    ray.type = visualization_msgs::msg::Marker::ARROW;
    ray.action = visualization_msgs::msg::Marker::ADD;
    ray.frame_locked = true;
    ray.points.resize(2);
    ray.points[1].z = pointer_ray_length_m_;
    ray.scale.x = 0.004;
    ray.scale.y = 0.010;
    ray.scale.z = 0.020;
    ray.color.r = 0.086f;
    ray.color.g = 0.722f;
    ray.color.b = 0.831f;
    ray.color.a = 1.0f;
    array.markers.push_back(ray);

    // Commanded pointer-tip pose of the most recent plan.
    visualization_msgs::msg::Marker goal;
    goal.header.frame_id = base_frame_;
    goal.header.stamp = stamp;
    goal.ns = "commanded_tip_pose";
    goal.id = 0;
    goal.type = visualization_msgs::msg::Marker::SPHERE;
    bool has_goal = false;
    {
      std::lock_guard<std::mutex> lock(mutex_);
      has_goal = has_last_target_;
      goal.pose = last_target_;
    }
    goal.action = has_goal ? visualization_msgs::msg::Marker::ADD : visualization_msgs::msg::Marker::DELETE;
    goal.scale.x = goal.scale.y = goal.scale.z = 0.016;
    goal.color.r = 0.941f;
    goal.color.g = 0.541f;
    goal.color.b = 0.235f;
    goal.color.a = 1.0f;
    array.markers.push_back(goal);
    marker_pub_->publish(array);
  }

  // ----------------------------------------------------------------- events

  void emitLocked(
    const std::string & type, const std::string & plan_id, const std::string & code,
    const std::string & message, const std::string & data_json = std::string(),
    const std::string & previous_state = std::string())
  {
    BridgeEvent event;
    event.seq = ++event_seq_;
    event.instance_id = instance_id_;
    event.stamp = node_->now();
    event.mono_raw_ns = monoRawNs();
    event.type = type;
    event.state = state_;
    event.previous_state = previous_state.empty() ? state_ : previous_state;
    event.plan_id = plan_id;
    event.scene_revision = scene_revision_;
    event.error_code = code;
    event.message = message;
    event.data_json = data_json;
    event_pub_->publish(event);
  }

  void setStateLocked(const std::string & next, const std::string & plan_id, const std::string & message)
  {
    if (state_ == next) {
      return;
    }
    const std::string previous = state_;
    state_ = next;
    emitLocked("STATE_CHANGED", plan_id, "", message, std::string(), previous);
  }

  bool busyLocked() const
  {
    return state_ == exec_state::kPlanning || state_ == exec_state::kExecuting ||
           state_ == exec_state::kStopping || scene_update_in_progress_;
  }

  std::string busyMessageLocked() const
  {
    if (scene_update_in_progress_) {
      return "the collision scene is being replaced";
    }
    return "the bridge is " + state_;
  }

  // --------------------------------------------------------------- planning

  bool resolveParameters(
    const PlanToPose::Request & req, PlanParameters & out, std::string & error, std::string & affected)
  {
    out = defaults_;
    if (!req.planner_id.empty()) {
      out.planner_id = req.planner_id;
    }
    const auto take =
      [&error, &affected](double requested, double & target, const char * name, double low, double high) {
        if (requested != 0.0) {
          target = requested;
        }
        if (!std::isfinite(target) || target < low || target > high) {
          std::ostringstream text;
          text << name << " must be between " << low << " and " << high << ", got " << target;
          error = text.str();
          affected = name;
          return false;
        }
        return true;
      };
    if (!take(req.planning_time_s, out.planning_time_s, "planning_time_s", 0.05, 60.0)) {
      return false;
    }
    if (!take(req.velocity_scaling, out.velocity_scaling, "velocity_scaling", 0.001, 1.0)) {
      return false;
    }
    if (!take(req.acceleration_scaling, out.acceleration_scaling, "acceleration_scaling", 0.001, 1.0)) {
      return false;
    }
    if (!take(req.position_tolerance_m, out.position_tolerance_m, "position_tolerance_m", 1.0e-5, 1.0e-2)) {
      return false;
    }
    if (!take(
        req.orientation_tolerance_rad, out.orientation_tolerance_rad, "orientation_tolerance_rad",
        1.0e-4, 1.0e-1))
    {
      return false;
    }
    if (req.planning_attempts != 0) {
      out.planning_attempts = req.planning_attempts;
    }
    if (out.planning_attempts < 1 || out.planning_attempts > 32) {
      error = "planning_attempts must be between 1 and 32, got " + std::to_string(out.planning_attempts);
      affected = "planning_attempts";
      return false;
    }
    std::lock_guard<std::mutex> lock(mutex_);
    if (!planner_ids_.empty() &&
      std::find(planner_ids_.begin(), planner_ids_.end(), out.planner_id) == planner_ids_.end())
    {
      // MoveIt would fall back to another planner without saying so.
      error = "planner_id '" + out.planner_id + "' is not a planner configuration of group " + group_ +
        "; available: " + joinStrings(planner_ids_, ", ");
      affected = "planner_id";
      return false;
    }
    return true;
  }

  static void echoParameters(const PlanParameters & p, PlanToPose::Response & res)
  {
    res.planner_id = p.planner_id;
    res.planning_time_s = p.planning_time_s;
    res.planning_attempts = p.planning_attempts;
    res.velocity_scaling = p.velocity_scaling;
    res.acceleration_scaling = p.acceleration_scaling;
    res.position_tolerance_m = p.position_tolerance_m;
    res.orientation_tolerance_rad = p.orientation_tolerance_rad;
  }

  static void refuse(
    PlanToPose::Response & res, const char * code, const char * stage, const std::string & message,
    const std::string & affected = std::string())
  {
    res.success = false;
    res.affected = affected;
    res.error_code = code;
    res.failure_stage = stage;
    res.message = message;
  }

  IkOutcome computeIk(
    const geometry_msgs::msg::Pose & target, const moveit_msgs::msg::RobotState & seed,
    bool avoid_collisions, int timeout_s)
  {
    IkOutcome outcome;
    auto request = std::make_shared<moveit_msgs::srv::GetPositionIK::Request>();
    request->ik_request.group_name = group_;
    request->ik_request.robot_state = seed;
    request->ik_request.avoid_collisions = avoid_collisions;
    request->ik_request.ik_link_name = tip_frame_;
    request->ik_request.pose_stamped.header.frame_id = base_frame_;
    request->ik_request.pose_stamped.pose = target;
    // move_group reads whole seconds only; zero selects the solver's configured timeout.
    request->ik_request.timeout.sec = timeout_s;
    auto response = callService<moveit_msgs::srv::GetPositionIK>(
      ik_client_, request, static_cast<double>(timeout_s) + 5.0, outcome.error);
    if (!response) {
      return outcome;
    }
    outcome.answered = true;
    outcome.moveit_code = response->error_code.val;
    outcome.ok = response->error_code.val == moveit_msgs::msg::MoveItErrorCodes::SUCCESS;
    outcome.solution = response->solution;
    return outcome;
  }

  ValidityOutcome checkValidity(const moveit_msgs::msg::RobotState & robot_state)
  {
    ValidityOutcome outcome;
    auto request = std::make_shared<moveit_msgs::srv::GetStateValidity::Request>();
    request->robot_state = robot_state;
    request->group_name = group_;
    auto response = callService<moveit_msgs::srv::GetStateValidity>(
      validity_client_, request, 5.0, outcome.error);
    if (!response) {
      return outcome;
    }
    outcome.answered = true;
    outcome.valid = response->valid;
    std::set<std::string> pairs;
    for (const auto & contact : response->contacts) {
      pairs.insert(contact.contact_body_1 + " and " + contact.contact_body_2);
    }
    outcome.contact_pairs.assign(pairs.begin(), pairs.end());
    return outcome;
  }

  /// Joint values of the planning group taken from a full robot state message.
  bool groupJointsFrom(const moveit_msgs::msg::RobotState & state, std::map<std::string, double> & out) const
  {
    out.clear();
    const auto & names = state.joint_state.name;
    for (const std::string & joint : group_joint_names_) {
      const auto it = std::find(names.begin(), names.end(), joint);
      if (it == names.end()) {
        return false;
      }
      const std::size_t index = static_cast<std::size_t>(std::distance(names.begin(), it));
      if (index >= state.joint_state.position.size()) {
        return false;
      }
      out[joint] = state.joint_state.position[index];
    }
    return true;
  }

  /// Explain a planning failure with further questions to MoveIt. Nothing here changes
  /// the outcome; it only adds diagnostics.
  std::string explainFailure(
    const geometry_msgs::msg::Pose & target, const moveit_msgs::msg::RobotState & start,
    const IkOutcome & collision_aware_ik, const PlanParameters & parameters,
    std::vector<std::string> & diagnostics)
  {
    const ValidityOutcome start_validity = checkValidity(start);
    if (start_validity.answered && !start_validity.valid) {
      diagnostics.push_back(
        "start state is not valid" +
        (start_validity.contact_pairs.empty() ? std::string() :
        ": contact between " + joinStrings(start_validity.contact_pairs, "; ")));
      return "The robot's current configuration is not a valid start state" +
             (start_validity.contact_pairs.empty() ? std::string(".") :
             ": it is in contact (" + joinStrings(start_validity.contact_pairs, "; ") + ").");
    }

    if (collision_aware_ik.ok) {
      diagnostics.push_back("a collision-free goal configuration exists, but no path to it was found");
      return "A collision-free configuration reaches the pose, but MoveIt found no collision-free "
             "path to it from the current configuration within " +
             formatNumber(parameters.planning_time_s, 2) + " s per attempt.";
    }

    const IkOutcome free_ik = computeIk(target, start, false, 0);
    if (!free_ik.answered) {
      diagnostics.push_back("inverse kinematics without collision checking: " + free_ik.error);
      return "MoveIt could not plan to the pose, and the follow-up kinematics query did not answer.";
    }
    const double distance = std::sqrt(
      target.position.x * target.position.x + target.position.y * target.position.y +
      target.position.z * target.position.z);
    if (!free_ik.ok) {
      diagnostics.push_back(
        "inverse kinematics without collision checking: " +
        moveit::core::error_code_to_string(free_ik.moveit_code));
      diagnostics.push_back("distance of the pose from the base_link origin: " + formatNumber(distance, 3) + " m");
      return "No joint configuration places pointer_tip at the requested pose: it is outside the "
             "arm's reachable workspace or beyond its joint limits (the pose is " +
             formatNumber(distance, 3) + " m from the base_link origin).";
    }
    diagnostics.push_back("inverse kinematics without collision checking: SUCCESS");
    const ValidityOutcome goal_validity = checkValidity(free_ik.solution);
    if (goal_validity.answered && !goal_validity.valid) {
      const std::string contacts = goal_validity.contact_pairs.empty() ?
        std::string("a collision") : "contact between " + joinStrings(goal_validity.contact_pairs, "; ");
      diagnostics.push_back("a kinematic solution for the pose is in collision: " + contacts);
      return "The pose can be reached kinematically, but the robot would be in collision there (" +
             contacts + "), and no collision-free configuration for the pose was found.";
    }
    diagnostics.push_back(
      "a kinematic solution exists and one sampled solution is collision-free, "
      "but collision-aware goal selection and planning both failed");
    return "MoveIt found no collision-free configuration and path for the pose within the "
           "planning time.";
  }

  void handlePlan(const PlanToPose::Request & req, PlanToPose::Response & res)
  {
    const std::int64_t started = monoRawNs();
    res.plan_id = req.plan_id;

    PlanParameters parameters;
    std::string error;
    std::string affected;
    if (!resolveParameters(req, parameters, error, affected)) {
      echoParameters(defaults_, res);
      refuse(res, error_code::kInvalidInput, "validation", error, affected);
      return;
    }
    echoParameters(parameters, res);

    geometry_msgs::msg::Pose target = req.target;
    if (!isFinite(target) || !normaliseOrientation(target)) {
      refuse(
        res, error_code::kInvalidInput, "validation",
        "the target pose must be finite with a unit quaternion", "target");
      return;
    }
    if (!req.plan_id.empty() && !validIdentifier(req.plan_id, 64)) {
      refuse(
        res, error_code::kInvalidInput, "validation",
        "plan_id may contain letters, digits, '_', '-', '.' and ':' only, at most 64 characters", "plan_id");
      return;
    }

    JointSnapshot joints;
    std::string plan_id = req.plan_id;
    std::shared_ptr<MoveGroupInterface> move_group;
    {
      std::lock_guard<std::mutex> lock(mutex_);
      const std::int64_t now = monoRawNs();
      const auto reasons = notReadyReasonsLocked(now);
      if (!reasons.empty()) {
        refuse(res, error_code::kRobotNotReady, "readiness", joinStrings(reasons, "; "));
        return;
      }
      if (!scene_loaded_) {
        refuse(res, error_code::kRobotNotReady, "readiness", "no collision scene is loaded");
        return;
      }
      if (busyLocked()) {
        refuse(res, error_code::kRobotBusy, "readiness", busyMessageLocked());
        return;
      }
      if (!req.expected_scene_revision.empty() && req.expected_scene_revision != scene_revision_) {
        res.scene_revision = scene_revision_;
        refuse(
          res, error_code::kSceneRevisionMismatch, "readiness",
          "the request expects scene revision '" + req.expected_scene_revision +
          "' but the bridge holds '" + scene_revision_ + "'", "scene_revision");
        return;
      }
      if (plan_id.empty()) {
        std::ostringstream text;
        text << "plan-" << std::setw(6) << std::setfill('0') << (plan_counter_ + 1) << "-" << randomHex(6);
        plan_id = text.str();
      } else if (findPlanLocked(plan_id) != nullptr) {
        refuse(
          res, error_code::kInvalidInput, "validation", "plan_id '" + plan_id + "' is already in use",
          "plan_id");
        return;
      }
      ++plan_counter_;
      joints = joints_;
      res.scene_revision = scene_revision_;
      move_group = move_group_;
      setStateLocked(exec_state::kPlanning, plan_id, "planning started");
    }
    res.plan_id = plan_id;

    // Start state: exactly the joint state reported by the controller.
    moveit::core::RobotState start_state(robot_model_);
    start_state.setToDefaultValues();
    start_state.setVariablePositions(joints.names, joints.positions);
    start_state.update();
    moveit_msgs::msg::RobotState start_msg;
    moveit::core::robotStateToRobotStateMsg(start_state, start_msg);
    res.start_state.header.stamp = node_->now();
    res.start_state.name = joints.names;
    res.start_state.position = joints.positions;

    MoveGroupInterface::Plan plan;
    // MoveIt leaves this unset when planning fails.
    plan.planning_time_ = 0.0;
    moveit::core::MoveItErrorCode code(moveit_msgs::msg::MoveItErrorCodes::FAILURE);
    std::string strategy;
    IkOutcome goal_ik;
    {
      std::lock_guard<std::mutex> planning_lock(move_group_mutex_);
      move_group->setPlannerId(parameters.planner_id);
      move_group->setPlanningTime(parameters.planning_time_s);
      move_group->setNumPlanningAttempts(static_cast<unsigned int>(parameters.planning_attempts));
      move_group->setMaxVelocityScalingFactor(parameters.velocity_scaling);
      move_group->setMaxAccelerationScalingFactor(parameters.acceleration_scaling);
      move_group->setGoalPositionTolerance(parameters.position_tolerance_m);
      move_group->setGoalOrientationTolerance(parameters.orientation_tolerance_rad);
      // A joint goal is one configuration; the planner may end within this of it.
      move_group->setGoalJointTolerance(1.0e-6);
      move_group->setPoseReferenceFrame(base_frame_);
      move_group->setEndEffectorLink(tip_frame_);
      move_group->clearPathConstraints();
      move_group->setStartState(start_msg);

      // First choice: one goal configuration, found by collision-aware inverse kinematics
      // seeded at the start state. This keeps the goal configuration repeatable.
      goal_ik = computeIk(target, start_msg, true, goal_ik_timeout_s_);
      std::map<std::string, double> goal_joints;
      if (goal_ik.ok && groupJointsFrom(goal_ik.solution, goal_joints)) {
        move_group->clearPoseTargets();
        if (move_group->setJointValueTarget(goal_joints)) {
          strategy = "seeded_ik_joint_goal";
          code = move_group->plan(plan);
          res.diagnostics.push_back(
            "joint goal from collision-aware inverse kinematics seeded at the start state: " +
            moveit::core::error_code_to_string(code));
        } else {
          res.diagnostics.push_back("the inverse kinematics solution was outside the planning joint limits");
        }
      } else if (goal_ik.answered) {
        res.diagnostics.push_back(
          "collision-aware inverse kinematics seeded at the start state: " +
          moveit::core::error_code_to_string(goal_ik.moveit_code));
      } else {
        res.diagnostics.push_back("collision-aware inverse kinematics: " + goal_ik.error);
      }

      // Otherwise the pose itself is the goal, and MoveIt samples goal configurations.
      if (!code) {
        move_group->clearPoseTargets();
        move_group->setPoseTarget(target, tip_frame_);
        strategy = "pose_constraint_goal";
        code = move_group->plan(plan);
        res.diagnostics.push_back("pose goal for pointer_tip: " + moveit::core::error_code_to_string(code));
      }
      move_group->clearPoseTargets();
    }

    res.goal_strategy = strategy;
    res.moveit_error_code = code.val;
    res.moveit_error_name = moveit::core::error_code_to_string(code);
    res.moveit_planning_time_s = plan.planning_time_;

    bool success = static_cast<bool>(code);
    std::string failure_message;
    std::string failure_stage = "planning";
    const auto & trajectory = plan.trajectory_.joint_trajectory;
    if (success && trajectory.points.empty()) {
      success = false;
      res.moveit_error_code = moveit_msgs::msg::MoveItErrorCodes::INVALID_MOTION_PLAN;
      res.moveit_error_name = moveit::core::error_code_to_string(res.moveit_error_code);
      failure_message = "MoveIt reported success but returned an empty trajectory.";
    }
    if (success) {
      // Check the plan against the request before it is stored: it must start at the
      // start state and end with pointer_tip at the requested pose.
      moveit::core::RobotState end_state(start_state);
      end_state.setVariablePositions(trajectory.joint_names, trajectory.points.back().positions);
      end_state.update();
      const Eigen::Isometry3d base_from_tip =
        end_state.getGlobalLinkTransform(base_frame_).inverse() * end_state.getGlobalLinkTransform(tip_frame_);
      const auto [position_error, orientation_error] = poseError(base_from_tip, toIsometry(target));
      res.planned_tip_pose = tf2::toMsg(base_from_tip);
      res.planned_position_error_m = position_error;
      res.planned_orientation_error_rad = orientation_error;

      double start_deviation = 0.0;
      for (std::size_t i = 0; i < trajectory.joint_names.size(); ++i) {
        const auto it = std::find(joints.names.begin(), joints.names.end(), trajectory.joint_names[i]);
        if (it == joints.names.end()) {
          start_deviation = std::numeric_limits<double>::infinity();
          break;
        }
        const std::size_t index = static_cast<std::size_t>(std::distance(joints.names.begin(), it));
        start_deviation = std::max(
          start_deviation, std::abs(trajectory.points.front().positions[i] - joints.positions[index]));
      }
      // Twice the goal tolerance covers the difference between MoveIt's per-axis
      // orientation tolerance and the single rotation angle measured here.
      if (position_error > 2.0 * parameters.position_tolerance_m ||
        orientation_error > 2.0 * parameters.orientation_tolerance_rad)
      {
        success = false;
        failure_stage = "verification";
        res.moveit_error_code = moveit_msgs::msg::MoveItErrorCodes::GOAL_CONSTRAINTS_VIOLATED;
        res.moveit_error_name = moveit::core::error_code_to_string(res.moveit_error_code);
        failure_message = "The planned trajectory ends " + formatNumber(position_error * 1000.0, 4) +
          " mm and " + formatNumber(orientation_error * 180.0 / M_PI, 4) +
          " degrees from the requested pose, outside the goal tolerance.";
      } else if (start_deviation > start_tolerance_rad_) {
        success = false;
        failure_stage = "verification";
        res.moveit_error_code = moveit_msgs::msg::MoveItErrorCodes::START_STATE_INVALID;
        res.moveit_error_name = moveit::core::error_code_to_string(res.moveit_error_code);
        failure_message = "The planned trajectory does not start at the robot's joint state.";
      }
    } else if (failure_message.empty()) {
      failure_message = explainFailure(target, start_msg, goal_ik, parameters, res.diagnostics);
    }

    const std::int64_t finished = monoRawNs();
    res.planning_duration_s = secondsBetween(started, finished);
    res.created_mono_raw_ns = finished;
    res.created_stamp = node_->now();

    std::lock_guard<std::mutex> lock(mutex_);
    has_last_target_ = true;
    last_target_ = target;
    if (!success) {
      refuse(res, error_code::kTargetUnreachable, failure_stage.c_str(), failure_message);
      last_error_code_ = res.error_code;
      last_message_ = failure_message;
      emitLocked(
        "PLAN_FAILED", plan_id, res.error_code, failure_message,
        JsonObject().add("moveit_error_code", res.moveit_error_name).add("failure_stage", failure_stage)
        .add("planning_duration_s", res.planning_duration_s).str());
      // Idle again with a known state. The failure is in last_error_code and in the event.
      setStateLocked(exec_state::kReady, plan_id, "planning failed; nothing moved");
      return;
    }

    StoredPlan stored;
    stored.id = plan_id;
    stored.order = plan_counter_;
    stored.trajectory = plan.trajectory_;
    stored.start_joint_names = joints.names;
    stored.start_positions = joints.positions;
    stored.scene_revision = res.scene_revision;
    stored.target = target;
    stored.created_mono_raw_ns = finished;
    const auto & last = trajectory.points.back().time_from_start;
    stored.trajectory_duration_s = static_cast<double>(last.sec) + static_cast<double>(last.nanosec) * 1e-9;
    plans_.push_back(stored);
    while (plans_.size() > max_stored_plans_) {
      plans_.erase(plans_.begin());
    }

    res.success = true;
    res.trajectory = trajectory;
    res.trajectory_duration_s = stored.trajectory_duration_s;
    res.message = "plan stored";
    last_error_code_.clear();
    last_message_ = "plan " + plan_id + " stored";
    emitLocked(
      "PLAN_CREATED", plan_id, "", "plan stored",
      JsonObject().add("goal_strategy", strategy).add("trajectory_duration_s", stored.trajectory_duration_s)
      .add("moveit_planning_time_s", res.moveit_planning_time_s)
      .add("planning_duration_s", res.planning_duration_s)
      .add("planned_position_error_m", res.planned_position_error_m)
      .add("planned_orientation_error_rad", res.planned_orientation_error_rad).str());
    setStateLocked(exec_state::kReady, plan_id, "plan ready");
  }

  StoredPlan * findPlanLocked(const std::string & id)
  {
    for (auto & plan : plans_) {
      if (plan.id == id) {
        return &plan;
      }
    }
    return nullptr;
  }

  // -------------------------------------------------------------- execution

  void executeGoal(const std::shared_ptr<ExecuteGoalHandle> & goal_handle)
  {
    const std::string plan_id = goal_handle->get_goal()->plan_id;
    auto result = std::make_shared<ExecutePlan::Result>();
    result->plan_id = plan_id;

    StoredPlan plan;
    std::shared_ptr<MoveGroupInterface> move_group;
    bool refused = false;
    auto feedback = std::make_shared<ExecutePlan::Feedback>();
    {
      std::lock_guard<std::mutex> lock(mutex_);
      const std::int64_t now = monoRawNs();
      std::string code;
      std::string message;
      std::string data;
      const auto reasons = notReadyReasonsLocked(now);
      StoredPlan * stored = findPlanLocked(plan_id);
      if (!reasons.empty()) {
        code = error_code::kRobotNotReady;
        message = joinStrings(reasons, "; ");
      } else if (busyLocked()) {
        code = error_code::kRobotBusy;
        message = busyMessageLocked() +
          (active_plan_id_.empty() ? std::string() : " (plan " + active_plan_id_ + ")");
      } else if (stored == nullptr) {
        code = error_code::kPlanNotFound;
        message = "no stored plan has the id '" + plan_id + "'";
      } else if (stored->invalidated) {
        code = error_code::kPlanInvalidated;
        message = stored->invalidated_reason;
      } else if (stored->scene_revision != scene_revision_ || !scene_loaded_) {
        code = error_code::kPlanInvalidated;
        message = "the plan was made for scene revision '" + stored->scene_revision +
          "' but the scene is now '" + scene_revision_ + "'";
      } else {
        // The robot must still be where the plan starts.
        double worst = 0.0;
        std::string worst_joint;
        for (std::size_t i = 0; i < stored->start_joint_names.size(); ++i) {
          const auto it = std::find(joints_.names.begin(), joints_.names.end(), stored->start_joint_names[i]);
          const double deviation = it == joints_.names.end() ?
            std::numeric_limits<double>::infinity() :
            std::abs(joints_.positions[static_cast<std::size_t>(std::distance(joints_.names.begin(), it))] -
            stored->start_positions[i]);
          if (deviation > worst) {
            worst = deviation;
            worst_joint = stored->start_joint_names[i];
          }
        }
        if (worst > start_tolerance_rad_) {
          code = error_code::kPlanInvalidated;
          message = "the robot is no longer at the plan's start state: " + worst_joint + " differs by " +
            formatNumber(worst, 4) + " rad (tolerance " + formatNumber(start_tolerance_rad_, 4) + " rad)";
          data = JsonObject().add("joint", worst_joint).add("deviation_rad", worst)
            .add("tolerance_rad", start_tolerance_rad_).str();
        }
      }
      if (!code.empty()) {
        result->started = false;
        result->final_state = effectiveStateLocked(now);
        result->error_code = code;
        result->message = message;
        emitLocked("EXECUTION_REFUSED", plan_id, code, message, data);
        result->event_seq = event_seq_;
        refused = true;
      } else {
        plan = *stored;
        move_group = move_group_;
        active_plan_id_ = plan_id;
        last_plan_id_ = plan_id;
        active_goal_ = goal_handle;
        execution_active_ = true;
        stop_requested_ = false;
        timing_ = ExecutionTiming();
        timing_.plan_id = plan_id;
        timing_.trajectory_duration_s = plan.trajectory_duration_s;
        timing_.started_mono_raw_ns = monoRawNs();
        execution_started_ros_ = node_->now();
        last_error_code_.clear();
        last_message_ = "execution of plan " + plan_id + " started";
        setStateLocked(exec_state::kExecuting, plan_id, "execution started");
        emitLocked(
          "EXECUTION_STARTED", plan_id, "", "trajectory handed to MoveIt for execution",
          JsonObject().add("trajectory_duration_s", plan.trajectory_duration_s).str());
        feedback->event_seq = event_seq_;
      }
    }
    publishStatusNow();
    if (refused) {
      goal_handle->abort(result);
      return;
    }

    // The first feedback tells the caller that the plan was accepted and is running.
    feedback->plan_id = plan_id;
    feedback->state = exec_state::kExecuting;
    feedback->trajectory_duration_s = plan.trajectory_duration_s;
    goal_handle->publish_feedback(feedback);

    // Blocks until MoveIt's trajectory execution action reports its result.
    const moveit::core::MoveItErrorCode code = move_group->execute(plan.trajectory);
    const std::int64_t finished = monoRawNs();

    // Give the controller's own goal status a moment to arrive, for the timing record.
    for (int i = 0; i < 40; ++i) {
      {
        std::lock_guard<std::mutex> lock(mutex_);
        if (timing_.controller_goal_status != 0) {
          break;
        }
      }
      std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }

    bool reached_goal = false;
    double goal_deviation = 0.0;
    bool at_rest = true;
    std::int64_t rest_ns = 0;
    if (code) {
      reached_goal = waitForGoalReached(plan, finished, goal_deviation);
    } else {
      // The execution ended early (stopped or failed): see the joints at rest before
      // reporting a final state.
      at_rest = waitForRest(finished, rest_ns);
    }

    std::string final_state;
    {
      std::lock_guard<std::mutex> lock(mutex_);
      timing_.finished_mono_raw_ns = finished;
      timing_.duration_s = secondsBetween(timing_.started_mono_raw_ns, finished);
      std::string message;
      std::string error;
      const std::string moveit_name = moveit::core::error_code_to_string(code);
      if (stop_requested_) {
        timing_.stop_acknowledged_mono_raw_ns = finished;
        timing_.stop_latency_s = secondsBetween(timing_.stop_requested_mono_raw_ns, finished);
        if (code) {
          final_state = reached_goal ? exec_state::kSucceeded : exec_state::kAborted;
          message = "the trajectory had already finished when the stop took effect";
        } else if (at_rest) {
          timing_.motion_ceased_mono_raw_ns = rest_ns;
          timing_.stop_to_rest_s = secondsBetween(timing_.stop_requested_mono_raw_ns, rest_ns);
          final_state = exec_state::kStopped;
          message = "execution stopped on request; MoveIt reported " + moveit_name;
        } else {
          final_state = exec_state::kAborted;
          error = error_code::kExecutionFailed;
          message = "the stop was acknowledged, but the joints were still moving " +
            formatNumber(kRestTimeoutS, 1) + " s later";
        }
        emitLocked(
          "STOP_ACKNOWLEDGED", plan_id, "", "the trajectory execution action reported its end",
          JsonObject().add("stop_latency_s", timing_.stop_latency_s)
          .add("stop_requested_mono_raw_ns", timing_.stop_requested_mono_raw_ns)
          .add("stop_acknowledged_mono_raw_ns", timing_.stop_acknowledged_mono_raw_ns)
          .add("motion_ceased_mono_raw_ns", timing_.motion_ceased_mono_raw_ns)
          .add("stop_to_rest_s", timing_.stop_to_rest_s)
          .add("moveit_error_code", moveit_name)
          .add("controller_goal_status", static_cast<double>(timing_.controller_goal_status)).str());
      } else if (code && reached_goal) {
        final_state = exec_state::kSucceeded;
        message = "execution completed";
      } else if (code) {
        final_state = exec_state::kAborted;
        error = error_code::kExecutionFailed;
        message = "MoveIt reported success, but the joints are " + formatNumber(goal_deviation, 4) +
          " rad from the end of the trajectory";
      } else {
        final_state = exec_state::kAborted;
        error = error_code::kExecutionFailed;
        message = "execution failed; MoveIt reported " + moveit_name +
          (at_rest ? std::string() : "; the joints were still moving afterwards");
      }

      execution_active_ = false;
      active_goal_.reset();
      active_plan_id_.clear();
      stop_requested_ = false;
      last_error_code_ = error;
      last_message_ = message;
      // The robot has moved, so every stored plan now starts somewhere else; they stay
      // stored and are refused by the start-state check.
      setStateLocked(final_state, plan_id, message);
      emitLocked(
        "EXECUTION_FINISHED", plan_id, error, message,
        JsonObject().add("final_state", final_state).add("moveit_error_code", moveit_name)
        .add("duration_s", timing_.duration_s).add("trajectory_duration_s", timing_.trajectory_duration_s)
        .add("stop_requested", timing_.stop_requested).add("stop_latency_s", timing_.stop_latency_s).str());

      result->started = true;
      result->final_state = final_state;
      result->error_code = error;
      result->message = message;
      result->moveit_error_code = code.val;
      result->moveit_error_name = moveit_name;
      result->timing = timing_;
      result->event_seq = event_seq_;
    }
    publishStatusNow();
    if (goal_handle->is_canceling()) {
      goal_handle->canceled(result);
    } else if (final_state == exec_state::kSucceeded) {
      goal_handle->succeed(result);
    } else {
      goal_handle->abort(result);
    }
  }

  /// After MoveIt reports success, confirm from fresh joint states that the robot is at
  /// the last trajectory point.
  bool waitForGoalReached(const StoredPlan & plan, std::int64_t finished_mono_raw_ns, double & deviation)
  {
    const auto & trajectory = plan.trajectory.joint_trajectory;
    const auto & goal = trajectory.points.back().positions;
    deviation = std::numeric_limits<double>::infinity();
    for (int attempt = 0; attempt < 100; ++attempt) {
      JointSnapshot joints;
      {
        std::lock_guard<std::mutex> lock(mutex_);
        joints = joints_;
      }
      if (joints.valid && joints.received_mono_raw_ns >= finished_mono_raw_ns) {
        double worst = 0.0;
        for (std::size_t i = 0; i < trajectory.joint_names.size(); ++i) {
          const auto it = std::find(joints.names.begin(), joints.names.end(), trajectory.joint_names[i]);
          if (it == joints.names.end()) {
            worst = std::numeric_limits<double>::infinity();
            break;
          }
          const std::size_t index = static_cast<std::size_t>(std::distance(joints.names.begin(), it));
          worst = std::max(worst, std::abs(joints.positions[index] - goal[i]));
        }
        deviation = worst;
        if (worst <= goal_reached_tolerance_rad_) {
          return true;
        }
      }
      std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
    return false;
  }

  /// After an execution ended early, wait until two successive joint states received
  /// after the end show the same positions and no velocity. Gives the reception time of
  /// the second one.
  bool waitForRest(std::int64_t finished_mono_raw_ns, std::int64_t & rest_mono_raw_ns)
  {
    JointSnapshot previous;
    const std::int64_t deadline_ns = monoRawNs() + static_cast<std::int64_t>(kRestTimeoutS * 1.0e9);
    while (monoRawNs() < deadline_ns && rclcpp::ok()) {
      JointSnapshot joints;
      {
        std::lock_guard<std::mutex> lock(mutex_);
        joints = joints_;
      }
      if (joints.valid && joints.received_mono_raw_ns >= finished_mono_raw_ns &&
        joints.received_mono_raw_ns != previous.received_mono_raw_ns)
      {
        if (previous.valid) {
          double change = 0.0;
          double speed = 0.0;
          for (std::size_t i = 0; i < joints.positions.size(); ++i) {
            change = std::max(change, std::abs(joints.positions[i] - previous.positions[i]));
            speed = std::max(speed, std::abs(joints.velocities[i]));
          }
          if (change <= kRestPositionChangeRad && speed <= kRestVelocityRadS) {
            rest_mono_raw_ns = joints.received_mono_raw_ns;
            return true;
          }
        }
        previous = joints;
      }
      std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    return false;
  }

  /// Ask MoveIt to stop the active execution. Returns true when a stop is in progress.
  bool requestStop(const std::string & reason)
  {
    std::shared_ptr<MoveGroupInterface> move_group;
    {
      std::lock_guard<std::mutex> lock(mutex_);
      if (state_ == exec_state::kStopping) {
        return true;
      }
      if (state_ != exec_state::kExecuting) {
        return false;
      }
      stop_requested_ = true;
      timing_.stop_requested = true;
      timing_.stop_requested_mono_raw_ns = monoRawNs();
      move_group = move_group_;
      setStateLocked(exec_state::kStopping, active_plan_id_, "stop requested: " + reason);
      emitLocked(
        "STOP_REQUESTED", active_plan_id_, "", reason,
        JsonObject().add("stop_requested_mono_raw_ns", timing_.stop_requested_mono_raw_ns).str());
    }
    last_stop_publish_ns_.store(monoRawNs());
    move_group->stop();
    publishStatusNow();
    return true;
  }

  void handleStop(const StopMotion::Request & req, StopMotion::Response & res)
  {
    const std::string reason = req.reason.empty() ? std::string("stop service called") : req.reason;
    res.accepted = requestStop(reason);
    std::lock_guard<std::mutex> lock(mutex_);
    res.state = effectiveStateLocked(monoRawNs());
    res.active_plan_id = active_plan_id_;
    res.stop_requested_mono_raw_ns = timing_.stop_requested ? timing_.stop_requested_mono_raw_ns : 0;
    res.message = res.accepted ? "stop requested; waiting for the execution action to end" :
      "no execution is active; nothing to stop";
  }

  // ------------------------------------------------------------------ scene

  static std::vector<std::string> idsOf(const std::vector<SceneObject> & objects)
  {
    std::vector<std::string> ids;
    for (const auto & object : objects) {
      ids.push_back(object.id);
    }
    return ids;
  }

  bool validateSceneObjects(std::vector<SceneObject> & objects, std::string & error) const
  {
    std::set<std::string> ids;
    for (auto & object : objects) {
      if (!validIdentifier(object.id, 64)) {
        error = "object id '" + object.id + "' is not a valid identifier";
        return false;
      }
      if (robot_model_->hasLinkModel(object.id)) {
        error = "object id '" + object.id + "' is the name of a robot link";
        return false;
      }
      if (!ids.insert(object.id).second) {
        error = "object id '" + object.id + "' is used more than once";
        return false;
      }
      if (!isFinite(object.pose) || !normaliseOrientation(object.pose)) {
        error = "object '" + object.id + "' needs a finite pose with a unit quaternion";
        return false;
      }
      std::size_t expected = 0;
      switch (object.type) {
        case SceneObject::BOX: expected = 3; break;
        case SceneObject::CYLINDER: expected = 2; break;
        case SceneObject::SPHERE: expected = 1; break;
        case SceneObject::MESH: expected = 0; break;
        default:
          error = "object '" + object.id + "' has an unknown type";
          return false;
      }
      if (object.dimensions.size() != expected) {
        error = "object '" + object.id + "' has " + std::to_string(object.dimensions.size()) +
          " dimensions, expected " + std::to_string(expected);
        return false;
      }
      for (const double value : object.dimensions) {
        if (!std::isfinite(value) || value <= 0.0 || value > 100.0) {
          error = "object '" + object.id + "' has a dimension that is not a positive finite length";
          return false;
        }
      }
      if (object.type == SceneObject::MESH) {
        if (object.vertices.size() < 4 || object.triangles.size() < 12 || object.triangles.size() % 3 != 0) {
          error = "mesh '" + object.id + "' needs at least 4 vertices and 4 triangles";
          return false;
        }
        for (const auto & vertex : object.vertices) {
          if (!std::isfinite(vertex.x) || !std::isfinite(vertex.y) || !std::isfinite(vertex.z)) {
            error = "mesh '" + object.id + "' has a non-finite vertex";
            return false;
          }
        }
        for (const std::uint32_t index : object.triangles) {
          if (index >= object.vertices.size()) {
            error = "mesh '" + object.id + "' has a triangle index outside its vertex list";
            return false;
          }
        }
      } else if (!object.vertices.empty() || !object.triangles.empty()) {
        error = "object '" + object.id + "' is not a mesh but carries mesh data";
        return false;
      }
    }
    return true;
  }

  moveit_msgs::msg::CollisionObject toCollisionObject(const SceneObject & object) const
  {
    moveit_msgs::msg::CollisionObject out;
    out.header.frame_id = base_frame_;
    out.header.stamp = node_->now();
    out.id = object.id;
    out.pose = object.pose;
    out.operation = moveit_msgs::msg::CollisionObject::ADD;
    geometry_msgs::msg::Pose identity;
    identity.orientation.w = 1.0;
    if (object.type == SceneObject::MESH) {
      shape_msgs::msg::Mesh mesh;
      mesh.vertices = object.vertices;
      mesh.triangles.resize(object.triangles.size() / 3);
      for (std::size_t i = 0; i < mesh.triangles.size(); ++i) {
        mesh.triangles[i].vertex_indices = {
          object.triangles[3 * i], object.triangles[3 * i + 1], object.triangles[3 * i + 2]};
      }
      out.meshes.push_back(mesh);
      out.mesh_poses.push_back(identity);
      return out;
    }
    shape_msgs::msg::SolidPrimitive primitive;
    if (object.type == SceneObject::BOX) {
      primitive.type = shape_msgs::msg::SolidPrimitive::BOX;
      primitive.dimensions = {object.dimensions[0], object.dimensions[1], object.dimensions[2]};
    } else if (object.type == SceneObject::CYLINDER) {
      primitive.type = shape_msgs::msg::SolidPrimitive::CYLINDER;
      // SolidPrimitive orders a cylinder as [height, radius].
      primitive.dimensions = {object.dimensions[1], object.dimensions[0]};
    } else {
      primitive.type = shape_msgs::msg::SolidPrimitive::SPHERE;
      primitive.dimensions = {object.dimensions[0]};
    }
    out.primitives.push_back(primitive);
    out.primitive_poses.push_back(identity);
    return out;
  }

  /// Allowed-collision matrix for the scene: MoveIt's matrix for the robot links, plus an
  /// allowed pair for each mounting surface and each link that is fixed to the world.
  bool buildAllowedCollisions(
    const std::vector<SceneObject> & objects, moveit_msgs::msg::AllowedCollisionMatrix & out,
    std::string & error)
  {
    auto request = std::make_shared<moveit_msgs::srv::GetPlanningScene::Request>();
    request->components.components = moveit_msgs::msg::PlanningSceneComponents::ALLOWED_COLLISION_MATRIX;
    auto response = callService<moveit_msgs::srv::GetPlanningScene>(scene_client_, request, 5.0, error);
    if (!response) {
      return false;
    }
    const auto & current = response->scene.allowed_collision_matrix;

    // Keep the rows and columns of robot links only, so entries of removed objects go.
    std::vector<std::size_t> kept;
    for (std::size_t i = 0; i < current.entry_names.size(); ++i) {
      if (robot_model_->hasLinkModel(current.entry_names[i])) {
        kept.push_back(i);
      }
    }
    out = moveit_msgs::msg::AllowedCollisionMatrix();
    for (const std::size_t i : kept) {
      out.entry_names.push_back(current.entry_names[i]);
      moveit_msgs::msg::AllowedCollisionEntry row;
      for (const std::size_t j : kept) {
        row.enabled.push_back(current.entry_values[i].enabled[j]);
      }
      out.entry_values.push_back(row);
    }
    for (std::size_t i = 0; i < current.default_entry_names.size(); ++i) {
      if (robot_model_->hasLinkModel(current.default_entry_names[i])) {
        out.default_entry_names.push_back(current.default_entry_names[i]);
        out.default_entry_values.push_back(current.default_entry_values[i]);
      }
    }

    for (const auto & object : objects) {
      if (!object.allowed_base_contact) {
        continue;
      }
      for (auto & row : out.entry_values) {
        row.enabled.push_back(false);
      }
      out.entry_names.push_back(object.id);
      moveit_msgs::msg::AllowedCollisionEntry row;
      row.enabled.assign(out.entry_names.size(), false);
      out.entry_values.push_back(row);
      const std::size_t object_index = out.entry_names.size() - 1;
      for (const std::string & link : fixed_base_links_) {
        const auto it = std::find(out.entry_names.begin(), out.entry_names.end(), link);
        if (it == out.entry_names.end()) {
          error = "fixed base link '" + link + "' is missing from MoveIt's allowed collision matrix";
          return false;
        }
        const std::size_t link_index = static_cast<std::size_t>(std::distance(out.entry_names.begin(), it));
        out.entry_values[object_index].enabled[link_index] = true;
        out.entry_values[link_index].enabled[object_index] = true;
      }
    }
    return true;
  }

  /// Names of the world objects move_group holds.
  bool knownObjects(std::vector<std::string> & names, std::string & error)
  {
    auto request = std::make_shared<moveit_msgs::srv::GetPlanningScene::Request>();
    request->components.components = moveit_msgs::msg::PlanningSceneComponents::WORLD_OBJECT_NAMES;
    const auto response =
      callService<moveit_msgs::srv::GetPlanningScene>(scene_client_, request, 5.0, error);
    if (!response) {
      return false;
    }
    names.clear();
    for (const auto & object : response->scene.world.collision_objects) {
      names.push_back(object.id);
    }
    return true;
  }

  /// Replace the world objects held by move_group with `objects`, in one scene update.
  bool applyScene(const std::vector<SceneObject> & objects, std::string & error)
  {
    {
      std::lock_guard<std::mutex> lock(mutex_);
      if (!move_group_) {
        error = "move_group is not available";
        return false;
      }
    }
    std::lock_guard<std::mutex> scene_lock(scene_mutex_);

    moveit_msgs::msg::PlanningScene diff;
    diff.is_diff = true;
    diff.robot_state.is_diff = true;

    const std::vector<std::string> wanted = idsOf(objects);
    std::vector<std::string> present;
    if (!knownObjects(present, error)) {
      return false;
    }
    for (const std::string & known : present) {
      if (std::find(wanted.begin(), wanted.end(), known) == wanted.end()) {
        moveit_msgs::msg::CollisionObject removal;
        removal.header.frame_id = base_frame_;
        removal.id = known;
        removal.operation = moveit_msgs::msg::CollisionObject::REMOVE;
        diff.world.collision_objects.push_back(removal);
      }
    }
    for (const auto & object : objects) {
      diff.world.collision_objects.push_back(toCollisionObject(object));
      moveit_msgs::msg::ObjectColor colour;
      colour.id = object.id;
      if (object.allowed_base_contact) {
        colour.color.r = 0.56f;
        colour.color.g = 0.58f;
        colour.color.b = 0.61f;
        colour.color.a = 1.0f;
      } else {
        colour.color.r = 0.604f;
        colour.color.g = 0.655f;
        colour.color.b = 0.694f;
        colour.color.a = 1.0f;
      }
      diff.object_colors.push_back(colour);
    }
    if (!buildAllowedCollisions(objects, diff.allowed_collision_matrix, error)) {
      return false;
    }
    auto request = std::make_shared<moveit_msgs::srv::ApplyPlanningScene::Request>();
    request->scene = diff;
    const auto applied =
      callService<moveit_msgs::srv::ApplyPlanningScene>(apply_scene_client_, request, 10.0, error);
    if (!applied) {
      return false;
    }
    if (!applied->success) {
      error = "move_group rejected the planning scene update";
      return false;
    }

    std::vector<std::string> now_known;
    if (!knownObjects(now_known, error)) {
      return false;
    }
    std::vector<std::string> expected = wanted;
    std::sort(now_known.begin(), now_known.end());
    std::sort(expected.begin(), expected.end());
    if (now_known != expected) {
      error = "after the update move_group holds [" + joinStrings(now_known, ", ") + "] instead of [" +
        joinStrings(expected, ", ") + "]";
      return false;
    }
    return true;
  }

  void handleSetScene(const SetScene::Request & req, SetScene::Response & res)
  {
    res.success = false;
    res.changed = false;
    std::vector<SceneObject> objects = req.objects;
    std::string error;
    if (!validIdentifier(req.scene_revision, 128)) {
      res.error_code = error_code::kInvalidInput;
      res.message = "scene_revision must be 1 to 128 characters from letters, digits, '_', '-', '.' and ':'";
      res.affected = "scene_revision";
      return;
    }
    if (!validateSceneObjects(objects, error)) {
      res.error_code = error_code::kInvalidInput;
      res.message = error;
      res.affected = "objects";
      return;
    }
    {
      std::lock_guard<std::mutex> lock(mutex_);
      res.scene_revision = scene_revision_;
      res.object_ids = scene_object_ids_;
      if (!move_group_ready_) {
        res.error_code = error_code::kRobotNotReady;
        res.message = "move_group is not available";
        return;
      }
      if (busyLocked()) {
        res.error_code = error_code::kRobotBusy;
        res.message = busyMessageLocked() + "; the scene cannot be replaced now";
        return;
      }
      if (scene_loaded_ && req.scene_revision == scene_revision_) {
        if (!req.content_sha256.empty() && req.content_sha256 == scene_hash_) {
          res.success = true;
          res.message = "this scene revision is already in force";
          return;
        }
        res.error_code = error_code::kInvalidInput;
        res.message = "scene revision '" + req.scene_revision +
          "' is already in force with different content; send a new revision label";
        res.affected = "scene_revision";
        return;
      }
      scene_update_in_progress_ = true;
    }

    const bool applied = applyScene(objects, error);

    std::lock_guard<std::mutex> lock(mutex_);
    scene_update_in_progress_ = false;
    const std::string previous_revision = scene_revision_;
    if (!applied) {
      // What move_group now holds is not known to match any revision.
      scene_loaded_ = false;
      scene_revision_.clear();
      scene_hash_.clear();
      scene_object_ids_.clear();
      res.invalidated_plan_ids = invalidatePlansLocked(
        "the collision scene update after revision '" + previous_revision + "' failed");
      res.scene_revision.clear();
      res.object_ids.clear();
      res.error_code = error_code::kSceneRejected;
      res.message = error;
      last_error_code_ = res.error_code;
      last_message_ = error;
      emitLocked("SCENE_APPLIED", "", res.error_code, error, JsonObject().add("applied", false).str());
      return;
    }
    scene_loaded_ = true;
    scene_revision_ = req.scene_revision;
    scene_hash_ = req.content_sha256;
    scene_object_ids_ = idsOf(objects);
    res.invalidated_plan_ids = invalidatePlansLocked(
      "the scene changed from revision '" + previous_revision + "' to '" + req.scene_revision +
      "' after the plan was made");
    res.success = true;
    res.changed = true;
    res.scene_revision = scene_revision_;
    res.object_ids = scene_object_ids_;
    res.message = "scene applied";
    last_error_code_.clear();
    last_message_ = "scene revision " + scene_revision_ + " applied";
    emitLocked(
      "SCENE_APPLIED", "", "", "scene revision " + scene_revision_ + " applied",
      JsonObject().add("applied", true).add("object_ids", scene_object_ids_)
      .add("previous_revision", previous_revision).add("source", "request").str());
    if (!res.invalidated_plan_ids.empty()) {
      emitLocked(
        "PLANS_INVALIDATED", "", error_code::kPlanInvalidated, "stored plans were made for another scene",
        JsonObject().add("plan_ids", res.invalidated_plan_ids).str());
    }
  }

  std::vector<std::string> invalidatePlansLocked(const std::string & reason)
  {
    std::vector<std::string> ids;
    for (auto & plan : plans_) {
      if (!plan.invalidated) {
        plan.invalidated = true;
        plan.invalidated_reason = reason;
        ids.push_back(plan.id);
      }
    }
    return ids;
  }

  // ------------------------------------------------------------------- data

  // "At rest" after a stop: successive joint states within these bounds.
  static constexpr double kRestPositionChangeRad = 1.0e-6;
  static constexpr double kRestVelocityRadS = 1.0e-3;
  static constexpr double kRestTimeoutS = 2.0;

  rclcpp::Node::SharedPtr node_;
  rclcpp::Logger logger_;
  const std::string instance_id_;

  std::string group_;
  std::string base_frame_;
  std::string tip_frame_;
  std::string controller_manager_;
  std::string trajectory_controller_;
  std::string state_broadcaster_;
  PlanParameters defaults_;
  double start_tolerance_rad_ = 0.005;
  double goal_reached_tolerance_rad_ = 0.005;
  double joint_state_timeout_s_ = 0.5;
  int goal_ik_timeout_s_ = 1;
  std::size_t max_stored_plans_ = 32;
  double status_rate_hz_ = 20.0;
  double pointer_ray_length_m_ = 0.15;

  robot_model_loader::RobotModelLoaderPtr model_loader_;
  moveit::core::RobotModelConstPtr robot_model_;
  const moveit::core::JointModelGroup * joint_group_ = nullptr;
  std::vector<std::string> group_joint_names_;
  std::vector<std::string> link_names_;
  std::vector<std::string> fixed_base_links_;

  rclcpp::CallbackGroup::SharedPtr services_group_;
  rclcpp::CallbackGroup::SharedPtr clients_group_;
  rclcpp::CallbackGroup::SharedPtr state_group_;
  rclcpp::CallbackGroup::SharedPtr timer_group_;

  rclcpp::Publisher<BridgeStatus>::SharedPtr status_pub_;
  rclcpp::Publisher<BridgeEvent>::SharedPtr event_pub_;
  rclcpp::Publisher<visualization_msgs::msg::MarkerArray>::SharedPtr marker_pub_;
  rclcpp::Subscription<sensor_msgs::msg::JointState>::SharedPtr joint_state_sub_;
  rclcpp::Subscription<action_msgs::msg::GoalStatusArray>::SharedPtr controller_status_sub_;
  rclcpp::Client<moveit_msgs::srv::GetPositionIK>::SharedPtr ik_client_;
  rclcpp::Client<moveit_msgs::srv::GetStateValidity>::SharedPtr validity_client_;
  rclcpp::Client<moveit_msgs::srv::GetPlanningScene>::SharedPtr scene_client_;
  rclcpp::Client<moveit_msgs::srv::ApplyPlanningScene>::SharedPtr apply_scene_client_;
  rclcpp::Client<moveit_msgs::srv::QueryPlannerInterfaces>::SharedPtr planners_client_;
  rclcpp::Client<controller_manager_msgs::srv::ListHardwareComponents>::SharedPtr hardware_client_;
  rclcpp::Client<controller_manager_msgs::srv::ListControllers>::SharedPtr controllers_client_;
  std::shared_ptr<rclcpp::AsyncParametersClient> description_client_;
  rclcpp::Service<PlanToPose>::SharedPtr plan_service_;
  rclcpp::Service<SetScene>::SharedPtr scene_service_;
  rclcpp::Service<StopMotion>::SharedPtr stop_service_;
  rclcpp::Service<GetState>::SharedPtr state_service_;
  rclcpp_action::Server<ExecutePlan>::SharedPtr execute_server_;
  rclcpp::TimerBase::SharedPtr status_timer_;

  std::thread init_thread_;
  std::thread monitor_thread_;
  std::atomic<bool> shutting_down_{false};
  std::atomic<int> active_execution_threads_{0};
  std::atomic<std::int64_t> last_stop_publish_ns_{0};
  int marker_divider_ = 0;

  // Serialises use of the MoveGroupInterface for planning.
  std::mutex move_group_mutex_;
  // Serialises planning scene updates.
  std::mutex scene_mutex_;
  // Serialises assembling and publishing a status, so statuses leave in order.
  std::mutex status_publish_mutex_;
  // Guards the forward-kinematics scratch state.
  std::mutex fk_mutex_;
  std::unique_ptr<moveit::core::RobotState> fk_state_;

  // Guards everything below.
  std::mutex mutex_;
  std::shared_ptr<MoveGroupInterface> move_group_;
  std::string init_error_;
  std::vector<std::string> planner_ids_;
  BackendVerdict backend_;
  bool move_group_ready_ = false;
  bool controllers_ready_ = false;
  std::vector<std::string> active_controllers_;
  bool last_reported_ready_ = false;
  JointSnapshot joints_;

  std::string state_ = exec_state::kReady;
  std::string active_plan_id_;
  std::string last_plan_id_;
  std::string last_error_code_;
  std::string last_message_;
  std::uint64_t event_seq_ = 0;
  std::uint64_t plan_counter_ = 0;
  std::vector<StoredPlan> plans_;

  bool scene_loaded_ = false;
  bool scene_update_in_progress_ = false;
  std::string scene_revision_;
  std::string scene_hash_;
  std::vector<std::string> scene_object_ids_;

  bool execution_active_ = false;
  bool stop_requested_ = false;
  std::shared_ptr<ExecuteGoalHandle> active_goal_;
  ExecutionTiming timing_;
  rclcpp::Time execution_started_ros_{0, 0, RCL_ROS_TIME};

  bool has_last_target_ = false;
  geometry_msgs::msg::Pose last_target_;
};

}  // namespace mri_robot_bridge

int main(int argc, char ** argv)
{
  rclcpp::init(argc, argv);
  rclcpp::NodeOptions options;
  options.automatically_declare_parameters_from_overrides(true);
  auto node = std::make_shared<rclcpp::Node>("cortexnav_bridge", options);

  int exit_code = 0;
  bool threads_left = false;
  try {
    auto bridge = std::make_shared<mri_robot_bridge::BridgeNode>(node);
    rclcpp::executors::MultiThreadedExecutor executor(rclcpp::ExecutorOptions(), 8);
    executor.add_node(node);
    executor.spin();
    bridge->shutdown();
    threads_left = bridge->executionThreadsLeft();
  } catch (const std::exception & error) {
    RCLCPP_FATAL(node->get_logger(), "bridge node failed: %s", error.what());
    exit_code = 1;
  }
  rclcpp::shutdown();
  if (threads_left) {
    // An execution thread is still blocked inside MoveIt; do not run destructors under it.
    std::_Exit(exit_code);
  }
  return exit_code;
}
