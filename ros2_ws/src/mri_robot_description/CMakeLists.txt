cmake_minimum_required(VERSION 3.8)
project(mri_robot_description)

find_package(ament_cmake REQUIRED)
find_package(Python3 REQUIRED COMPONENTS Interpreter)

# The pointer mesh is built from the tool definition so that the modelled body and the
# tool0 -> pointer_tip calibration can never drift apart.
set(POINTER_TOOL_YAML "${CMAKE_CURRENT_SOURCE_DIR}/config/pointer_tool.yaml")
set(POINTER_MESH_SCRIPT "${CMAKE_CURRENT_SOURCE_DIR}/scripts/generate_pointer_mesh.py")
set(POINTER_MESH "${CMAKE_CURRENT_BINARY_DIR}/meshes/pointer_tool.stl")

add_custom_command(
  OUTPUT "${POINTER_MESH}"
  COMMAND "${CMAKE_COMMAND}" -E make_directory "${CMAKE_CURRENT_BINARY_DIR}/meshes"
  COMMAND "${Python3_EXECUTABLE}" "${POINTER_MESH_SCRIPT}"
          --tool "${POINTER_TOOL_YAML}" --output "${POINTER_MESH}"
  DEPENDS "${POINTER_TOOL_YAML}" "${POINTER_MESH_SCRIPT}"
  COMMENT "Generating the pointer tool mesh"
  VERBATIM
)
add_custom_target(pointer_tool_mesh ALL DEPENDS "${POINTER_MESH}")

# The table and the fixed obstacles have one description, the workcell manifest of the
# source tree. It is installed here so that the stack starts with exactly that scene.
set(WORKCELL_MANIFEST
    "${CMAKE_CURRENT_SOURCE_DIR}/../../../fixtures/manifests/workcell_default.json"
    CACHE FILEPATH "Workcell manifest installed as config/workcell_default.json")
if(NOT EXISTS "${WORKCELL_MANIFEST}")
  message(FATAL_ERROR "The workcell manifest ${WORKCELL_MANIFEST} does not exist. "
                      "Pass -DWORKCELL_MANIFEST=<path> when building outside the source tree.")
endif()

install(FILES "${POINTER_MESH}" DESTINATION share/${PROJECT_NAME}/meshes)
install(FILES "${WORKCELL_MANIFEST}" DESTINATION share/${PROJECT_NAME}/config
        RENAME workcell_default.json)
install(DIRECTORY urdf srdf config DESTINATION share/${PROJECT_NAME})
install(PROGRAMS scripts/generate_pointer_mesh.py DESTINATION lib/${PROJECT_NAME})

ament_package()
