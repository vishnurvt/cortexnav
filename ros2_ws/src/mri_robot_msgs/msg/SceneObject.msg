# One collision object of the workcell.
#
# The pose is T_base_link_from_object: it maps points expressed in the object frame into
# base_link. Lengths are metres.

uint8 BOX=1
uint8 CYLINDER=2
uint8 SPHERE=3
uint8 MESH=4

# Unique within a scene.
string id
uint8 type

geometry_msgs/Pose pose

# BOX: full side lengths [x, y, z], centred on the object origin.
# CYLINDER: [radius, height], axis along the object's z, centred on the object origin.
# SPHERE: [radius], centred on the object origin.
# MESH: empty.
float64[] dimensions

# MESH only. Vertices in the object frame, and triangles as consecutive index triples.
geometry_msgs/Point[] vertices
uint32[] triangles

# True for the surface the robot is mounted on. Contact between this object and the robot
# links that are rigidly fixed to the world (the base) is then expected and not reported.
# It never affects a link that can move.
bool allowed_base_contact
