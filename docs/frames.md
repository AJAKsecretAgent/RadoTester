# Coordinate frames

RadoTester uses one room frame, a chain of frames along the arm, one frame per
X-ray imager and one frame fixed in the phantom. Lengths are in millimetres and
angles in radians everywhere in the code, and detector coordinates are in
pixels; YAML files hold millimetres and degrees, except where a field name
states another unit (the solver tolerances in `robot.yaml` are in radians), and
are converted when they are loaded.

## Naming rule

A transform named `T_a_b` is the pose of frame `b` expressed in frame `a`. It
maps the coordinates of a point given in `b` to coordinates in `a`, so
transforms chain by matching inner names:

```
T_room_tool = T_room_base @ T_base_link1 @ ... @ T_link5_link6 @ T_flange_tool
```

## Frame tree

```mermaid
graph TD
    room["room<br/>origin: planned target centre, +z up, +y to couch head end"]
    base["base<br/>arm mounting point on the floor"]
    l1["link 1"]
    l2["link 2"]
    l3["link 3"]
    l4["link 4"]
    l5["link 5"]
    flange["link 6 = flange"]
    tool["tool<br/>origin: radiation source, +z: beam axis"]
    node["node i<br/>nominal tool pose for beam i"]
    camera["camera k<br/>origin: X-ray source, +z: central ray"]
    target["target<br/>origin: target centre in the phantom, carries the fiducials"]

    room -- "T_room_base (robot.yaml: base)" --> base
    base -- "joint 1" --> l1
    l1 -- "joint 2" --> l2
    l2 -- "joint 3" --> l3
    l3 -- "joint 4" --> l4
    l4 -- "joint 5" --> l5
    l5 -- "joint 6" --> flange
    flange -- "T_flange_tool (robot.yaml: tool)" --> tool
    room -- "T_room_tool per node (nodes.yaml)" --> node
    room -- "T_room_camera per imager (imaging.yaml: pose)" --> camera
    room -- "T_room_target (phantom setup; identity when perfect)" --> target
```

## Frames

| Frame | Origin | Axes | Defined in |
|---|---|---|---|
| room | Planned target centre | +z up, +y toward the head end of the couch, +x completes a right-handed set (lateral) | This document: the origin is the planned target centre by definition, and no configuration key holds it |
| base | Arm mounting point on the floor | +z is the axis of joint 1 | `configs/robot.yaml` (`base`) |
| link i (i = 1..6) | On the axis of joint i | +z is the axis of joint i | `configs/robot.yaml` (`joints`) |
| flange | Same as link 6 | Same as link 6 | `configs/robot.yaml` (`joints`) |
| tool | Radiation source | +z is the beam axis, pointing away from the linac | `configs/robot.yaml` (`tool`) |
| node i | Source position of beam i | +z points from the source to the aim point | `configs/nodes.yaml` |
| camera k | X-ray source of imager k (the pinhole) | +z along the central ray, from the source toward the detector; +x along detector columns (u); +y along detector rows (v) | `configs/imaging.yaml` (`cameras[k].pose`) |
| target | Planned target centre, fixed in the phantom | Fixed in the phantom; they coincide with the room axes when the phantom is set up perfectly | `configs/imaging.yaml` (`fiducials_mm` are given in this frame) |

The planned target centre is the origin of the room frame by definition. It is
therefore not a setting: positions given in the room frame are measured from
it, the nodes are placed about it and the central rays of the imagers pass
through it. Only the phantom can be elsewhere: `T_room_target` is where a
setup really puts the target frame, and it is the identity when the setup is
perfect.

## Imager sightlines

A node is not allowed where the linac would block an imager: inside a cone of
the half angle given in `nodes.yaml` about each imager's line of sight through
the planned target centre. The axes of those lines are not typed into
`nodes.yaml`. They are derived from the camera poses of `imaging.yaml`: one
unit vector per imager, pointing from the planned target centre to that
imager's X-ray source.

## Link frames

The arm follows the modified Denavit-Hartenberg convention. The pose of link
frame i in link frame i-1 is

```
T_{i-1}_i = Rx(alpha_{i-1}) · Tx(a_{i-1}) · Rz(theta_i) · Tz(d_i)
```

where `alpha` and `a` describe link i-1, `d` is the offset along joint axis i,
and `theta_i` is the commanded joint angle plus the `theta_offset` of that
joint. The same parameter table drives the forward kinematics in
`radotester.kinematics` and the 3D scene in `radotester.viz`.

## Pose errors

A beam-axis pose error is stored as a translation and a rotation vector, both
in the room frame: the translation is the actual minus the nominal source
position, and the rotation vector takes the nominal tool orientation to the
actual one (`R_actual = Exp(rotation) · R_nominal`).

The kinematic tool error, one of the causes of such a pose error, is stated in
the nominal tool frame, as the pose of the real source frame in that frame:

```
T_tool_source = [ Exp([tilt_x, tilt_y, 0]) | tool_offset_mm ]
T_flange_tool_real = T_flange_tool · T_tool_source
```

`tool_offset_mm` is the position of the real radiation source in the nominal
tool frame and is not turned by the tilt. The two tilt components, in radians,
are the x and y components of a rotation vector in the nominal tool frame
whose z component is zero: a positive tilt about x leans the beam toward tool
-y, and a positive tilt about y leans it toward tool +x. Roll about the beam
axis is not modelled, because a rotationally symmetric beam does not change
under it.

## Detector coordinates

Each imager is a pinhole camera. Detector coordinates `(u, v)` are continuous
and in pixels, with pixel centres at integer values, so a detector of N columns
and M rows (`detector_size_px`) spans u from -0.5 to N - 0.5 and v from -0.5 to
M - 0.5, edges included. A point `(x, y, z)` in the camera frame, in
millimetres, is seen at

```
u = principal_u + (source_to_detector_mm / pixel_pitch_mm) · x / z
v = principal_v + (source_to_detector_mm / pixel_pitch_mm) · y / z
```

where the principal point is the foot of the central ray on the detector. Only
points in front of the source (z > 0) have an image.

The projection itself is not clipped: it returns the coordinates at which the
detector plane is met, on the detector or beyond it. Localisation enforces the
field of view. Every fiducial must be imaged on the detector of every real
camera, judged on its true image before detector noise is added; if one falls
outside the bounds above, localisation raises an error instead of returning a
pose. Detector noise may carry a coordinate past an edge without that effect.

## Imaging errors

The localisation software works with the assumed cameras of `imaging.yaml`; an
imaging error states how the real ones differ, in the room frame and with the
same convention as the pose errors above. For each camera the translation is
the real minus the assumed X-ray source position, and the rotation vector
takes the assumed camera orientation to the real one about the camera's own
source (`R_real = Exp(rotation) · R_assumed`), so a rotation alone leaves the
source where it is.

Three noise terms complete the model, each a standard deviation that is
finite and zero or positive: detector noise in pixels on every `u` and `v`,
noise in millimetres on each axis of the estimated target position, and
rotation-vector noise in radians that turns the estimated target orientation
in the room frame (`R_noisy = Exp(noise) · R_estimated`).
