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

For a patient lying on the back with the head toward +y, the axes of the room
frame, and of the target frame of a phantom at its planned pose, are the
anatomical axes: x is the left-right axis (+x toward the patient's left), y
the superior-inferior axis (+y toward the head) and z the anterior-posterior
axis (+z toward the front, which is up).

The two virtual films of `configs/dose.yaml` pass through the target centre
and are fixed in the target frame. The axial film is perpendicular to the
superior-inferior axis and spans x and z; the sagittal film is perpendicular
to the left-right axis and spans y and z. Both hold the anterior-posterior
axis z, so the end-to-end test reads the left-right offset from the axial
film alone, the superior-inferior offset from the sagittal film alone and the
anterior-posterior offset as the mean of the two.

The end-to-end offset is the offset from the planned dose, not from the
target centre. On each film the centre of a dose is the centroid of the dose
in excess of a fraction of the film's maximum (`metric.isodose_level` in
`configs/dose.yaml`), and the offset is the centre of the delivered dose minus
the centre of the planned dose. The planned centre lies about 0.96 mm anterior
of the target centre in this model, because the beams come from the anterior
side only and are attenuated on their way in. Both the weighting by the excess
and the planned dose as the reference are choices of this project; the
published method thresholds the film and measures from the geometric centre
of the target.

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

### The alignment laser

Two axes leave the tool: the radiation beam and the alignment laser, which is
used to calibrate the path and to verify it. By convention the laser lies along
the nominal tool z axis of the real arm, starting at the nominal tool origin.
Its pose error therefore carries every arm error (encoder offsets, link
lengths, twists and offsets) and none of the tool error: `tool_offset_mm` and
`tool_tilt_rad` are the pose of the radiation source relative to the laser,
`T_tool_source` above.

Path calibration is done with the laser. The correction it records at each
node is the pose error of the laser axis at calibration time, so it removes an
arm error that has not changed since and never removes a tool error. The
correction is subtracted to first order: translation from translation and
rotation vector from rotation vector.

## Delivered beams

A delivered beam is the pose of its source frame in the frame of the true
target, `T_target_source`: the origin is the source and +z the beam axis.
Under image guidance the target is localised before every node and the planned
beam (the nominal tool pose of the node relative to the planned target, which
is the room frame) is re-aimed to follow the estimate. The residual pose error
of the laser axis is then applied in the room frame as stated above, and the
tool error in the tool frame:

```
T_target_source = inverse(T_room_target) · E_i ( T_room_target_estimate_i · T_room_tool_i ) · T_tool_source
```

where `E_i` displaces a pose by the pose error of the laser axis at node i,
which is the arm error less the calibration record, and `T_tool_source` is the
tool error defined above.

### Limits of the delivery model

Under image guidance (`tracked_beams`) the tool part is exact for any pose of
the phantom: the tool error is one fixed transform in the tool frame, so a
tool error alone makes every beam miss the target centre by the same distance,
however the phantom is turned. Without image guidance (`fixed_beams`, which the
laser coincidence and path verification models use) the tool error is applied
to first order with the arm error; when an arm error and a tool error are both
present the two functions differ by their cross term, about 0.001 mm for
errors of the size of the nominal budget.

The arm part is not exact. The arm error and its calibration record are both
taken at the planned posture of each node, and the change of posture that
re-aiming needs is neglected. That holds for target offsets of millimetres and
rotations of a few degrees, with these measured sizes:

- For a calibrated arm, what is left out is about one to two times the
  uncorrected arm error (the calibration record plus the residual) times the
  rotation of the target in rad: roughly 0.1 to 0.2 mm per node and 0.02 mm in
  the mean over the nodes for a 3 mm raw arm error and a phantom turned by 3
  degrees. An arm that has not changed since its calibration therefore reads
  as free of error at any phantom pose, where a real one would keep this
  remainder.
- A pure shift of the phantom by 5 mm leaves about 0.02 mm.
- The calibration correction is of first order, as stated above: it neglects
  0.002 to 0.010 mm per node for raw arm misses of 1.4 to 4 mm.

How much of a tool offset or tool tilt shifts the dose as a whole, and how
much of it blurs the dose, is decided by the roll of the tool about each beam
at the planned postures, which the planner leaves free and the planned dose
does not depend on. With the rolls the inverse kinematics chose here, about
80 % of an offset along tool x appears as a shift, so the tool lines of an
error budget hold for this pattern of rolls and would change with the
inverse-kinematics seeds of `robot.yaml`.

The miss of a beam is the point of its axis closest to the target centre,
given by its components along the x and y axes of that beam's own source
frame, in millimetres.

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
