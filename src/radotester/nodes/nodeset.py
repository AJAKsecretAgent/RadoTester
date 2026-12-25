"""Beam node sets: source positions on a partial sphere around the target.

All positions are in the room frame in mm. A node is a source position plus the
point its beam is aimed at; by default every beam is aimed at the target.

The planned target centre is the origin of the room frame (docs/frames.md), so
it is a fixed point of the project and not a setting.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Annotated

import numpy as np
from pydantic import Field, PositiveFloat, PositiveInt

from radotester.configio import ConfigModel, Vector3, load_config
from radotester.transforms import (
    BoolArray,
    FloatArray,
    freeze_fields,
    frozen_array,
    make_transform,
)

# Planned target centre in the room frame, mm: the origin, by the definition of
# the room frame.
PLANNED_TARGET_MM: Vector3 = (0.0, 0.0, 0.0)


@dataclass(frozen=True, eq=False)
class NodeSet:
    """Source positions and aim points of a set of beams.

    Attributes
    ----------
    source_mm
        Radiation source position of each node in the room frame, shape (n, 3).
    aim_mm
        Point each beam axis passes through, room frame, shape (n, 3): the
        planned target centre, which is the room origin, for an isocentric
        beam.
    """

    source_mm: FloatArray
    aim_mm: FloatArray

    def __post_init__(self) -> None:
        """Freeze every array and check its shape."""
        freeze_fields(self, {"source_mm": (-1, 3)})
        freeze_fields(self, {"aim_mm": self.source_mm.shape})

    def __len__(self) -> int:
        """Return the number of nodes."""
        return int(self.source_mm.shape[0])

    @property
    def direction(self) -> FloatArray:
        """Unit beam direction of each node, from source to aim point, shape (n, 3)."""
        offset_mm = self.aim_mm - self.source_mm
        unit: FloatArray = offset_mm / np.linalg.norm(offset_mm, axis=1, keepdims=True)
        return unit


class CouchConfig(ConfigModel):
    """Couch geometry that limits where a source may be placed."""

    top_z_mm: float
    clearance_mm: PositiveFloat


class NodeConfig(ConfigModel):
    """Schema of ``configs/nodes.yaml``.

    ``imager_keep_out_half_angle_deg`` is the half angle, in degrees, of the
    cone about each imager line of sight that the linac must stay out of.
    ``posture_clearance_mm`` is the smallest gap, in mm, that a planned
    posture keeps between the moving arm and the solids of the room.
    """

    source_to_target_mm: PositiveFloat
    candidate_count: PositiveInt
    couch: CouchConfig
    imager_keep_out_half_angle_deg: Annotated[float, Field(gt=0.0, lt=90.0)]
    posture_clearance_mm: PositiveFloat


def load_node_config(path: Path) -> NodeConfig:
    """Read and validate the node configuration file at ``path``."""
    return load_config(path, NodeConfig)


def sphere_lattice(count: int) -> FloatArray:
    """Return ``count`` unit vectors spread evenly over the sphere, shape (count, 3).

    The points follow a Fibonacci spiral, so the layout is deterministic.
    """
    index = np.arange(count)
    height = 1.0 - (2.0 * index + 1.0) / count
    azimuth_rad = index * np.pi * (3.0 - np.sqrt(5.0))
    radius = np.sqrt(1.0 - height**2)
    lattice: FloatArray = np.column_stack(
        [radius * np.cos(azimuth_rad), radius * np.sin(azimuth_rad), height]
    )
    return lattice


def above_couch(source_mm: FloatArray, couch: CouchConfig) -> BoolArray:
    """Return which sources, (n, 3) in mm, clear the couch top by the set margin."""
    clear: BoolArray = source_mm[:, 2] >= couch.top_z_mm + couch.clearance_mm
    return clear


def clear_of_sightline(
    direction_from_target: FloatArray, axis: FloatArray, half_angle_rad: float
) -> BoolArray:
    """Return which unit directions, shape (n, 3), stay outside a sightline cone.

    The cone about ``axis`` is two-sided: both the imager source side and its
    detector side of the line through the target are blocked.
    """
    cosine = np.abs(direction_from_target @ (axis / np.linalg.norm(axis)))
    clear: BoolArray = cosine < np.cos(half_angle_rad)
    return clear


def _checked_sightline_axes(sightline_axes: FloatArray) -> FloatArray:
    """Return imager sightline axes as a read-only array of shape (n, 3).

    Raises
    ------
    ValueError
        If the shape is not (n, 3), or an axis is zero or not finite and so
        has no direction.
    """
    axes = frozen_array(sightline_axes, (-1, 3), "sightline_axes")
    length = np.linalg.norm(axes, axis=1)
    if not np.all(np.isfinite(length) & (length > 0.0)):
        raise ValueError("every sightline axis must be a finite, non-zero vector")
    return axes


def generate_nodes(config: NodeConfig, sightline_axes: FloatArray) -> NodeSet:
    """Return the isocentric node set allowed by the couch and the imagers.

    Parameters
    ----------
    config
        Source-to-target distance in mm, candidate count, couch and the
        keep-out half angle about each imager sightline.
    sightline_axes
        Direction of each imager line of sight through the target, room
        frame, shape (n, 3), of any non-zero length; for example the
        directions from the target toward each X-ray source. No row means no
        imager.

    Returns
    -------
    The candidates that clear the couch and lie outside the keep-out cone at
    both ends of every sightline, in lattice order, on the sphere about the
    planned target centre and each aimed at it.

    Raises
    ------
    ValueError
        If ``sightline_axes`` is not of shape (n, 3) or holds an axis without
        a direction.
    """
    axes = _checked_sightline_axes(sightline_axes)
    half_angle_rad = float(np.deg2rad(config.imager_keep_out_half_angle_deg))
    target_mm = np.array(PLANNED_TARGET_MM)
    direction = sphere_lattice(config.candidate_count)
    source_mm = target_mm + config.source_to_target_mm * direction
    keep = above_couch(source_mm, config.couch)
    for axis in axes:
        keep &= clear_of_sightline(direction, axis, half_angle_rad)
    kept_mm = source_mm[keep]
    return NodeSet(kept_mm, np.broadcast_to(target_mm, kept_mm.shape))


def with_aim_offsets(nodes: NodeSet, aim_offset_mm: FloatArray) -> NodeSet:
    """Return a non-isocentric copy of ``nodes``.

    Each beam is re-aimed at the planned target centre displaced by its row
    of ``aim_offset_mm``, shape (n, 3), mm, room frame. Sources do not move.
    """
    return NodeSet(nodes.source_mm, np.array(PLANNED_TARGET_MM) + aim_offset_mm)


def node_tool_poses(nodes: NodeSet) -> FloatArray:
    """Return the nominal tool pose ``T_room_tool`` of each node, shape (n, 4, 4).

    The tool origin sits at the source and its +z axis is the beam direction.
    The roll about the beam is fixed by a convention: the tool x axis is
    perpendicular to the beam and to the room axis least aligned with it.
    """
    z_axis = nodes.direction
    least_aligned = np.argmin(np.abs(z_axis), axis=1)
    reference = np.eye(3)[least_aligned]
    x_axis = np.cross(reference, z_axis)
    x_axis /= np.linalg.norm(x_axis, axis=1, keepdims=True)
    y_axis = np.cross(z_axis, x_axis)
    rotation = np.stack([x_axis, y_axis, z_axis], axis=-1)
    return make_transform(rotation, nodes.source_mm)
