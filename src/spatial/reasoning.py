"""Spatial relationship reasoning for 3D scenes.

Computes qualitative and quantitative spatial relationships between
objects in 3D space: relative position (above, below, left, right,
in front, behind), containment, proximity, and support relationships.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum, auto

import torch

from ..point_cloud.detection import BoundingBox3D, box_iou_3d


class SpatialRelation(Enum):
    """Qualitative spatial relationships between two objects."""

    ABOVE = auto()
    BELOW = auto()
    LEFT_OF = auto()
    RIGHT_OF = auto()
    IN_FRONT_OF = auto()
    BEHIND = auto()
    INSIDE = auto()
    CONTAINS = auto()
    NEAR = auto()
    FAR = auto()
    TOUCHING = auto()
    SUPPORTS = auto()


@dataclass
class SpatialQuery:
    """A spatial relationship query result.

    Attributes:
        subject: Name or ID of the subject object.
        relation: The spatial relationship.
        object_name: Name or ID of the reference object.
        confidence: Confidence score in [0, 1].
        distance: Euclidean distance between object centers.
    """

    subject: str
    relation: SpatialRelation
    object_name: str
    confidence: float
    distance: float


@dataclass
class SceneObject:
    """An object in a 3D scene with a bounding box and label.

    Attributes:
        name: Object identifier.
        bbox: 3D bounding box.
        class_label: Semantic class label.
    """

    name: str
    bbox: BoundingBox3D
    class_label: str = "unknown"


def compute_relative_position(
    subject: BoundingBox3D, reference: BoundingBox3D, threshold: float = 0.3
) -> list[SpatialRelation]:
    """Determine qualitative spatial relations between two objects.

    Compares bounding box centers along each axis. A relation is reported
    when the offset along that axis exceeds the threshold (relative to
    the reference object's size along that axis).

    Args:
        subject: The subject object's bounding box.
        reference: The reference object's bounding box.
        threshold: Minimum relative offset to report a relation.

    Returns:
        List of spatial relations from subject to reference.
    """
    delta = subject.center - reference.center
    ref_size = reference.size.clamp(min=1e-6)
    normalized = delta / ref_size

    relations = []

    if normalized[1] > threshold:
        relations.append(SpatialRelation.ABOVE)
    elif normalized[1] < -threshold:
        relations.append(SpatialRelation.BELOW)

    if normalized[0] < -threshold:
        relations.append(SpatialRelation.LEFT_OF)
    elif normalized[0] > threshold:
        relations.append(SpatialRelation.RIGHT_OF)

    if normalized[2] < -threshold:
        relations.append(SpatialRelation.IN_FRONT_OF)
    elif normalized[2] > threshold:
        relations.append(SpatialRelation.BEHIND)

    return relations


def check_containment(inner: BoundingBox3D, outer: BoundingBox3D) -> bool:
    """Check if one bounding box is fully contained within another.

    Args:
        inner: Potentially contained box.
        outer: Potentially containing box.

    Returns:
        True if inner is fully inside outer.
    """
    inner_min = inner.center - inner.size / 2
    inner_max = inner.center + inner.size / 2
    outer_min = outer.center - outer.size / 2
    outer_max = outer.center + outer.size / 2

    return bool(
        (inner_min >= outer_min).all().item() and (inner_max <= outer_max).all().item()
    )


def compute_distance(a: BoundingBox3D, b: BoundingBox3D) -> float:
    """Compute Euclidean distance between two bounding box centers.

    Args:
        a: First bounding box.
        b: Second bounding box.

    Returns:
        Distance as a float.
    """
    return (a.center - b.center).norm().item()


def check_support(
    supported: BoundingBox3D, supporter: BoundingBox3D, gap_threshold: float = 0.1
) -> bool:
    """Check if one object supports another (is directly below with contact).

    An object A supports B if B is above A and the vertical gap between
    A's top face and B's bottom face is within the threshold.

    Args:
        supported: The object being supported (on top).
        supporter: The supporting object (on bottom).
        gap_threshold: Maximum vertical gap to count as support.

    Returns:
        True if supporter supports the supported object.
    """
    supporter_top = supporter.center[1] + supporter.size[1] / 2
    supported_bottom = supported.center[1] - supported.size[1] / 2
    gap = (supported_bottom - supporter_top).item()

    # Must be above and close
    if gap < -gap_threshold or gap > gap_threshold:
        return False

    # Check horizontal overlap (XZ plane)
    for axis in [0, 2]:
        a_min = supporter.center[axis] - supporter.size[axis] / 2
        a_max = supporter.center[axis] + supporter.size[axis] / 2
        b_min = supported.center[axis] - supported.size[axis] / 2
        b_max = supported.center[axis] + supported.size[axis] / 2
        overlap = min(a_max, b_max) - max(a_min, b_min)
        if overlap.item() <= 0:
            return False

    return True


class SpatialReasoner:
    """Reasons about spatial relationships in a 3D scene.

    Maintains a set of scene objects and can answer queries about
    their spatial relationships.

    Args:
        proximity_threshold: Distance below which objects are "near".
    """

    def __init__(self, proximity_threshold: float = 2.0) -> None:
        self.objects: dict[str, SceneObject] = {}
        self.proximity_threshold = proximity_threshold

    def add_object(self, obj: SceneObject) -> None:
        """Add an object to the scene.

        Args:
            obj: Scene object to add.
        """
        self.objects[obj.name] = obj

    def query_relations(self, subject_name: str, object_name: str) -> list[SpatialQuery]:
        """Query all spatial relations between two objects.

        Args:
            subject_name: Name of the subject object.
            object_name: Name of the reference object.

        Returns:
            List of spatial query results.
        """
        if subject_name not in self.objects or object_name not in self.objects:
            return []

        subj = self.objects[subject_name]
        ref = self.objects[object_name]
        dist = compute_distance(subj.bbox, ref.bbox)

        results = []

        # Directional relations
        for rel in compute_relative_position(subj.bbox, ref.bbox):
            results.append(SpatialQuery(subject_name, rel, object_name, 0.9, dist))

        # Containment
        if check_containment(subj.bbox, ref.bbox):
            results.append(
                SpatialQuery(subject_name, SpatialRelation.INSIDE, object_name, 0.95, dist)
            )
        if check_containment(ref.bbox, subj.bbox):
            results.append(
                SpatialQuery(subject_name, SpatialRelation.CONTAINS, object_name, 0.95, dist)
            )

        # Support
        if check_support(subj.bbox, ref.bbox):
            results.append(
                SpatialQuery(object_name, SpatialRelation.SUPPORTS, subject_name, 0.85, dist)
            )

        # Proximity
        if dist < self.proximity_threshold:
            results.append(
                SpatialQuery(subject_name, SpatialRelation.NEAR, object_name, 0.8, dist)
            )
        else:
            results.append(
                SpatialQuery(subject_name, SpatialRelation.FAR, object_name, 0.8, dist)
            )

        return results

    def describe_scene(self) -> list[str]:
        """Generate natural language descriptions of all pairwise relations.

        Returns:
            List of relation description strings.
        """
        descriptions = []
        names = list(self.objects.keys())
        for i, name_a in enumerate(names):
            for name_b in names[i + 1 :]:
                relations = self.query_relations(name_a, name_b)
                for r in relations:
                    desc = f"{r.subject} is {r.relation.name.lower().replace('_', ' ')} {r.object_name}"
                    desc += f" (distance: {r.distance:.2f}, confidence: {r.confidence:.2f})"
                    descriptions.append(desc)
        return descriptions


if __name__ == "__main__":
    reasoner = SpatialReasoner(proximity_threshold=3.0)
    make_box = lambda c, s: BoundingBox3D(
        center=torch.tensor(c), size=torch.tensor(s), rotation=torch.eye(3)
    )
    reasoner.add_object(SceneObject("table", make_box([0., .5, 0.], [2., 1., 1.]), "furniture"))
    reasoner.add_object(SceneObject("cup", make_box([.3, 1.15, 0.], [.1, .15, .1]), "object"))
    reasoner.add_object(SceneObject("lamp", make_box([3., 1.5, 0.], [.3, .8, .3]), "furniture"))

    print("Spatial Reasoning Demo\n" + "=" * 50)
    for r in reasoner.query_relations("cup", "table"):
        print(f"  {r.subject} {r.relation.name} {r.object_name} (d={r.distance:.2f})")
    print("\nFull scene:")
    for desc in reasoner.describe_scene():
        print(f"  {desc}")
