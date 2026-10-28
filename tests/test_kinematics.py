"""FK/IK ikpy sur un URDF synthétique 5 DDL de même topologie que le SO-100."""

import numpy as np
import pytest

from sorting.geometry.kinematics import IKError, Kinematics
from sorting.geometry.transforms import make_T, rot_z

URDF = """<?xml version="1.0"?>
<robot name="toy5">
  <link name="Base"/><link name="L1"/><link name="L2"/><link name="L3"/><link name="L4"/>
  <link name="L5"/><link name="Jaw_link"/>
  <joint name="Rotation" type="revolute"><parent link="Base"/><child link="L1"/>
    <origin xyz="0 0 0.05"/><axis xyz="0 0 1"/><limit lower="-3" upper="3" effort="1" velocity="1"/></joint>
  <joint name="Pitch" type="revolute"><parent link="L1"/><child link="L2"/>
    <origin xyz="0 0 0.05"/><axis xyz="0 1 0"/><limit lower="-3" upper="3" effort="1" velocity="1"/></joint>
  <joint name="Elbow" type="revolute"><parent link="L2"/><child link="L3"/>
    <origin xyz="0 0 0.12"/><axis xyz="0 1 0"/><limit lower="-3" upper="3" effort="1" velocity="1"/></joint>
  <joint name="Wrist_Pitch" type="revolute"><parent link="L3"/><child link="L4"/>
    <origin xyz="0.12 0 0"/><axis xyz="0 1 0"/><limit lower="-3" upper="3" effort="1" velocity="1"/></joint>
  <joint name="Wrist_Roll" type="revolute"><parent link="L4"/><child link="L5"/>
    <origin xyz="0.03 0 0"/><axis xyz="1 0 0"/><limit lower="-3" upper="3" effort="1" velocity="1"/></joint>
  <joint name="Jaw" type="revolute"><parent link="L5"/><child link="Jaw_link"/>
    <origin xyz="0.02 0 0"/><axis xyz="0 0 1"/><limit lower="-1" upper="1" effort="1" velocity="1"/></joint>
</robot>
"""


@pytest.fixture
def kin(tmp_path):
    path = tmp_path / "toy.urdf"
    path.write_text(URDF)
    # approche selon +X du dernier lien (axe du roulis), TCP 5 cm plus loin
    return Kinematics(path, base_link="Base", offsets_deg={"elbow_flex": 10.0}, signs={"shoulder_lift": -1},
                      tcp_offset=[0.05, 0, 0], approach_axis="X")


def test_fk_zero_pose(kin):
    T = kin.fk([0, 0, 10.0, 0, 0])  # offset elbow -> zéro URDF
    np.testing.assert_allclose(T[:3, 3], [0.12 + 0.03 + 0.05, 0, 0.05 + 0.05 + 0.12], atol=1e-9)


def test_ik_roundtrip_vertical(kin):
    T_target = make_T(rot_z(25) @ np.diag([1.0, 1.0, 1.0]), [0.15, 0.05, 0.05])
    q = kin.ik(T_target, q_init=[0, -30, 40, 60, 0])
    T = kin.fk(q)
    np.testing.assert_allclose(T[:3, 3], T_target[:3, 3], atol=5e-3)
    np.testing.assert_allclose(T[:3, 0], [0, 0, -1], atol=5e-2)  # approche verticale


def test_ik_unreachable_raises(kin):
    with pytest.raises(IKError):
        kin.ik(make_T(t=[1.0, 0, 0.0]))
