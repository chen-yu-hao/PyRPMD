"""Unit tests for CV.native_descriptor, semantic_signature, Bias.native_descriptor, and cv.lowering."""

from __future__ import annotations

from unittest.mock import patch

import numpy as np
import pytest

from pyrpmd.core.errors import NotNative
from pyrpmd.core.system import System
from pyrpmd.cv.advanced_cv import CoordinationNumber, Dihedral, RMSD
from pyrpmd.cv.bias import MetadynamicsBias, WallBias
from pyrpmd.cv.cv import Angle, BondDifference, COMDistance, CVResult, CVStack, Cartesian, CollectiveVariable, Distance, PythonCV
from pyrpmd.cv.cv_periodic import FractionalCoordinate, PeriodicAngle
from pyrpmd.cv.lowering import bias_descriptors, cv_descriptor, cv_descriptors


def test_builtin_cv_native_descriptors_and_lowering():
    d = Distance((0, 1))
    a = Angle((0, 1, 2))
    dih = Dihedral((0, 1, 2, 3))
    bd = BondDifference(atoms=(0, 1, 2))
    cart = Cartesian(0, axis=1)
    stack = CVStack([d, a])

    com = COMDistance([[0], [1, 2]], np.array([1837.0, 1837.0, 1837.0, 1837.0]))
    for cv_obj in (d, a, dih, bd, com, cart):
        desc = cv_obj.native_descriptor(4)
        assert isinstance(desc, dict)
        assert cv_descriptor(cv_obj, 4) == desc

    stack_descs = cv_descriptors(stack, 4)
    assert len(stack_descs) == 2
    assert len({d.semantic_signature(), a.semantic_signature(), dih.semantic_signature(), cart.semantic_signature()}) == 4


def test_periodic_cv_descriptors_and_non_native_rejection():
    cell = np.eye(3) * 10.0
    pbc = np.array([True, True, True])
    fc = FractionalCoordinate(0, 0, cell=cell, pbc=pbc, masses=np.array([1837.0, 1837.0]))
    pa = PeriodicAngle((0, 1, 2), cell=cell, pbc=pbc)
    assert fc.native_descriptor(2)["kind"] == "linear"
    assert pa.native_descriptor(3)["atoms"] == [0, 1, 2]

    sys2 = System(("H", "H"), np.array([1837.0, 1837.0]), np.zeros((2, 3)))
    with patch("pyrpmd.potentials.python.import_object", return_value=lambda **kw: (lambda q: CVResult(np.zeros(len(q)), np.zeros_like(q)))):
        py_cv = PythonCV("mod:fn", {}, sys2)
    with pytest.raises(NotNative):
        py_cv.native_descriptor(2)

    rmsd = RMSD(np.zeros((2, 3)), align="optimal")
    with pytest.raises(NotNative):
        rmsd.native_descriptor(2)

    cn = CoordinationNumber([0], [1], r0=2.5, exponent=6)
    with pytest.raises(NotNative):
        cn.native_descriptor(2)

    class CustomDistance(Distance):
        def value(self, q):
            return super().value(q) + 1.0

    with pytest.raises(NotNative, match="CustomDistance"):
        CustomDistance((0, 1)).native_descriptor(2)

    class FakeBase(CollectiveVariable):
        def value(self, q):
            return np.zeros(len(q))

        def gradient(self, q):
            return np.zeros_like(q)

    with pytest.raises(NotNative):
        FakeBase().native_descriptor(2)


def test_bias_native_descriptor_snapshot_and_lowering():
    d = Distance((0, 1))
    wall = WallBias(d, kappa=10.0, lower=1.5, upper=3.0)
    snapshot = wall.native_descriptor()
    assert isinstance(snapshot, dict)
    assert snapshot["kind"] == "wall"

    masses = np.array([1837.0, 1837.0])
    lowered = wall.native_descriptor(2, masses, 1000.0)
    assert isinstance(lowered, list) and len(lowered) == 1
    assert lowered[0]["kind"] == "wall"
    assert lowered == bias_descriptors(wall, 2, masses, 1000.0)

    mtd = MetadynamicsBias(d, sigma=0.1, height=0.01, beta=1000.0, bias_factor=5.0)
    mtd_lowered = mtd.native_descriptor(2, masses, 1000.0)
    assert isinstance(mtd_lowered, list) and len(mtd_lowered) == 1
    assert mtd_lowered[0]["kind"] == "hills"


def test_custom_subclass_semantic_signature_does_not_introspect_builtin():
    from pyrpmd.cv.cv import SurfaceHeight
    from pyrpmd.cv.cv_periodic import LinearProjection

    class CustomProj(LinearProjection):
        def _affine_gradient(self):
            raise AssertionError("must not introspect custom projection")

    class CustomSurf(SurfaceHeight):
        def _affine_gradient(self):
            raise AssertionError("must not introspect custom surface projection")

    p1 = CustomProj(0, [1, 0, 0], [1.0])
    p2 = CustomProj(0, [0, 1, 0], [1.0])
    assert p1.semantic_signature() == p2.semantic_signature()

    s1 = CustomSurf([0], [1.0], normal=(0, 0, 1))
    s2 = CustomSurf([0], [1.0], normal=(1, 0, 0))
    assert s1.semantic_signature() == s2.semantic_signature()
