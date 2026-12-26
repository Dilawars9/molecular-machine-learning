"""Rigid nuclear configurations for the Part B calculations. Lengths in Å."""
import numpy as np


def formaldehyde(r, h):
    """Return C, O, H, H positions. The oriented hydrogen plane is z=0."""
    if r <= abs(h):
        raise ValueError("Choose a positive C–O length larger than |h|")
    a = np.deg2rad(58.)
    x, y = -1.10*np.cos(a), 1.10*np.sin(a)
    return np.array([[0., 0., 0.], [np.sqrt(r*r-h*h), 0., h],
                     [x, y, 0.], [x, -y, 0.]])


def ethanol(phi):
    """C1, C2, O, H(O), two H(C2), three H(C1). C1–C2–O–H in degrees."""
    t = np.arccos(-1/3)
    c1 = 1.52*np.array([np.cos(t), np.sin(t), 0.])
    c2, o = np.zeros(3), np.array([1.43, 0., 0.])
    theta, p = np.deg2rad([108.5, phi])
    oh = o + .96*np.array([-np.cos(theta), np.sin(theta)*np.cos(p),
                           np.sin(theta)*np.sin(p)])
    # Three tetrahedral directions around the outgoing bond axis.
    def hydrogen(center, axis, transverse, angle):
        a = np.deg2rad(angle)
        v = transverse*np.cos(a) + np.cross(axis, transverse)*np.sin(a)
        return center + 1.09*(np.cos(t)*axis + np.sin(t)*v)
    ch2 = [hydrogen(c2, o/1.43, np.array([0., 1., 0.]), a) for a in (120,240)]
    axis = -c1/1.52
    normal = o - (o @ axis)*axis
    normal /= np.linalg.norm(normal)
    ch3 = [hydrogen(c1, axis, normal, a) for a in (60,180,300)]
    return np.array([c1,c2,o,oh,*ch2,*ch3])


def torsion(points):
    """Return the signed dihedral in degrees using the central bond as axis."""
    a,b,c,d = np.asarray(points, float)
    axis = c-b
    if np.linalg.norm(axis) < 1e-12:
        raise ValueError("Zero-length central bond")
    axis /= np.linalg.norm(axis)
    v = (a-b) - ((a-b) @ axis)*axis
    w = (d-c) - ((d-c) @ axis)*axis
    if min(np.linalg.norm(v),np.linalg.norm(w)) < 1e-12:
        raise ValueError("Undefined dihedral for a collinear triple")
    return np.degrees(np.arctan2(np.cross(axis,v) @ w, v @ w))
