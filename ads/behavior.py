"""Geometric utilities for a future behavior module. No emotion model."""
import numpy as np


def aspect_ratio(points):
    """Six ordered eye/mouth contour points: p1..p6, in pixels."""
    p=np.asarray(points,dtype=float)
    if p.shape!=(6,2) or not np.isfinite(p).all(): raise ValueError("Se requieren 6 puntos 2D finitos")
    width=2*np.linalg.norm(p[0]-p[3])
    if width<=1e-8: raise ValueError("Contorno degenerado")
    return float((np.linalg.norm(p[1]-p[5])+np.linalg.norm(p[2]-p[4]))/width)


def angle_degrees(a,b,c):
    """Angle ABC from landmarks, distinct from head orientation or emotion."""
    u=np.asarray(a,dtype=float)-b; v=np.asarray(c,dtype=float)-b
    denom=np.linalg.norm(u)*np.linalg.norm(v)
    if denom<=1e-8: raise ValueError("Puntos coincidentes")
    return float(np.degrees(np.arccos(np.clip(np.dot(u,v)/denom,-1,1))))


def head_orientation(image_points, model_points, camera_matrix, distortion=None):
    """PnP with externally provided matched landmarks and camera calibration.

    Returns rotation matrix/vectors, NOT emotions. The axis convention must be
    documented by the caller before interpreting yaw/pitch/roll.
    """
    import cv2
    pts=np.asarray(image_points,dtype=np.float64)
    model=np.asarray(model_points,dtype=np.float64)
    camera=np.asarray(camera_matrix,dtype=np.float64)
    if pts.ndim!=2 or pts.shape[1]!=2 or model.shape!=(len(pts),3) or len(pts)<6 or camera.shape!=(3,3):
        raise ValueError("Se requieren >=6 correspondencias 3D/2D y matriz intrínseca 3x3")
    if not all(np.isfinite(x).all() for x in [pts,model,camera]): raise ValueError("Datos no finitos")
    ok,rvec,tvec=cv2.solvePnP(model,pts,camera,np.zeros(5) if distortion is None else np.asarray(distortion),flags=cv2.SOLVEPNP_ITERATIVE)
    if not ok: raise RuntimeError("PnP no convergió")
    rotation,_=cv2.Rodrigues(rvec)
    return {"rotation_matrix":rotation,"rvec":rvec,"tvec":tvec}
