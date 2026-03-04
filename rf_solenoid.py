import numpy as np
import matplotlib.pyplot as plt
from scipy.special import ellipk, ellipe

MU0 = 4.0e-7 * np.pi  # T*m/A


def _loop_B_cylindrical(rho_m: float, z_m: float, R_m: float, I_A: float):
    """
    Internal helper: field of a circular current loop in cylindrical coords (rho,z),
    returns (Brho, Bz). Uses standard complete-elliptic-integral form.

    This is intentionally not exposed as a user-facing "model".
    """
    rho = float(rho_m)
    z = float(z_m)
    R = float(R_m)
    I = float(I_A)

    if rho == 0.0:
        Bz = MU0 * I * R * R / (2.0 * (R * R + z * z) ** 1.5)
        return 0.0, Bz

    a2 = (R + rho) ** 2 + z ** 2
    b2 = (R - rho) ** 2 + z ** 2

    k2 = 4.0 * R * rho / a2
    k2 = min(max(k2, 0.0), 1.0)

    K = ellipk(k2)
    E = ellipe(k2)

    a = np.sqrt(a2)
    b2_inv = 1.0 / b2

    pref = MU0 * I / (2.0 * np.pi * a)

    Brho = pref * (z / rho) * (-K + (R * R + rho * rho + z * z) * b2_inv * E)
    Bz = pref * (K + (R * R - rho * rho - z * z) * b2_inv * E)

    return Brho, Bz


def _loop_field_xyz(x_m: float, y_m: float, z_m: float, R_m: float, I_A: float, center_m, axis: str):
    """
    Internal helper: 3D field of a loop whose symmetry axis is along `axis` ('x','y','z').
    """
    cx, cy, cz = center_m
    x = float(x_m - cx)
    y = float(y_m - cy)
    z = float(z_m - cz)

    axis = (axis or "z").lower()

    if axis == "z":
        rho = np.sqrt(x * x + y * y)
        Brho, Bz = _loop_B_cylindrical(rho, z, R_m, I_A)
        if rho == 0.0:
            return np.array([0.0, 0.0, Bz], dtype=float)
        return np.array([Brho * (x / rho), Brho * (y / rho), Bz], dtype=float)

    if axis == "y":
        rho = np.sqrt(x * x + z * z)
        Brho, By = _loop_B_cylindrical(rho, y, R_m, I_A)
        if rho == 0.0:
            return np.array([0.0, By, 0.0], dtype=float)
        return np.array([Brho * (x / rho), By, Brho * (z / rho)], dtype=float)

    if axis == "x":
        rho = np.sqrt(y * y + z * z)
        Brho, Bx = _loop_B_cylindrical(rho, x, R_m, I_A)
        if rho == 0.0:
            return np.array([Bx, 0.0, 0.0], dtype=float)
        return np.array([Bx, Brho * (y / rho), Brho * (z / rho)], dtype=float)

    raise ValueError(f"axis must be 'x', 'y', or 'z' (got {axis!r})")


def solenoid_field_xyz(
    x_m: float,
    y_m: float,
    z_m: float,
    R_m: float,
    L_m: float,
    N_turns: int,
    I_A: float,
    center_m=(0.0, 0.0, 0.0),
    axis: str = "z",
    n_slices: int = 200,
):
    """
    Finite solenoid modeled as N_turns distributed uniformly along length L_m,
    approximated by n_slices loop-slices.

    Returns B(x,y,z) in Tesla.
    """
    N_turns = int(N_turns)
    n_slices = int(max(1, n_slices))
    axis = (axis or "z").lower()

    turns_per_slice = N_turns / float(n_slices)
    s_vals = np.linspace(-0.5 * L_m, 0.5 * L_m, n_slices)

    B = np.zeros(3, dtype=float)

    cx, cy, cz = center_m
    for s in s_vals:
        if axis == "z":
            c = (cx, cy, cz + s)
        elif axis == "y":
            c = (cx, cy + s, cz)
        elif axis == "x":
            c = (cx + s, cy, cz)
        else:
            raise ValueError(f"axis must be 'x', 'y', or 'z' (got {axis!r})")

        B += _loop_field_xyz(x_m, y_m, z_m, R_m, I_A * turns_per_slice, center_m=c, axis=axis)

    return B


def solenoid_current_for_center_field(
    B_center_T: float,
    R_m: float,
    L_m: float,
    N_turns: int,
    axis: str = "z",
    n_slices: int = 400,
):
    """
    Scale I_A so that the solenoid field at its geometric center equals B_center_T
    along the solenoid axis.
    """
    B_target = float(B_center_T)
    if B_target == 0.0:
        return 0.0

    B1 = solenoid_field_xyz(
        0.0, 0.0, 0.0,
        R_m=float(R_m), L_m=float(L_m), N_turns=int(N_turns), I_A=1.0,
        center_m=(0.0, 0.0, 0.0),
        axis=axis, n_slices=int(max(1, n_slices))
    )

    axis = (axis or "z").lower()
    if axis == "z":
        comp = B1[2]
    elif axis == "y":
        comp = B1[1]
    else:
        comp = B1[0]

    if comp == 0.0:
        raise RuntimeError("Center field per amp evaluated to zero; check geometry inputs.")

    return B_target / comp


def make_rf_B_solenoid_fn(rf_params):
    """
    Build a function rf_B(r_cm, t_s) that returns the RF field contribution (Tesla)
    from a finite solenoid that is ALWAYS ON (no z-gating).

    Expected rf_params (cm, Tesla, rad/s):
      start [cm]         : physical coil start along +z
      end [cm]           : physical coil end along +z  (OR length [cm] if end not given)
      length [cm]        : if end not supplied, end = start+length
      amplitude [T]      : target on-axis center field magnitude (B_center)
      omega [rad/s]      : RF angular frequency
      polarization       : 'linear' (supported); 'circular' may be added later with a second coil
      coil_radius_cm
      coil_turns
      coil_axis          : 'x','y','z' (default 'z')
      coil_center_xy_cm  : (x0,y0) default (0,0). z-center inferred from start/end unless overridden
      coil_center_xyz_cm : (x0,y0,z0) optional full override
      coil_slices        : number of loop slices for solenoid approximation (default 250)
      rf_eps_T           : if |Benv| < eps, skip RF contribution (default 0)
    """
    start = float(rf_params.get("start", 0.0))
    end = rf_params.get("end", None)
    if end is None:
        length = float(rf_params.get("length", 0.0))
        end = start + length
    else:
        end = float(end)

    B_center_T = float(rf_params.get("amplitude", 0.0))
    omega = float(rf_params.get("omega", 0.0))
    pol = (rf_params.get("polarization", "linear") or "linear").lower()

    R_cm = float(rf_params.get("coil_radius_cm", 0.0))
    N_turns = int(rf_params.get("coil_turns", 1))
    axis = (rf_params.get("coil_axis", "z") or "z").lower()
    n_slices = int(rf_params.get("coil_slices", 250))
    rf_eps_T = float(rf_params.get("rf_eps_T", 0.0))

    if R_cm <= 0.0:
        raise ValueError("coil_radius_cm must be > 0 for solenoid RF model.")
    if N_turns <= 0:
        raise ValueError("coil_turns must be >= 1 for solenoid RF model.")

    L_cm = float(end - start)
    z_center_cm = 0.5 * (start + end)

    # Center defaults: x,y from coil_center_xy_cm, z inferred from start/end.
    if "coil_center_xyz_cm" in rf_params and rf_params["coil_center_xyz_cm"] is not None:
        cx_cm, cy_cm, cz_cm = rf_params["coil_center_xyz_cm"]
        cx_cm, cy_cm, cz_cm = float(cx_cm), float(cy_cm), float(cz_cm)
    else:
        xy = rf_params.get("coil_center_xy_cm", (0.0, 0.0))
        cx_cm, cy_cm = float(xy[0]), float(xy[1])
        cz_cm = z_center_cm

    R_m = R_cm * 1e-2
    L_m = L_cm * 1e-2
    center_m = (cx_cm * 1e-2, cy_cm * 1e-2, cz_cm * 1e-2)

    # Scale current so that the on-axis field at the solenoid center equals B_center_T.
    I_A = solenoid_current_for_center_field(
        B_center_T=B_center_T,
        R_m=R_m,
        L_m=L_m,
        N_turns=N_turns,
        axis=axis,
        n_slices=max(300, n_slices),
    )

    def rf_B(r_cm, t_s):
        """
        Return RF field contribution at position r_cm (cm) and time t_s (s).
        Always-on drive: no z gating; negligible effect far away comes from B(r).
        """
        if (B_center_T == 0.0) or (omega == 0.0):
            return np.zeros(3, dtype=float)

        x_m = float(r_cm[0]) * 1e-2
        y_m = float(r_cm[1]) * 1e-2
        z_m = float(r_cm[2]) * 1e-2

        Benv = solenoid_field_xyz(
            x_m, y_m, z_m,
            R_m=R_m, L_m=L_m, N_turns=N_turns, I_A=I_A,
            center_m=center_m, axis=axis, n_slices=n_slices
        )

        if rf_eps_T > 0.0 and np.linalg.norm(Benv) < rf_eps_T:
            return np.zeros(3, dtype=float)

        if pol != "linear":
            raise ValueError("Only polarization='linear' is supported for the solenoid RF model.")

        return Benv * np.cos(omega * t_s)

    # attach some metadata (handy for debugging/plotting)
    rf_B.meta = {
        "start_cm": start,
        "end_cm": end,
        "L_cm": L_cm,
        "z_center_cm": z_center_cm,
        "R_cm": R_cm,
        "N_turns": N_turns,
        "axis": axis,
        "I_A": I_A,
        "B_center_T": B_center_T,
        "omega": omega,
        "center_cm": (cx_cm, cy_cm, cz_cm),
        "n_slices": n_slices,
    }

    return rf_B


def plot_solenoid_fieldlines_xz(
    coil_radius_cm: float,
    coil_start_cm: float,
    coil_end_cm: float,
    coil_turns: int,
    B_center_T: float,
    coil_center_xy_cm=(0.0, 0.0),
    coil_axis: str = "z",
    coil_slices: int = 300,
    y_cm: float = 0.0,
    xlim_cm=None,
    zlim_cm=None,
    grid_nx: int = 60,
    grid_nz: int = 140,
    density: float = 1.2,
    log_floor_T: float = 1e-30,
):
    """
    Field-line diagnostic plot in the x–z plane at fixed y=y_cm.

    Draws:
      - streamlines using (Bx, Bz)
      - a background magnitude map (log10|B|)
      - dashed rectangle showing the physical coil extent: x=±R and z=[start,end]
    """
    R_cm = float(coil_radius_cm)
    z0 = float(coil_start_cm)
    z1 = float(coil_end_cm)
    N = int(coil_turns)
    axis = (coil_axis or "z").lower()
    n_slices = int(coil_slices)

    L_cm = z1 - z0
    z_center_cm = 0.5 * (z0 + z1)

    cx_cm, cy_cm = float(coil_center_xy_cm[0]), float(coil_center_xy_cm[1])
    cz_cm = z_center_cm

    R_m = R_cm * 1e-2
    L_m = L_cm * 1e-2
    center_m = (cx_cm * 1e-2, cy_cm * 1e-2, cz_cm * 1e-2)

    I_A = solenoid_current_for_center_field(
        B_center_T=float(B_center_T),
        R_m=R_m,
        L_m=L_m,
        N_turns=N,
        axis=axis,
        n_slices=max(300, n_slices),
    )

    if xlim_cm is None:
        xlim_cm = (-2.0 * R_cm, 2.0 * R_cm)
    if zlim_cm is None:
        zlim_cm = (z0 - 1.0 * L_cm, z1 + 1.0 * L_cm)

    xs = np.linspace(xlim_cm[0], xlim_cm[1], int(grid_nx))
    zs = np.linspace(zlim_cm[0], zlim_cm[1], int(grid_nz))
    X, Z = np.meshgrid(xs, zs, indexing="xy")

    U = np.zeros_like(X, dtype=float)  # Bx
    V = np.zeros_like(Z, dtype=float)  # Bz

    y_m = float(y_cm) * 1e-2

    for i in range(Z.shape[0]):
        for j in range(Z.shape[1]):
            x_m = float(X[i, j]) * 1e-2
            z_m = float(Z[i, j]) * 1e-2
            B = solenoid_field_xyz(
                x_m, y_m, z_m,
                R_m=R_m, L_m=L_m, N_turns=N, I_A=float(I_A),
                center_m=center_m, axis=axis, n_slices=n_slices
            )
            U[i, j] = B[0]
            V[i, j] = B[2]

    speed = np.sqrt(U * U + V * V)

    plt.figure(dpi=170)
    plt.streamplot(X, Z, U, V, density=density, linewidth=1)
    plt.contourf(X, Z, np.log10(speed + log_floor_T), levels=32)
    plt.colorbar(label="log10(|B|) [T]")

    # Coil body outline (in this slice)
    plt.axvline(+R_cm, linestyle="--", linewidth=1)
    plt.axvline(-R_cm, linestyle="--", linewidth=1)
    plt.axhline(z0, linestyle="--", linewidth=1)
    plt.axhline(z1, linestyle="--", linewidth=1)

    plt.xlabel("x [cm]")
    plt.ylabel("z [cm]")
    plt.title("Finite-solenoid field lines (x–z plane)")
    plt.xlim(xlim_cm)
    plt.ylim(zlim_cm)
    plt.tight_layout()
    plt.show()
