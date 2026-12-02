"""Small-angle single-rigid-body MPC, forces are world-frame ground-on-robot."""
import numpy as np
import osqp
from scipy import sparse


def skew(v):
    x, y, z = v
    return np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])


class StandingMPC:
    def __init__(self, mass, horizon=12, dt=0.02, mu=0.5):
        self.mass, self.horizon, self.dt, self.mu = mass, horizon, dt, mu
        self.previous = np.tile([0., 0., mass * 9.81 / 4], 4)
        self.status = "not solved"
        self.failures = 0

    def solve(self, state, target, feet_relative_com, inertia_world):
        # x = [roll,pitch,yaw, COM xyz, angular velocity xyz, COM velocity xyz].
        n, h, dt = 12, self.horizon, self.dt
        a = np.eye(n)
        a[:3, 6:9] = np.eye(3) * dt
        a[3:6, 9:12] = np.eye(3) * dt
        b = np.zeros((n, 12))
        for i, r in enumerate(feet_relative_com):
            angular = np.linalg.solve(inertia_world, skew(r))
            b[6:9, i*3:i*3+3] = dt * angular
            b[:3, i*3:i*3+3] = 0.5 * dt**2 * angular
            b[9:12, i*3:i*3+3] = dt / self.mass * np.eye(3)
            b[3:6, i*3:i*3+3] = 0.5 * dt**2 / self.mass * np.eye(3)
        gravity = np.zeros(n)
        gravity[5], gravity[11] = -0.5 * 9.81 * dt**2, -9.81 * dt
        prediction, offset = np.zeros((n, 12*h)), state.copy()
        rows, offsets = [], []
        for k in range(h):
            prediction = a @ prediction
            prediction[:, k*12:(k+1)*12] += b
            offset = a @ offset + gravity
            rows.append(prediction.copy())
            offsets.append(offset.copy())
        s = np.vstack(rows)
        error = np.concatenate(offsets) - np.tile(target, h)
        weights = np.tile([1600,1600,250,2500,2500,6000,40,40,20,160,160,180], h)
        nominal = np.tile([0., 0., self.mass*9.81/4], 4*h)
        regularization = 0.3
        p = s.T @ (weights[:, None] * s) + regularization*np.eye(12*h)
        q = s.T @ (weights * error) - regularization * nominal
        # Friction pyramid: |fx|,|fy| <= mu*fz and 0 <= fz <= body weight.
        cone = np.array([[1,0,-self.mu],[-1,0,-self.mu],
                         [0,1,-self.mu],[0,-1,-self.mu],[0,0,1.]])
        constraints = sparse.kron(sparse.eye(4*h), sparse.csc_matrix(cone), format="csc")
        lower = np.tile([-np.inf]*4+[0.], 4*h)
        upper = np.tile([0.]*4+[self.mass*9.81], 4*h)
        solver = osqp.OSQP()
        solver.setup(P=sparse.csc_matrix(np.triu(p)), q=q, A=constraints,
                     l=lower, u=upper, verbose=False, eps_abs=1e-4,
                     eps_rel=1e-4, max_iter=3000, polishing=False)
        solver.warm_start(x=np.tile(self.previous, h))
        result = solver.solve(raise_error=False)
        self.status = result.info.status
        if result.info.status_val not in (1, 2) or result.x is None:
            self.failures += 1
            raise RuntimeError(f"MPC solver failed: {self.status}")
        self.previous = result.x[:12].copy()
        return self.previous.reshape(4, 3)
