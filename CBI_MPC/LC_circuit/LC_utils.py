# --- 4. RK4 Integrator ---
def rk4_step(x, u, dt, dynamics_func):
    # Calculate the four RK4 slopes (k1, k2, k3, k4)
    k1,_ = dynamics_func(x, u)
    k2,_ = dynamics_func(x + 0.5 * dt * k1, u)
    k3,_ = dynamics_func(x + 0.5 * dt * k2, u)
    k4,_ = dynamics_func(x + dt * k3, u)
    # Compute the next state by taking a weighted average of the slopes
    x_next = x + (dt / 6.0) * (k1 + 2*k2 + 2*k3 + k4)
    return x_next


