import numpy as np
import casadi as ca

class Plant_class():

    def __init__(self, J, Q):
        self.J = J
        self.Q = Q

    def plant_dynamics(self, x, u):
        x_dot = self.J @ self.Q @ x + u
        y_plant = self.Q @ x
        return x_dot, y_plant

    # def plant_port_hamiltonian(self, phi_pph, q_charge_pph, yc_pph):
    #     x_dot = self.J @ self.Q @ np.array([phi_pph, q_charge_pph]) + yc_pph
    #     y_plant_pph = self.Q @ np.array([phi_pph, q_charge_pph])
    #     return x_dot, y_plant_pph




