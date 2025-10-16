# import numpy as np
import matplotlib.pyplot as plt
from scipy.linalg import block_diag
from cvxpy import Variable, Parameter, Problem, Minimize, quad_form, OSQP
from scipy import sparse
import autograd.numpy as np
from autograd import grad, jacobian
import casadi as ca
# from autograd import 


from LC_CBI_MPC_controller import *
from LC_CBI_MPC_plant import *
from utils import *

#####################    simulation params and initialzation  ##########################
param_L = 1
param_C = 1
J = np.array([[0, -1],[1, 0]])
Q = np.array([[1/param_L, 0],[0, 1/param_C]])
dt = 0.05  # time step (s). # forward euler step
t_max = 100.0  # maximum simulation time (s)
N = 10

t = np.arange(0, t_max, dt)
# Initialize arrays for displacement and momentum
phi = np.zeros_like(t)
q_charge = np.zeros_like(t)

# Set initial conditions
phi[0] = 0.1
q_charge[0] = 0.2

# M = Q.copy()

A_d= np.linalg.inv(2*np.eye(2) - dt*J@Q) @ (2*np.eye(2) + dt* J@Q)
B_d = np.linalg.inv(2*np.eye(2) - dt*J@Q) @ (2*dt*np.eye(2))

[nx, _] = B_d.shape

# Objective function
# Qz = 1*np.identity(N*4)


Qx = 0.2*np.identity(N*nx)
Qu = 0.1*np.identity(N*nx)

Qz = block_diag(Qu, Qx)


tau_multiplier = 1        


##########################################################################  Plant ####################################################################################

plant = Plant_class(J, Q)
controller = CBI_MPC_Controller_class(N, Q.copy(), (nx+ nx)*N)


##################################################################  Controller ####################################################################################
tau_z = tau_multiplier * np.identity(N*4)
tau_lamb = tau_multiplier * np.identity(N*2)
tau_mu = tau_multiplier * np.identity(N*8)

yc = np.zeros(2)

z_cph = np.zeros(((nx+ nx)*N, len(t)))  
mu = np.zeros(((nx+nx)*N*2, len(t)))
lamb = np.zeros(((nx)*N, len(t)))

rz = tau_z @ z_cph
r_mu = tau_mu @ mu
r_lamb = tau_lamb @ lamb




A_z, B_z = controller.construct_Az_Bz(A_d, B_d, N)

E_z = controller.construct_E(nx, nx, N)

grad_g_z_cas, g_z_cas , grad_f_z_cas, f_z_cas = controller.objective_fn_cas((nx+ nx)*N)  # these are casadi functions 

G_Z, H_Z = controller.get_Gz_Hz_matrices(nx,N)




H_c_fn, grad_H_rz_fn, grad_H_rlamb_fn, grad_H_rmu_fn = controller.controller_hamiltonian(rz[:,0], r_lamb[:,0], r_mu[:,0], tau_z, tau_mu, tau_lamb)

yc_list = []

y_plant = Q @ np.array([phi[0], q_charge[0]])

for i in range(1, len(t)):
    print(i)

    grad_f_z_val, grad_g_z_val, g_z_val, H_c_fn_val, grad_H_rz_fn_val, grad_H_rlamb_fn_val, grad_H_rmu_fn_val, grad_Hc_cph, G_z_lambda_val = controller.get_values(grad_f_z_cas, grad_g_z_cas, g_z_cas, H_c_fn, grad_H_rz_fn, grad_H_rlamb_fn, grad_H_rmu_fn, z_cph[:, i-1], Qz, G_Z, H_Z, rz[:, i-1], r_lamb[:, i-1], r_mu[:, i-1], tau_z, tau_mu, tau_lamb, lamb[:, i-1])

    drz_dt, drlamb_dt, drmu_dt, yc  = controller.controller_port_hamiltonian(grad_H_rlamb_fn_val, grad_f_z_val, grad_g_z_val, mu[:,i-1], G_z_lambda_val, y_plant, grad_H_rz_fn_val, g_z_val, grad_Hc_cph)
    

    yc_list.append(yc)


    rz[:,i] = rz[:,i-1] + drz_dt * dt
    r_lamb[:,i] = r_lamb[:,i-1] + drlamb_dt * dt
    r_mu[:,i] = r_mu[:,i-1] + drmu_dt * dt
    
    z_cph[:, i] = np.linalg.solve(tau_z, rz[:, i])
    lamb[:, i] = np.linalg.solve(tau_lamb, r_lamb[:, i])
    mu[:, i] = np.linalg.solve(tau_mu, r_mu[:, i])

    _, y_plant = plant.plant_dynamics(np.array([phi[i-1], q_charge[i-1]]), -0.2*yc)

    phi[i], q_charge[i] = rk4_step(np.array([phi[i-1], q_charge[i-1]]), -0.2*yc, dt, plant.plant_dynamics)




plt.figure()
plt.plot(t, phi, label='Flux (phi)')
plt.plot(t, q_charge, label='Charge (q)')


plt.figure()
plt.plot(rz.T)
plt.figure()
plt.plot(yc_list)
plt.show()


# for i in range(1, len(t)):
#     print(i)
#     x_dot_plant, y_plant = plant.plant_port_hamiltonian(np.array([phi[i-1], q_charge[i-1]]), np.array([0, 0]))

#     x_next = rk4_step(np.array([phi[i-1], q_charge[i-1]]), np.array([0,0]), dt, plant.plant_port_hamiltonian)

#     phi[i] = x_next[0]
#     q_charge[i] = x_next[1]