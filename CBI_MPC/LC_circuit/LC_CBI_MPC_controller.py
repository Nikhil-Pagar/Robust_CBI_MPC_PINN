import numpy as np
import casadi as ca

class CBI_MPC_Controller_class():
    def __init__(self, N, M, z_shape):
        self.N = N
        self.M = M
        self.z_shape = z_shape



    def construct_Az_Bz(self, A, B, N):
        n, m = B.shape[0], B.shape[1]
        Az = np.zeros((n*N, (m+n)*N))

        I_n = np.eye(n)
        # zero_mn = np.zeros((n, m))
        zero_block = np.zeros(((N - 1) * n, n))
        Bz = np.vstack([A, zero_block])
        
        for i in range(N):
            row_start = i * n
            # Input blocks: place B at [i, i]
            for j in range(i+1):
                col_B = j * m
                if j == i:
                    Az[row_start:row_start+n, col_B:col_B+m] = B
            
            # State blocks: place A and -I
            col_X = m*N + i * n
            Az[row_start:row_start+n, col_X:col_X+n] = -I_n
            if i > 0:
                col_X_prev = m*N + (i - 1) * n
                Az[row_start:row_start+n, col_X_prev:col_X_prev+n] = A

        self.A_z = Az
        self.B_z = Bz
        return self.A_z, self.B_z

    def construct_E(self, m, n, N):
        """
        Constructs E = [I_m, 0] to extract u(0|t) from z(t)
        """
        total_length = (m + n) * N
        E = np.hstack([np.eye(m), np.zeros((m, total_length - m))])
        self.E_z = E
        return self.E_z


    def objective_fn_cas(self, z_shape):
        z = ca.MX.sym("z", z_shape)
        Qz = ca.MX.sym("Qz", z_shape, z_shape)
        f = z.T @ Qz @ z
        grad_f = ca.gradient(f, z)  # symbolic gradient ∇f(z)
        grad_f_fn = ca.Function("grad_f", [z, Qz], [grad_f])
        f_z = ca.Function("objective_fn", [z, Qz], [f])

        # inequality constraints g(z) ≤ 0
        Gz = ca.MX.sym("Gz", z_shape*2, z_shape)
        Hz = ca.MX.sym("Hz", z_shape*2)
        g_z_ineq = Gz@z - Hz
        grad_g_z_ineq_fn= ca.jacobian(g_z_ineq, z)
        grad_g_z_ineq_fn_out = ca.Function("grad_g_z_ineq_fn_out", [z, Gz, Hz], [grad_g_z_ineq_fn])
        g_z_ineq_fn_out = ca.Function("g_z_ineq_fn_out", [z, Gz, Hz], [g_z_ineq])
        return grad_g_z_ineq_fn_out, g_z_ineq_fn_out, grad_f_fn, f_z


    # Step 1: Create a base matrix (e.g., 6x6)
    def get_Gz_Hz_matrices(self, nx, N):
        base_matrix_GZ = np.zeros(((nx+nx)*2*N, (nx+nx)*N))
        base_matrix_HZ = np.zeros(((nx+nx)*2*N))

        # Step 2: Create a block matrix to insert (e.g., 2x2)
        block = np.array([[1, 0],
                        [0, 1],
                        [-1,0],
                        [0, -1]])

        block_H_u = np.array([1, 1,0.7, 0.4]) # upper and lower limits on u

        block_H_x = np.array([1, 1, 1, 1])  # upper and lower limits on x

        row_start, col_start  = 0,0
        for i in range(np.int32(base_matrix_GZ.shape[1]/nx)):
            # breakpoint()
            base_matrix_GZ[row_start:row_start + block.shape[0],
                    col_start:col_start + block.shape[1]] = block

            if i < np.int32(np.int32(base_matrix_GZ.shape[1]/nx)/2):
                base_matrix_HZ[row_start:row_start + block.shape[0]] = block_H_u
            else:
                base_matrix_HZ[row_start:row_start + block.shape[0]] = block_H_x
            
            row_start = block.shape[0]+ row_start
            col_start = block.shape[1] + col_start
        return base_matrix_GZ, base_matrix_HZ





    def controller_hamiltonian(self, r_z, r_lambda, r_mu, tau_z, tau_mu, tau_lamb):   
        rz = ca.MX.sym("rz", r_z.shape[0])
        rlamb = ca.MX.sym("rlamb", r_lambda.shape[0])
        rmu = ca.MX.sym("rmuz", r_mu.shape[0])

        tauz = ca.MX.sym("tauz", tau_z.shape[0], tau_z.shape[1])
        taulamb = ca.MX.sym("taulamb", tau_lamb.shape[0], tau_lamb.shape[1])
        taumu = ca.MX.sym("taumu", tau_mu.shape[0], tau_mu.shape[1])

        H_c = 0.5*(rz.T @ ca.inv(tauz) @ rz + rlamb.T @ ca.inv(taulamb) @ rlamb + rmu.T @ ca.inv(taumu) @ rmu)

        grad_H_rz = ca.gradient(H_c, rz)  # symbolic gradient ∇f(z)
        grad_H_rlamb = ca.gradient(H_c, rlamb)
        grad_H_rmu = ca.gradient(H_c, rmu)

        H_c_fn = ca.Function("H_c_fn", [rz, rlamb, rmu, tauz, taumu, taulamb], [H_c])
        grad_H_rz_fn = ca.Function("grad_H_rz_fn", [rz, rlamb, rmu, tauz, taumu, taulamb], [grad_H_rz])
        grad_H_rlamb_fn = ca.Function("grad_H_rlamb_fn", [rz, rlamb, rmu, tauz, taumu, taulamb], [grad_H_rlamb])
        grad_H_rmu_fn = ca.Function("grad_H_rmu_fn", [rz, rlamb, rmu, tauz, taumu, taulamb], [grad_H_rmu])

        return H_c_fn, grad_H_rz_fn, grad_H_rlamb_fn, grad_H_rmu_fn



    def compute_G_z_lambda(self, z_1, lamb_1):
        # Compute RHS
        lhs = -self.M.T @ self.E_z @ z_1  # shape: (n, 1)
        rhs = lhs - self.B_z.T @ lamb_1  # shape: (n, 1)
        G, _, _, _ = np.linalg.lstsq(z_1.T, rhs.T, rcond=None)
        G = np.zeros(G.shape)
        return G
    
    def get_values(self, grad_f_z_cas, grad_g_z_cas, g_z_cas, H_c_fn, grad_H_rz_fn, grad_H_rlamb_fn, grad_H_rmu_fn, z_cph, Qz, G_Z, H_Z, rz, r_lamb, r_mu, tau_z, tau_mu, tau_lamb, lamb):
        grad_f_z_val = grad_f_z_cas(z_cph, Qz).full().flatten()

        grad_g_z_val = grad_g_z_cas(z_cph, G_Z, H_Z).full() 
        g_z_val = g_z_cas(z_cph, G_Z, H_Z).full().flatten()

        H_c_fn_val = H_c_fn(rz, r_lamb, r_mu, tau_z, tau_mu, tau_lamb).full().flatten()

        grad_H_rz_fn_val = grad_H_rz_fn(rz, r_lamb, r_mu, tau_z, tau_mu, tau_lamb).full().flatten()     
        grad_H_rlamb_fn_val = grad_H_rlamb_fn(rz, r_lamb, r_mu, tau_z, tau_mu, tau_lamb).full().flatten()
        grad_H_rmu_fn_val = grad_H_rmu_fn(rz, r_lamb, r_mu, tau_z, tau_mu, tau_lamb).full().flatten()


        grad_Hc_cph = np.concatenate([grad_H_rz_fn_val, grad_H_rlamb_fn_val, grad_H_rmu_fn_val], axis=0)
        G_z_lambda_val = self.compute_G_z_lambda(z_cph.reshape(-1, 1), lamb.reshape(-1, 1) )

        return grad_f_z_val, grad_g_z_val, g_z_val, H_c_fn_val, grad_H_rz_fn_val, grad_H_rlamb_fn_val, grad_H_rmu_fn_val, grad_Hc_cph, G_z_lambda_val
    

    def controller_port_hamiltonian(self, dH_d_rlamb, grad_f, grad_g_z, mu_cph, G_z_lambda, u_cph, dH_d_rz, g_cph, grad_Hc_cph):  # mu_cph, H_cph, f_cph, g_cph, u_cph, G_z_lambda



        ########################################################
        
        drzdt_cph = -self.A_z.T @ dH_d_rlamb - grad_f - grad_g_z.T @ mu_cph + G_z_lambda@(np.linalg.inv(self.M)) @ u_cph

        drlambdadt_cph = self.A_z @ dH_d_rz + self.B_z@(np.linalg.inv(self.M)) @ u_cph

        if np.where(mu_cph < 0)[0].size > 0:
            print("ERROR: mu has negative values!")

        drmudt_cph = g_cph
        if np.where(mu_cph == 0)[0].size > 0:
            ind = np.where(mu_cph == 0)[0]
            drmudt_cph[ind] = np.maximum(0, g_cph[ind])

        if not np.array_equal(drmudt_cph, g_cph):
            print("drmudt_cph != g_cph")


        y_cph = (np.linalg.inv(self.M)).T @ np.concatenate([G_z_lambda.T, self.B_z.T, np.zeros((2, self.N*8))], axis = 1) @ grad_Hc_cph
        return drzdt_cph, drlambdadt_cph, drmudt_cph, y_cph
    





    # def controller_port_hamiltonian(dH_d_rlamb, grad_f, grad_g_z, mu_cph, G_z_lambda, u_cph, dH_d_rz, g_cph, grad_Hc_cph):  # mu_cph, H_cph, f_cph, g_cph, u_cph, G_z_lambda
    #     # breakpoint()

        
    #     drzdt_cph = -A_z.T @ dH_d_rlamb - grad_f - grad_g_z.T @ mu_cph + G_z_lambda@(np.linalg.inv(M)) @ u_cph

    #     drlambdadt_cph = A_z @ dH_d_rz + B_z@(np.linalg.inv(M)) @ u_cph

    #     if np.where(mu_cph < 0)[0].size > 0:
    #         print("ERROR: mu has negative values!")

    #     drmudt_cph = g_cph
    #     if np.where(mu_cph == 0)[0].size > 0:
    #         ind = np.where(mu_cph == 0)[0]
    #         drmudt_cph[ind] = np.maximum(0, g_cph[ind])

    #     if not np.array_equal(drmudt_cph, g_cph):
    #         print("drmudt_cph != g_cph")


    #     y_cph = (np.linalg.inv(M)).T @ np.concatenate([G_z_lambda.T, B_z.T, np.zeros((2, 80))], axis = 1) @ grad_Hc_cph
    #     return drzdt_cph, drlambdadt_cph, drmudt_cph, y_cph
