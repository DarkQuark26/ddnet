import jax
import jax.numpy as jnp
import equinox as eqx
import optax
import optax.schedules as schedules
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from jaxtyping import Array, Float, PyTree, Key
from typing import Callable

# Set JAX to use 64-bit precision for more stable gradients
#jax.config.update("jax_enable_x64", True) # defaults to 32 bit, get around usntable gradients by using learning rate decay
# Added tanh roloff to use FP32
jax.config.update("jax_enable_x64", False)

# --- Physical and Scaling Constants (from paper supplement) ---
# Values for silicon at 300K
# All units are in cm, V, s

# Physical constants
Ut = 0.0259  # Thermal voltage (V)
q = 1.602e-19  # Elementary charge (C)
eps_0 = 8.854e-14  # Vacuum permittivity (F/cm)
eps_r_si = 11.7  # Silicon relative permittivity
eps_si = eps_r_si * eps_0  # Silicon permittivity (F/cm)
ni_si = 1.0e10  # Intrinsic carrier concentration (cm^-3)
mu_n_si = 1417.0  # Electron mobility (cm^2/V/s)
mu_p_si = 470.5  # Hole mobility (cm^2/V/s)
tau_n = 1.0e-6  # Electron lifetime (s)
tau_p = 1.0e-6  # Hole lifetime (s)

# Scaling factors (from Fig 3 and Supplement Table 1)
ell = 1.0e-4  # Characteristic length (1 um = 1e-4 cm)
C_tilde = 1.0e16  # Characteristic doping (max doping in Fig 3b is 1e16 cm^-3)
mu_tilde = mu_n_si  # Characteristic mobility

# Scaled (dimensionless) constants
lambda_D_sq = (eps_si * Ut) / (q * C_tilde)
lambda_sq = lambda_D_sq / (ell**2)
mu_n_hat = mu_n_si / mu_tilde
mu_p_hat = mu_p_si / mu_tilde
ni_hat = ni_si / C_tilde

# Recombination prefactor for R_hat
# R_hat = prefactor_R * (n_hat * p_hat - ni_hat^2) / (tau_p_hat * (n_hat + ni_hat) + tau_n_hat * (p_hat + ni_hat))
# Assuming tau_n_hat = tau_n * mu_tilde * Ut / ell^2, etc.
# A simpler form from Eq 10 is R_hat = [ ell^2 / (tau * mu_tilde * Ut) ] * ...
prefactor_R = (ell**2) / (tau_n * mu_tilde * Ut) # Assuming tau_n = tau_p

# --- DDNet Model ---

def safe_exp(x, max_value=50.0):
    return jnp.exp(jnp.clip(x, -max_value, max_value))

def safe_log(x, eps=1e-12):
    return jnp.log(jnp.maximum(x, eps))

def safe_divide(numerator, denominator, eps=1e-12):
    return numerator / jnp.maximum(denominator, eps)

class DDNet(eqx.Module):
    """The coupled 3-network model (phi-Net, n-Net, p-Net)"""
    phi_net: eqx.nn.MLP
    n_net: eqx.nn.MLP
    p_net: eqx.nn.MLP

    # Store static scaling constants
    C_tilde: float = eqx.field(static=True)
    ni_hat: float = eqx.field(static=True)

    def __init__(self, key: Key):
        # From supplement: 4 layers, 64 neurons
        width_size = 64
        depth = 3 # 3 hidden layers = 4 layers total
        key1, key2, key3 = jax.random.split(key, 3)

        # Input is 2D (x, y), Output is 1D
        self.phi_net = eqx.nn.MLP(2, 1, width_size, depth, activation=jax.nn.tanh, key=key1)
        self.n_net = eqx.nn.MLP(2, 1, width_size, depth, activation=jax.nn.tanh, key=key2)
        self.p_net = eqx.nn.MLP(2, 1, width_size, depth, activation=jax.nn.tanh, key=key3)

        self.C_tilde = C_tilde / C_tilde # This is 1.0, for the scaled output
        self.ni_hat = ni_hat

    def __call__(self, x: Float, y: Float) -> tuple[Float, Float, Float]:
        """
        Input: scaled coordinates x, y (e.g., in [0, 2])
        Output: (phi_hat, n_hat, p_hat)
        """
        xy = jnp.stack([x, y])
        phi_hat = self.phi_net(xy)[0]

        log_n_scaled = self.n_net(xy)[0] * 0.1  # Scale initial outputs
        log_p_scaled = self.p_net(xy)[0] * 0.1

        n_hat = self.C_tilde * safe_exp(-log_n_scaled)
        p_hat = self.C_tilde * safe_exp(-log_p_scaled)

        return phi_hat, n_hat, p_hat

# --- Doping and Recombination Functions ---

@jax.jit
def get_C_hat(x: Float, y: Float) -> Float:
    """
    Get scaled doping C_hat = (Nd - Na) / C_tilde
    This function approximates the profile from Fig. 3b.
    Domain [0, 2] x [0, 2]
    p-region (top-left, Na=1e16): x < 1, y > 1
    n-region (elsewhere, Nd=1e16):
    """
    # Use tanh for smooth transition (width ~ 0.05 um)
    smoothness = 0.05
    # p-region is 1.0, n-region is 0.0
    p_region = (1.0 - jnp.tanh((x - 1.0) / smoothness)) * \
                 (1.0 + jnp.tanh((y - 1.0) / smoothness)) / 4.0

    # n-region is 1.0 - p_region
    n_region = 1.0 - p_region

    # Na_hat = 1.0, Nd_hat = 1.0
    Na_hat = 1.0 * p_region
    Nd_hat = 1.0 * n_region

    return Nd_hat - Na_hat

@jax.jit
def get_R_hat(n_hat: Float, p_hat: Float) -> Float:
    numerator = n_hat * p_hat - ni_hat**2
    denominator = n_hat + p_hat + 2.0 * ni_hat
    return prefactor_R * safe_divide(numerator, denominator)



# --- Collocation Points ---

def create_collocation_points(key: Key, N_int: int, N_bc: int) -> dict:
    """Generate collocation points for interior and boundary"""
    key_int, key_bc_left, key_bc_right, key_bc_bottom, key_bc_top = jax.random.split(key, 5)

    # Domain is [0, 2] * [0, 2]
    xmin, xmax = 0.0, 2.0
    ymin, ymax = 0.0, 2.0

    # Interior points
    interior_points = jax.random.uniform(key_int, (N_int, 2), minval=jnp.array([xmin, ymin]), maxval=jnp.array([xmax, ymax]))

    # Boundary points (N_bc for each of 4 sides)

    # Left (x=0), nx=-1, ny=0 (Neumann)
    bc_left_y = jax.random.uniform(key_bc_left, (N_bc, 1), minval=ymin, maxval=ymax)
    bc_left = jnp.hstack([jnp.full((N_bc, 1), xmin), bc_left_y])
    bc_left_normals = jnp.hstack([jnp.full((N_bc, 1), -1.0), jnp.zeros((N_bc, 1))])

    # Right (x=2), nx=1, ny=0 (Neumann)
    bc_right_y = jax.random.uniform(key_bc_right, (N_bc, 1), minval=ymin, maxval=ymax)
    bc_right = jnp.hstack([jnp.full((N_bc, 1), xmax), bc_right_y])
    bc_right_normals = jnp.hstack([jnp.ones((N_bc, 1)), jnp.zeros((N_bc, 1))])

    # Bottom (y=0), nx=0, ny=-1 (Neumann)
    bc_bottom_x = jax.random.uniform(key_bc_bottom, (N_bc, 1), minval=xmin, maxval=xmax)
    bc_bottom = jnp.hstack([bc_bottom_x, jnp.full((N_bc, 1), ymin)])
    bc_bottom_normals = jnp.hstack([jnp.zeros((N_bc, 1)), jnp.full((N_bc, 1), -1.0)])

    # Top (y=2), Dirichlet contacts
    # p-contact (x in [0, 1]), n-contact (x in [1, 2])
    # Split N_bc points for each contact
    N_bc_p = N_bc // 2
    N_bc_n = N_bc - N_bc_p

    bc_top_p_x = jax.random.uniform(key_bc_top, (N_bc_p, 1), minval=xmin, maxval=1.0)
    bc_top_p = jnp.hstack([bc_top_p_x, jnp.full((N_bc_p, 1), ymax)])

    bc_top_n_x = jax.random.uniform(key_bc_top, (N_bc_n, 1), minval=1.0, maxval=xmax)
    bc_top_n = jnp.hstack([bc_top_n_x, jnp.full((N_bc_n, 1), ymax)])

    # Neumann points (insulating boundaries)
    neumann_points = jnp.vstack([bc_left, bc_right, bc_bottom])
    neumann_normals = jnp.vstack([bc_left_normals, bc_right_normals, bc_bottom_normals])

    return {
        "interior": interior_points,
        "neumann_points": neumann_points,
        "neumann_normals": neumann_normals,
        "dirichlet_p": bc_top_p,
        "dirichlet_n": bc_top_n,
    }

# --- Physics-Informed Loss Function and Operators ---

@eqx.filter_jit
def compute_loss(
    model: DDNet,
    interior_points: Float[Array, "N 2"],
    neumann_points: Float[Array, "M 2"],
    neumann_normals: Float[Array, "M 2"],
    dirichlet_p: Float[Array, "K 2"],
    dirichlet_n: Float[Array, "L 2"],
    Va: Float = 0.0
) -> Float:
    """Computes the total MSE loss"""

    # Gradients for the current model
    grad_phi_fn = jax.grad(lambda x, y: model(x, y)[0], argnums=(0, 1))
    grad_n_fn = jax.grad(lambda x, y: model(x, y)[1], argnums=(0, 1))
    grad_p_fn = jax.grad(lambda x, y: model(x, y)[2], argnums=(0, 1))

    # Current densities
    def get_J_n_hat(x, y):
        phi, n, p = model(x, y)
        grad_phi_val = grad_phi_fn(x, y)
        grad_n_val = grad_n_fn(x, y)
        J_n_x = mu_n_hat * (grad_n_val[0] - n * grad_phi_val[0])
        J_n_y = mu_n_hat * (grad_n_val[1] - n * grad_phi_val[1])
        return J_n_x, J_n_y

    def get_J_p_hat(x, y):
        phi, n, p = model(x, y)
        grad_phi_val = grad_phi_fn(x, y)
        grad_p_val = grad_p_fn(x, y)
        J_p_x = -mu_p_hat * (grad_p_val[0] + p * grad_phi_val[0])
        J_p_y = -mu_p_hat * (grad_p_val[1] + p * grad_phi_val[1])
        return J_p_x, J_p_y

    # Divergence and Laplacian
    def div_J_n_fn(x, y):
        J_n_x_fn = lambda x, y: get_J_n_hat(x, y)[0]
        J_n_y_fn = lambda x, y: get_J_n_hat(x, y)[1]
        d_Jnx_dx = jax.grad(J_n_x_fn, argnums=0)(x, y)
        d_Jny_dy = jax.grad(J_n_y_fn, argnums=1)(x, y)
        return d_Jnx_dx + d_Jny_dy

    def div_J_p_fn(x, y):
        J_p_x_fn = lambda x, y: get_J_p_hat(x, y)[0]
        J_p_y_fn = lambda x, y: get_J_p_hat(x, y)[1]
        d_Jpx_dx = jax.grad(J_p_x_fn, argnums=0)(x, y)
        d_Jpy_dy = jax.grad(J_p_y_fn, argnums=1)(x, y)
        return d_Jpx_dx + d_Jpy_dy

    def laplacian_phi_fn(x, y):
        grad_phi_x_fn = lambda x, y: grad_phi_fn(x, y)[0]
        grad_phi_y_fn = lambda x, y: grad_phi_fn(x, y)[1]
        d2_phi_dx2 = jax.grad(grad_phi_x_fn, argnums=0)(x, y)
        d2_phi_dy2 = jax.grad(grad_phi_y_fn, argnums=1)(x, y)
        return d2_phi_dx2 + d2_phi_dy2

    # Vectorized versions for batch computation
    @eqx.filter_vmap(in_axes=(0, 0))
    def compute_pde_residuals_batch(x, y):
        phi, n, p = model(x, y)
        C_hat = get_C_hat(x, y)
        R_hat = get_R_hat(n, p)

        lap_phi = laplacian_phi_fn(x, y)
        div_J_n = div_J_n_fn(x, y)
        div_J_p = div_J_p_fn(x, y)

        res_poisson = lambda_sq * lap_phi - (n - p - C_hat)
        res_cont_n = div_J_n - R_hat
        res_cont_p = div_J_p + R_hat

        return res_poisson, res_cont_n, res_cont_p

    @eqx.filter_vmap(in_axes=(0, 0, 0, 0))
    def compute_neumann_residuals_batch(x, y, nx, ny):
        grad_phi_val = grad_phi_fn(x, y)
        J_n_x, J_n_y = get_J_n_hat(x, y)
        J_p_x, J_p_y = get_J_p_hat(x, y)

        res_D_norm = grad_phi_val[0] * nx + grad_phi_val[1] * ny
        res_Jn_norm = J_n_x * nx + J_n_y * ny
        res_Jp_norm = J_p_x * nx + J_p_y * ny

        return res_D_norm, res_Jn_norm, res_Jp_norm

    # Non-batched single
    def compute_dirichlet_residuals_single(x, y, Va):
        phi, n, p = model(x, y)
        C_hat = get_C_hat(x, y)

        sqrt_term = jnp.sqrt(C_hat**2 + 4.0 * ni_hat**2)
        n_target = (C_hat + sqrt_term) / 2.0
        p_target = (-C_hat + sqrt_term) / 2.0

        # Use safe_log
        phi_target = safe_log(safe_divide(n_target, ni_hat)) - (Va / Ut)

        res_phi = phi - phi_target
        res_n = n - n_target
        res_p = p - p_target

        return res_phi, res_n, res_p

    # Vectorize Dirichlet residuals
    compute_dirichlet_residuals_batch = eqx.filter_vmap(compute_dirichlet_residuals_single, in_axes=(0, 0, None))

    # Interior PDE Loss
    res_pde = compute_pde_residuals_batch(interior_points[:, 0], interior_points[:, 1])
    loss_poisson = jnp.mean(res_pde[0]**2)
    loss_cont_n = jnp.mean(res_pde[1]**2)
    loss_cont_p = jnp.mean(res_pde[2]**2)
    loss_int = loss_poisson + loss_cont_n + loss_cont_p

    # Boundary Condition Loss
    # Dirichlet Loss
    res_p = compute_dirichlet_residuals_batch(dirichlet_p[:, 0], dirichlet_p[:, 1], 0.0)
    loss_dir_p = jnp.mean(res_p[0]**2) + jnp.mean(res_p[1]**2) + jnp.mean(res_p[2]**2)

    res_n = compute_dirichlet_residuals_batch(dirichlet_n[:, 0], dirichlet_n[:, 1], Va)
    loss_dir_n = jnp.mean(res_n[0]**2) + jnp.mean(res_n[1]**2) + jnp.mean(res_n[2]**2)
    loss_dirichlet = loss_dir_p + loss_dir_n

    # Neumann Loss
    res_neumann = compute_neumann_residuals_batch(
        neumann_points[:, 0],
        neumann_points[:, 1],
        neumann_normals[:, 0],
        neumann_normals[:, 1]
    )
    loss_neumann = jnp.mean(res_neumann[0]**2) + jnp.mean(res_neumann[1]**2) + jnp.mean(res_neumann[2]**2)

    loss_bc = loss_dirichlet + loss_neumann

    # Total loss
    loss_total = loss_int + 1 * loss_bc #10.0 * loss_bc

    return loss_total

# --- Training Step ---


@eqx.filter_jit
def make_step(
    model: DDNet,
    opt_state: optax.OptState,
    optimizer: optax.GradientTransformation,
    interior_points: Float[Array, "N 2"],
    neumann_points: Float[Array, "M 2"],
    neumann_normals: Float[Array, "M 2"],
    dirichlet_p: Float[Array, "K 2"],
    dirichlet_n: Float[Array, "L 2"]
) -> (DDNet, optax.OptState, Float):

    # Compute loss and gradients
    loss_fn = lambda m: compute_loss(m, interior_points, neumann_points, neumann_normals, dirichlet_p, dirichlet_n)
    loss_value, grads = eqx.filter_value_and_grad(loss_fn)(model)

    # Update model
    updates, opt_state = optimizer.update(grads, opt_state, model)
    model = eqx.apply_updates(model, updates)

    return model, opt_state, loss_value

# --- Visualization ---

def plot_doping_and_contacts():
    """Plot the doping density and contact locations with biases"""
    print("Generating doping and contact visualization...")

    # Create grid
    N_grid = 100
    x_coords = jnp.linspace(0.0, 2.0, N_grid)
    y_coords = jnp.linspace(0.0, 2.0, N_grid)
    xx, yy = jnp.meshgrid(x_coords, y_coords)

    # Compute doping density
    get_C_hat_batched = eqx.filter_vmap(eqx.filter_vmap(get_C_hat, in_axes=(0, None)), in_axes=(None, 0))
    doping_density = get_C_hat_batched(x_coords, y_coords) * C_tilde  # Convert to cm^-3

    fig = plt.figure(figsize=(15, 5))

    # Plot 1: Doping density
    ax1 = fig.add_subplot(1, 3, 1)
    im1 = ax1.contourf(xx, yy, doping_density, levels=50, cmap="RdBu_r")
    plt.colorbar(im1, ax=ax1, label='Doping Density (cm$^{-3}$)')
    ax1.set_title("Doping Density Profile")
    ax1.set_xlabel("x (μm)")
    ax1.set_ylabel("y (μm)")
    ax1.set_aspect('equal')

    # Add doping type annotations
    ax1.text(0.5, 1.5, "p-region\n(Na=1e16 cm$^{-3}$)",
             ha='center', va='center', fontsize=10,
             bbox=dict(boxstyle="round,pad=0.3", facecolor="lightblue", alpha=0.7))
    ax1.text(1.5, 0.5, "n-region\n(Nd=1e16 cm$^{-3}$)",
             ha='center', va='center', fontsize=10,
             bbox=dict(boxstyle="round,pad=0.3", facecolor="lightcoral", alpha=0.7))

    # Plot 2: Contact locations
    ax2 = fig.add_subplot(1, 3, 2)

    # Create empty plot for domain
    ax2.set_xlim(0, 2)
    ax2.set_ylim(0, 2)
    ax2.set_aspect('equal')

    # Draw the device boundary
    rect = plt.Rectangle((0, 0), 2, 2, fill=False, edgecolor='black', linewidth=2)
    ax2.add_patch(rect)

    # Mark p-contact (top-left, x in [0,1], y=2)
    p_contact = plt.Rectangle((0, 1.9), 1, 0.1, fill=True, color='blue', alpha=0.7, label='p-contact (0V)')
    ax2.add_patch(p_contact)

    # Mark n-contact (top-right, x in [1,2], y=2)
    n_contact = plt.Rectangle((1, 1.9), 1, 0.1, fill=True, color='red', alpha=0.7, label='n-contact (Va)')
    ax2.add_patch(n_contact)

    # Mark insulating boundaries (Neumann BC)
    boundaries = [
        ((0, 0), (0, 2), 'Left (Neumann)', 'green'),
        ((2, 0), (2, 2), 'Right (Neumann)', 'green'),
        ((0, 0), (2, 0), 'Bottom (Neumann)', 'green')
    ]

    for (start, end, label, color) in boundaries:
        ax2.plot([start[0], end[0]], [start[1], end[1]], color=color, linewidth=3, label=label)

    ax2.set_title("Contact Locations and Boundary Conditions")
    ax2.set_xlabel("x (μm)")
    ax2.set_ylabel("y (μm)")

    # Add bias information
    ax2.text(0.5, 1.95, "p-contact\n0V", ha='center', va='bottom', fontsize=9, color='white', weight='bold')
    ax2.text(1.5, 1.95, "n-contact\nVa", ha='center', va='bottom', fontsize=9, color='white', weight='bold')

    # Use a single legend entry for all Neumann boundaries
    from matplotlib.lines import Line2D
    legend_elements = [
        p_contact,
        n_contact,
        Line2D([0], [0], color='green', lw=3, label='Insulating (Neumann)')
    ]
    ax2.legend(handles=legend_elements, loc='lower center', bbox_to_anchor=(0.5, -0.3))

    # Plot 3: Doping profile along center line
    ax3 = fig.add_subplot(1, 3, 3)
    center_y = 1.0  # Middle of the device
    doping_center = doping_density[N_grid//2, :]  # Get doping along center horizontal line

    ax3.plot(x_coords, doping_center, 'b-', linewidth=2)
    ax3.axvline(x=1.0, color='red', linestyle='--', alpha=0.7, label='p-n junction')
    ax3.set_xlabel("x (μm)")
    ax3.set_ylabel("Doping Density (cm$^{-3}$)")
    ax3.set_title("Doping Profile Along Center (y=1μm)")
    ax3.grid(True, alpha=0.3)
    ax3.legend()

    # Add doping type annotations
    ax3.text(0.3, 0.8e16, "p-type", ha='center', fontsize=10)
    ax3.text(1.7, 0.8e16, "n-type", ha='center', fontsize=10)

    plt.tight_layout()
    plt.savefig("doping_and_contacts.png", dpi=300, bbox_inches='tight')
    print("Saved doping and contact visualization to doping_and_contacts.png")
    plt.show()

def plot_results(model: DDNet):
    """Generate 2D and 3D plots similar to Fig. 3"""
    print("Generating visualization plots...")

    # First plot doping and contacts
    plot_doping_and_contacts()

    # Then plot the main results as before
    batched_model = eqx.filter_vmap(model, in_axes=(0, 0))

    # Rest of the plotting code remains the same...
    # Create grid and evaluate using batched_model
    N_grid = 100
    x_coords = jnp.linspace(0.0, 2.0, N_grid)
    y_coords = jnp.linspace(0.0, 2.0, N_grid)
    xx, yy = jnp.meshgrid(x_coords, y_coords)
    grid_x = xx.ravel()
    grid_y = yy.ravel()

    phi_hat, n_hat, p_hat = batched_model(grid_x, grid_y)

    # Reshape for plotting
    phi_2d = phi_hat.reshape(N_grid, N_grid)
    n_2d = n_hat.reshape(N_grid, N_grid) * C_tilde # Rescale to cm^-3
    p_2d = p_hat.reshape(N_grid, N_grid) * C_tilde # Rescale to cm^-3

    # Rescale phi_hat (phi_hat = phi / Ut)
    phi_2d_volts = phi_2d * Ut

    # Use log scale for carrier concentrations
    n_2d_log = jnp.log10(jnp.clip(n_2d, a_min=1e-10))
    p_2d_log = jnp.log10(jnp.clip(p_2d, a_min=1e-10))

    fig = plt.figure(figsize=(18, 12))
    plt.suptitle("DDNet 2D p-n Junction Forward Simulation (Fig. 3)", fontsize=16)

    # --- Row 1: 2D Contour Plots (like Fig 3 e, h, k) ---

    # phi (potential)
    ax1 = fig.add_subplot(2, 3, 1)
    cp1 = ax1.contourf(xx, yy, phi_2d_volts, levels=50, cmap="viridis")
    fig.colorbar(cp1, ax=ax1)
    ax1.set_title(r"$\hat{\phi}$ (V) - (Fig 3e)")
    ax1.set_xlabel(r"x ($\mu$m)")
    ax1.set_ylabel(r"y ($\mu$m)")
    ax1.set_aspect('equal')

    # p (holes)
    ax2 = fig.add_subplot(2, 3, 2)
    cp2 = ax2.contourf(xx, yy, p_2d_log, levels=50, cmap="viridis")
    fig.colorbar(cp2, ax=ax2)
    ax2.set_title(r"log10($\hat{p}$) ($cm^{-3}$) - (Fig 3h)")
    ax2.set_xlabel(r"x ($\mu$m)")
    ax2.set_ylabel(r"y ($\mu$m)")
    ax2.set_aspect('equal')

    # n (electrons)
    ax3 = fig.add_subplot(2, 3, 3)
    cp3 = ax3.contourf(xx, yy, n_2d_log, levels=50, cmap="viridis")
    fig.colorbar(cp3, ax=ax3)
    ax3.set_title(r"log10($\hat{n}$) ($cm^{-3}$) - (Fig 3k)")
    ax3.set_xlabel(r"x ($\mu$m)")
    ax3.set_ylabel(r"y ($\mu$m)")
    ax3.set_aspect('equal')

    # --- Row 2: 3D Surface Plots (like Fig 3 f, i, l) ---

    # phi (potential)
    ax4 = fig.add_subplot(2, 3, 4, projection='3d')
    ax4.plot_surface(xx, yy, phi_2d_volts, cmap="viridis", rstride=1, cstride=1, antialiased=False)
    ax4.set_title(r"$\hat{\phi}$ (V) - (Fig 3f)")
    ax4.set_xlabel(r"x ($\mu$m)")
    ax4.set_ylabel(r"y ($\mu$m)")

    # p (holes)
    ax5 = fig.add_subplot(2, 3, 5, projection='3d')
    ax5.plot_surface(xx, yy, p_2d_log, cmap="viridis", rstride=1, cstride=1, antialiased=False)
    ax5.set_title(r"log10($\hat{p}$) ($cm^{-3}$) - (Fig 3i)")
    ax5.set_xlabel(r"x ($\mu$m)")
    ax5.set_ylabel(r"y ($\mu$m)")

    # n (electrons)
    ax6 = fig.add_subplot(2, 3, 6, projection='3d')
    ax6.plot_surface(xx, yy, n_2d_log, cmap="viridis", rstride=1, cstride=1, antialiased=False)
    ax6.set_title(r"log10($\hat{n}$) ($cm^{-3}$) - (Fig 3l)")
    ax6.set_xlabel(r"x ($\mu$m)")
    ax6.set_ylabel(r"y ($\mu$m)")

    plt.tight_layout(rect=[0, 0.03, 1, 0.95])
    plt.savefig("ddnet_fig3_results.png")
    print("Saved plots to ddnet_fig3_results.png")
    plt.show()

# --- Main Training ---

def main():
    # Training parameters
    initial_learning_rate = 0.01
    num_epochs = 20000
    N_int = 4096
    N_bc = 256

    print_every = 100

    # Setup
    key = jax.random.PRNGKey(12921454462685410631)
    model_key, points_key, train_key = jax.random.split(key, 3)

    # Initialize Model
    model = DDNet(model_key)

    # Initialize optimizer with piecewise constant schedule
    # 8 reductions by factor of 10, distributed evenly
    num_reductions = 10
    reduction_factor = 0.1  # Factor of 10 reduction

    # Calculate boundary points - distribute evenly across training
    boundaries_and_scales = {}
    for i in range(1, num_reductions + 1):
        boundary_epoch = (i * num_epochs) // (num_reductions + 1)
        boundaries_and_scales[boundary_epoch] = reduction_factor

    # Create the piecewise constant schedule
    lr_schedule = schedules.piecewise_constant_schedule(
        init_value=initial_learning_rate,
        boundaries_and_scales=boundaries_and_scales
    )

    # Use the schedule in the optimizer
    optimizer = optax.adam(lr_schedule)
    opt_state = optimizer.init(eqx.filter(model, eqx.is_array))

    # Generate initial collocation points
    points = create_collocation_points(points_key, N_int, N_bc)

    print("--- Starting DDNet Training (Fig. 3) ---")
    print(f"Device: {jax.devices()[0]}")
    print(f"Total Epochs: {num_epochs}")
    print(f"Interior Points: {N_int}, BC Points: {N_bc * 3 + 2 * (N_bc // 2)}")
    print(f"Initial Learning Rate: {initial_learning_rate}")
    print(f"Number of LR reductions: {num_reductions} (each by factor of 10)")
    print(f"Reduction boundaries: {sorted(boundaries_and_scales.keys())}")

    # Track current learning rate for monitoring
    current_lr = initial_learning_rate

    # Training Loop
    for epoch in range(num_epochs):
        # Re-sample points every 100 epochs (as mentioned in paper)
        if epoch % 100 == 0 and epoch > 0:
            train_key, points_key = jax.random.split(train_key)
            points = create_collocation_points(points_key, N_int, N_bc)

        model, opt_state, loss_value = make_step(
            model, opt_state, optimizer,
            points["interior"],
            points["neumann_points"],
            points["neumann_normals"],
            points["dirichlet_p"],
            points["dirichlet_n"]
        )

        # Check if learning rate changed
        new_lr = lr_schedule(epoch)
        if new_lr != current_lr:
            print(f"Epoch: {epoch:5d}, Learning rate changed from {current_lr:.2e} to {new_lr:.2e}")
            current_lr = new_lr

        if epoch % print_every == 0 or epoch == num_epochs - 1:
            print(f"Epoch: {epoch:5d}, Loss: {loss_value:.6e}, LR: {current_lr:.2e}")

    print("--- Training Complete ---")
    print(f"Final learning rate: {current_lr:.2e}")

    plot_results(model)


if __name__ == "__main__":
    main()