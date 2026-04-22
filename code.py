import streamlit as st
import numpy as np
import matplotlib.pyplot as plt

# ------------------------------
# PAGE CONFIG
# ------------------------------
st.set_page_config(
    page_title="PSO Optimizer",
    page_icon="⚡",
    layout="wide"
)

# ------------------------------
# TITLE
# ------------------------------
st.markdown(
    "<h1 style='text-align: center;'>⚡ Particle Swarm Optimization Visualizer</h1>",
    unsafe_allow_html=True
)

st.markdown("---")

# ------------------------------
# SIDEBAR
# ------------------------------
st.sidebar.header("⚙️ Parameters")

particles = st.sidebar.slider("Number of Particles", 10, 100, 30)
iterations = st.sidebar.slider("Iterations", 10, 200, 100)

w = st.sidebar.slider("Inertia Weight (w)", 0.1, 1.0, 0.7)
c1 = st.sidebar.slider("Cognitive Constant (c1)", 0.5, 3.0, 1.5)
c2 = st.sidebar.slider("Social Constant (c2)", 0.5, 3.0, 1.5)

algo = st.sidebar.radio(
    "Select Algorithm",
    ["Basic PSO", "Global Best PSO"]
)

run = st.sidebar.button("🚀 Run Optimization")

# ------------------------------
# LAYOUT
# ------------------------------
col1, col2 = st.columns(2)

# ------------------------------
# PLACEHOLDER FUNCTIONS (IMPORT YOUR BACKEND)
# ------------------------------
from math import inf

def objective_function(position):
    x1, x2 = position
    return 100*(x1-x2)**2 + (1-x1)**2

class Particle:
    def __init__(self, bounds):
        dim = len(bounds)
        self.position = np.array([
            np.random.uniform(bounds[i][0], bounds[i][1])
            for i in range(dim)
        ])
        self.velocity = np.random.uniform(-1,1,dim)
        self.best_position = self.position.copy()
        self.best_fitness = inf

def update_position(particle, bounds):
    particle.position = particle.position + particle.velocity
    for i in range(len(bounds)):
        particle.position[i] = np.clip(particle.position[i], bounds[i][0], bounds[i][1])

def update_velocity_basic(particle, w, c1):
    r1 = np.random.rand(len(particle.position))
    cognitive = c1 * r1 * (particle.best_position - particle.position)
    particle.velocity = w * particle.velocity + cognitive

def update_velocity_global(particle, global_best, w, c1, c2):
    r1 = np.random.rand(len(particle.position))
    r2 = np.random.rand(len(particle.position))
    cognitive = c1 * r1 * (particle.best_position - particle.position)
    social = c2 * r2 * (global_best - particle.position)
    particle.velocity = w * particle.velocity + cognitive + social

def basic_pso(bounds, particles, iterations, w, c1):
    swarm = [Particle(bounds) for _ in range(particles)]
    best_fitness = inf
    best_position = None
    best_iteration = 0
    history = []

    for it in range(iterations):
        for p in swarm:
            fitness = objective_function(p.position)

            if fitness < p.best_fitness:
                p.best_fitness = fitness
                p.best_position = p.position.copy()

            if fitness < best_fitness:
                best_fitness = fitness
                best_position = p.position.copy()
                best_iteration = it

        history.append(best_fitness)

        for p in swarm:
            update_velocity_basic(p, w, c1)
            update_position(p, bounds)

    return best_position, best_fitness, best_iteration, history

def global_pso(bounds, particles, iterations, w, c1, c2):
    swarm = [Particle(bounds) for _ in range(particles)]
    global_best_position = None
    global_best_fitness = inf
    best_iteration = 0
    history = []

    for it in range(iterations):
        for p in swarm:
            fitness = objective_function(p.position)

            if fitness < p.best_fitness:
                p.best_fitness = fitness
                p.best_position = p.position.copy()

            if fitness < global_best_fitness:
                global_best_fitness = fitness
                global_best_position = p.position.copy()
                best_iteration = it

        history.append(global_best_fitness)

        for p in swarm:
            update_velocity_global(p, global_best_position, w, c1, c2)
            update_position(p, bounds)

    return global_best_position, global_best_fitness, best_iteration, history


# ------------------------------
# RUN BUTTON ACTION
# ------------------------------
if run:

    bounds = [(-5,5), (-5,5)]

    if algo == "Basic PSO":
        pos, fitness, iteration, history = basic_pso(bounds, particles, iterations, w, c1)
    else:
        pos, fitness, iteration, history = global_pso(bounds, particles, iterations, w, c1, c2)

    # ------------------------------
    # RESULTS
    # ------------------------------
    with col1:
        st.subheader("📊 Optimization Results")

        st.metric("Best x1", f"{pos[0]:.4f}")
        st.metric("Best x2", f"{pos[1]:.4f}")
        st.metric("Best Fitness", f"{fitness:.6f}")
        st.metric("Best Iteration", iteration)

    # ------------------------------
    # GRAPH
    # ------------------------------
    with col2:
        st.subheader("📈 Convergence Graph")

        fig, ax = plt.subplots()
        ax.plot(history, linewidth=2)
        ax.set_xlabel("Iterations")
        ax.set_ylabel("Fitness")
        ax.set_yscale("log")
        ax.grid(True)

        st.pyplot(fig)

else:
    st.info("👈 Adjust parameters and click 'Run Optimization'")