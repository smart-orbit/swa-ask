"""Central configuration for SWA-ASK.

All tunable parameters — spacecraft definitions, environment settings,
reward shaping, SAC hyper-parameters, and training configuration — live here.
"""

# ---------------------------------------------------------------------------
# Orbit parameters (350 km LEO)
# ---------------------------------------------------------------------------
EARTH_RADIUS_M = 6_371_000.0

ORBIT_ALTITUDE_M = 6_728_137.0      # 350 km above Earth surface
ORBIT_VELOCITY_M_S = 7696.999791897062  # Circular-orbit velocity at 350 km

# ---------------------------------------------------------------------------
# Spacecraft definition
# ---------------------------------------------------------------------------

SPACECRAFTS = [
    {
        "name": "agent_1",
        "initial_state": [
            ORBIT_ALTITUDE_M,
            0.0,
            0.0,
            0.0,
            ORBIT_VELOCITY_M_S,
            0.0,
        ],
        "initial_fuel_mass": 0.5,
        "dry_mass": 99.5,
        "isp": 100,
        "radius": 0.8,
        "drag_coef": 2.123,
        "forces": ["gravity_hf", "drag"],
    }
]

# ---------------------------------------------------------------------------
# Environment parameters
# ---------------------------------------------------------------------------
ENV_PARAMS = {
    "step_size": 60.0,
    "max_thrust_mag": 1.0,
    "target_da_m": 0.0,
    "target_de": 0.0,
    "max_steps": 800,
}

# ---------------------------------------------------------------------------
# Reward parameters
# ---------------------------------------------------------------------------
REWARD_PARAMS = {
    "termination_da_threshold": 500.0,
    "termination_de_threshold": 0.005,
    "survival_bonus": 2.0,
    "termination_penalty": -5.0,
    "da_reward_scale": 50.0,
    "de_reward_scale": 0.0005,
    "fuel_penalty_scale": 5.0,
}

# ---------------------------------------------------------------------------
# SAC hyper-parameters
# ---------------------------------------------------------------------------
SAC_PARAMS = {
    "learning_rate": 3e-4,
    "batch_size": 256,
    "buffer_size": 300_000,
    "learning_starts": 2_000,
    "train_freq": 1,
    "gradient_steps": 1,
    "ent_coef": "auto",
    "gamma": 0.99,
    "tau": 0.005,
    "policy_kwargs": {
        "net_arch": [256, 256, 256],
        "activation_fn": "tanh",
    },
}

# ---------------------------------------------------------------------------
# Training configuration
# ---------------------------------------------------------------------------
TRAINING_CONFIG = {
    "total_timesteps": 300_000,
    "n_envs": 6,
    "checkpoint_freq": 2_000,
    "log_interval": 1,
}

# ---------------------------------------------------------------------------
# Normalisation constants (used in observations)
# ---------------------------------------------------------------------------
F107_NORM = 200.0
AP_NORM = 400.0
DENSITY_NORM = 1e10
SEMI_MAJOR_AXIS_NORM = 7_000_000.0
FUEL_CAPACITY_KG = 0.5

# ---------------------------------------------------------------------------
# Decision interval
# ---------------------------------------------------------------------------
DECISION_INTERVAL_S = 5.0 * 60.0  # 5 minutes
