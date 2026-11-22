# Phase A — Individual feature ablations
PHASE_A_EXPERIMENTS = {
    "exp01_harmonics": {"harmonics": True},
    "exp02_peaks": {"peaks": True},
    "exp03_pointedness": {"pointedness": True},
    "exp04_radius": {"radius": True},
    "exp05_central_structure": {"central_structure": True},
}

# Phase B — Feature combinations
PHASE_B_EXPERIMENTS = {
    "b01_harmonics_peaks": {"harmonics": True, "peaks": True},
    "b02_peaks_radius": {"peaks": True, "radius": True},
    "b03_harmonics_radius": {"harmonics": True, "radius": True},
    "b04_harmonics_peaks_radius": {"harmonics": True, "peaks": True, "radius": True}
}

EXPERIMENTS = {**PHASE_A_EXPERIMENTS, **PHASE_B_EXPERIMENTS}
