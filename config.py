# rlte/config.py
# Zitierte Gleichungen/Tabellen: (2)–(14), Algorithmus 1, Tables 4–5.  :contentReference[oaicite:3]{index=3}

SEED = 42

# Zeitraster und Horizont
DT = 15.0        # Δt in Sekunden
N_STEPS = 10     # N
T = 150.0        # Gesamt 150s; Simulation läuft von -Δt bis T

# Buch-Tiefe
D_DEPTH = 30     # D
K_SIMPLEX = 6    # K (=> 7 Aktionen: a0..a6), beobachtete Level pro Seite = K-1 = 5

# Startpreise (bei t=-Δt)
P_B_INIT = 1000
P_A_INIT = 1001

# Noise-Basisintensitäten (Abergel & Jedidi; Cancellations ×100 im Paper)
LAMBDA_M = 0.1237
LAMBDA_L = {
    1:0.2842, 2:0.5255, 3:0.2971, 4:0.2307, 5:0.0826, 6:0.0682, 7:0.0631, 8:0.0481,
    9:0.0462, 10:0.0321, 11:0.0178, 12:0.0015, 13:0.0001, 14:0.0
}
# Im Paper wird 10·λ_C,k angegeben; hier direkt λ_C,k = (10λ_C,k) / 10
LAMBDA_C_x10 = {
    1:0.8636, 2:0.4635, 3:0.1487, 4:0.1096, 5:0.0402, 6:0.0341, 7:0.0311, 8:0.0237,
    9:0.0233, 10:0.0178, 11:0.0127, 12:0.0012, 13:0.0001, 14:0.0
}

# Taktische Trader (Sec. 5.2)
C_DAMP = 0.65   # c
D_M = 2.0       # d_M
D_L = 2.0       # d_k,L
D_C = 2.0       # d_k,C
NOISE_SCALE = 2.0  # σ in 1 + σ |Z| (Shifted Half-Normal) – für alle 3: M,L,C

# Strategischer Trader (Sec. 5.3)
NU_L = 2
NU_M = 1
DT_L = 3.0
DT_M = 3.0

# RL-Training (Table 4/5, Algorithm 1)
H_ITERS = 400
ADAM_LR = 5e-4
PAR_ENVS = 128
STEPS_PER_ENV = 100
HIDDEN = 128
SIGMA_INIT = 1.0    # Σ_i = σ_i I_K, linear 1.0 → 0.1 (Eq. (11))
SIGMA_FINAL = 0.1

# Marktkonfigurationen
# (i) Noise: Faktor 1.0
# (ii) Noise+Tactical: Noise × 0.85 (−15%)   (App. A.1)
# (iii) Noise+Tactical+Strategic: zusätzlich ×0.9 für Noise&Tactical (App. A.1)
NOISE_SCALE_TACTICAL = 0.85
TACTICAL_EXTRA_SCALE_WITH_STRATEGIC = 0.9

# Stationäre Form: Simulation für Schätzung der mittleren Buchform (App. A.2)
STATIONARY_BURN_STEPS = 2000   # Anzahl Subschritte zu je DT (reproduzierbar)
STATIONARY_SAMPLE_STRIDE = 5   # nur jede n-te Beobachtung mitteln

# Stabilitätsgrenzen für Feature-Einbettung / Clipping (App. D)
MAX_QUEUE_CLIP = 50
LEVEL_CLIP_K = K_SIMPLEX       # Levels ∈ [-K, K] normiert
PRICE_NORM_DIV = 10.0          # (p_a(t) - p_a(0))/10, (p_b - p_b(0))/10 (App. D)

# Evaluations-Defaults
EVAL_EPISODES = 1000
