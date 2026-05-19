from __future__ import annotations
import numpy as np
import torch

DT = 1 / 365


def model_vol(R1, R2, b0, b1, b2, b12):
    dev = R1.device
    z = torch.zeros((), device=dev, dtype=R1.dtype)
    return torch.minimum(
        torch.maximum(b0 + b1 * R1 + b2 * torch.sqrt(R2) + b12 * R1**2, z),
        torch.tensor(2.0, device=dev, dtype=R1.dtype),
    )



def R1_0(k, r):
    t_i = torch.arange(0, len(r))/365
    kernel_weights = k*torch.exp(-k*t_i)
    I = torch.sum(r*kernel_weights, dim=1)
    return I.unsqueeze(1)

def R2_0(k, r):
    t_i = torch.arange(0, len(r))/365
    kernel_weights = k*torch.exp(-k*t_i)
    I = torch.sum(r**2*kernel_weights, dim=1)
    return I.unsqueeze(1)

from scipy.stats import norm
from scipy.optimize import brentq
def black_scholes_price(S, K, T, sigma, Type="Call", r=0, q = 0):

    d1 = (np.log(S / K) + (r-q + 0.5 * sigma**2) * T) / (sigma * np.sqrt(T))
    d2 = d1 - sigma * np.sqrt(T)

    if Type == "Call":
        price = np.exp(-q*T)*S*norm.cdf(d1) - np.exp(-r*T)*K*norm.cdf(d2)
    elif Type == "Put":
        C = np.exp(-q*T)*S*norm.cdf(d1) - np.exp(-r*T)*K*norm.cdf(d2)
        price = C + K*np.exp(-r*T) - S*np.exp(-q*T)
    return price
def implied_vol(S, K, T, calc_price, Type="Call", r=0, q=0):

    def err(vol):
        return black_scholes_price(S, K, T, vol, Type=Type, r = r, q = q) - calc_price
    
    if calc_price < black_scholes_price(S, K, T, 0.0000001, Type=Type, r = r, q = q):
        implied_vol = 0
    elif calc_price > black_scholes_price(S, K, T, 3, Type=Type, r = r, q = q):
        implied_vol = 4
    else:
        implied_vol = brentq(err, 0.0000001, 3)
    return implied_vol


#-----------------------------------------
#-----------------------------------------
#        Simulation functions SPX
#-----------------------------------------
#-----------------------------------------
dt = 1/365
def simul_s(parameters, T, S0, N, returns, batch_size):
    torch.set_default_device('cuda')
    device = "cuda" if torch.cuda.is_available() else "cpu"
    S0 = torch.tensor(S0)
    dt = torch.tensor(1/365)
    parameters = torch.tensor(parameters)
    returns = torch.tensor(returns)
    n_timesteps = int(T/dt+0.001)
    l10 = parameters[:,0].unsqueeze(1)
    l11 = parameters[:,1].unsqueeze(1)
    l20 = parameters[:,2].unsqueeze(1)
    l21 = parameters[:,3].unsqueeze(1)
    theta_1 = parameters[:,4].unsqueeze(1)
    theta_2 = parameters[:,5].unsqueeze(1)
    b0 = parameters[:,6].unsqueeze(1)
    b1 = parameters[:,7].unsqueeze(1)
    b2 = parameters[:,8].unsqueeze(1)
    b12_temp = torch.full((batch_size, N), 1.0)*parameters[:,9].unsqueeze(1)
    b12 = b12_temp[:]
    
    r10_vec = torch.full((batch_size,N), 1.0, device=device)*R1_0(l10, returns)

    r11_vec = torch.full((batch_size,N), 1.0, device=device)*R1_0(l11, returns)

    r20_vec = torch.full((batch_size,N), 1.0, device=device)*R2_0(l20, returns)

    r21_vec = torch.full((batch_size,N), 1.0, device=device)*R2_0(l21, returns)

    R1 = (1-theta_1)*r10_vec + theta_1*r11_vec
    R2 = (1-theta_2)*r20_vec + theta_2*r21_vec
    b12[R1 < 0] = 0

    half = N // 2
    Z_half = torch.normal(mean=0, std=1.0, size=(half, n_timesteps), device=device)
    Z = torch.cat([Z_half, -Z_half], dim=0)


    S = torch.empty((batch_size, N, n_timesteps+1), dtype=torch.float32, device=device)
    S[:,:,0] = S0

    vol_vec = model_vol(R1, R2, b0, b1, b2, b12)

    w_fac = torch.zeros((batch_size,N), device=device)

    for t in range(n_timesteps):
        increment = torch.sqrt(dt)*Z[:,t]*vol_vec

        #w_fac += increment - f1*vol_vec**2
        #w_fac += torch.sqrt(dt)*Z[:,t]*vol_vec - dt*vol_vec**2 + 0.5*(vol_vec*torch.sqrt(dt)*Z[:,t])**2

        w_fac += vol_vec*torch.sqrt(dt)*Z[:,t] - 0.5*dt*vol_vec**2
        S[:,:,t+1] = S0*torch.exp(w_fac)

        r10_vec = torch.exp(-l10*dt)*(r10_vec + l10*increment)
        r11_vec = torch.exp(-l11*dt)*(r11_vec + l11*increment)

        r20_vec = torch.exp(-l20*dt)*(r20_vec + l20*torch.pow(vol_vec,2)*dt)
        r21_vec = torch.exp(-l21*dt)*(r21_vec + l21*torch.pow(vol_vec,2)*dt)

        #r10_vec = r10_vec - l10*dt*r10_vec + l10*increment + 0.5*l10*vol_vec*vol_deriv0(r10_vec, r11_vec, theta_1, b1, b12)*((torch.sqrt(dt)*Z[:,t])**2-dt)
        #r11_vec = r11_vec - l11*dt*r11_vec + l11*increment + 0.5*l11*vol_vec*vol_deriv1(r10_vec, r11_vec, theta_1, b1, b12)*((torch.sqrt(dt)*Z[:,t])**2-dt)

        #r20_vec = r20_vec + l20*(torch.pow(vol_vec, 2) - r20_vec)*dt
        #r21_vec = r21_vec + l21*(torch.pow(vol_vec, 2) - r21_vec)*dt


        R1 = (1-theta_1)*r10_vec + theta_1*r11_vec
        R2 = (1-theta_2)*r20_vec + theta_2*r21_vec
        b12 = b12_temp[:]
        b12[R1 < 0] = 0
        vol_vec = model_vol(R1, R2, b0, b1, b2, b12)
    return S.cpu()

def simul_opt(parameters, K, T, S0, N, returns, r_list, q_list, Type):

    largest_T = T[-1]
    n_timesteps = int(largest_T/dt)

    def time_to_index(i):
        return int(T[i]/T[-1]*n_timesteps)
    
    n_t = len(T)
    K_vec = [K[i][:] for i in range(n_t)]

    batch_size = len(parameters)

    payoff_vec = [[np.empty(len(k), dtype=np.float64) for k in K_vec] for _ in range(batch_size)]

    
    S_vec = simul_s(parameters, largest_T, S0, N, returns, batch_size=batch_size).numpy()

    for t in range(n_t):
        n_K = len(K_vec[t])
        time_index = time_to_index(t)
        for n in range(n_K):
            if Type[t][n] == "Call":
                payoffs = np.maximum(np.exp((r_list[t]-q_list[t])*T[t])*S_vec[:,:,time_index]-K_vec[t][n], 0)
                temp = np.exp(-r_list[t]*T[t])*np.mean(payoffs, axis=1)
                for i in range(batch_size):
                    payoff_vec[i][t][n] = temp[i]

            elif Type[t][n] == "Put":
                payoffs = np.maximum(np.exp((r_list[t]-q_list[t])*T[t])*S_vec[:,:,time_index]-K_vec[t][n], 0)
                C = np.exp(-r_list[t]*T[t])*np.mean(payoffs, axis=1)
                temp = C + K_vec[t][n]*np.exp(-r_list[t]*T[t]) - S0*np.exp(-q_list[t]*T[t])
                for i in range(batch_size):
                    payoff_vec[i][t][n] = temp[i]
    return payoff_vec

def quotes_from_bundle(b: dict[str, np.ndarray]) -> list[dict]:
    types = np.where(b["opt_type"] == 0, "Call", "Put")
    return [
        {
            "S0": float(b["S0"][i]),
            "K": float(b["K"][i]),
            "T": float(b["T"][i]),
            "r": float(b["r"][i]),
            "q": float(b["q"][i]),
            "Fwd": float(b["Fwd"][i]),
            "Type": str(types[i]),
        }
        for i in range(len(b["K"]))
    ]


def get_model_ivs(quotes, parameters, returns, N=100_000):
    parameters = np.array(parameters, dtype=np.float64)
    if parameters.ndim == 1:
        parameters = parameters.reshape(1, -1)
    batch_size = len(parameters)

    # Group quotes by maturity T
    T_set = sorted(set(q["T"] for q in quotes))
    T_vec = np.array(T_set)
    K_vec = []
    Type_vec = []
    quote_index = []  # maps (T_idx, K_idx) -> original quote index

    for T in T_set:
        group = [(i, q) for i, q in enumerate(quotes) if q["T"] == T]
        K_vec.append([q["K"] for _, q in group])
        Type_vec.append([q["Type"] for _, q in group])
        quote_index.append([i for i, _ in group])

    r_list = [quotes[quote_index[i][0]]["r"] for i in range(len(T_set))]
    q_list = [quotes[quote_index[i][0]]["q"] for i in range(len(T_set))]
    S0 = quotes[0]["S0"]

    # Run MC once
    prices = simul_opt(parameters, K_vec, T_vec, S0, N, returns,
                       r_list=r_list, q_list=q_list, Type=np.array(Type_vec, dtype=object))

    # Convert prices -> IVs, put results back in original quote order
    n_quotes = len(quotes)
    mc_iv = np.zeros((batch_size, n_quotes))

    for p in range(batch_size):
        for t_idx, T in enumerate(T_set):
            for k_idx, orig_idx in enumerate(quote_index[t_idx]):
                q = quotes[orig_idx]
                price = prices[p][t_idx][k_idx]
                mc_iv[p, orig_idx] = implied_vol(
                    S0, q["K"], q["T"], price,
                    Type=q["Type"], r=q["r"], q=q["q"]
                )

    return mc_iv if batch_size > 1 else mc_iv[0]