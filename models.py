import numpy as np
from scipy.stats import norm

# calculate black scholes option price
def black_scholes(s, k, t, r, sigma, option_type='call'):
    # compute d1 and d2 parameters
    d1 = (np.log(s / k) + (r + 0.5 * sigma ** 2) * t) / (sigma * np.sqrt(t))
    d2 = d1 - sigma * np.sqrt(t)

    if option_type == 'call':
        return s * norm.cdf(d1) - k * np.exp(-r * t) * norm.cdf(d2)
    else:
        return k * np.exp(-r * t) * norm.cdf(-d2) - s * norm.cdf(-d1)

# binomial tree model for european options
def binomial_tree(s, k, t, r, sigma, steps, option_type='call'):
    dt = t / steps
    u = np.exp(sigma * np.sqrt(dt))
    d = 1 / u
    p = (np.exp(r * dt) - d) / (u - d)

    # initialize asset prices at maturity
    prices = np.zeros(steps + 1)
    for i in range(steps + 1):
        prices[i] = s * (u ** (steps - i)) * (d ** i)

    # initialize option values at maturity
    values = np.zeros(steps + 1)
    for i in range(steps + 1):
        if option_type == 'call':
            values[i] = max(0, prices[i] - k)
        else:
            values[i] = max(0, k - prices[i])

    # step back through tree
    for j in range(steps - 1, -1, -1):
        for i in range(j + 1):
            values[i] = np.exp(-r * dt) * (p * values[i] + (1 - p) * values[i + 1])

    return values[0]

# monte carlo simulation for option pricing
def monte_carlo(s, k, t, r, sigma, iterations=10000, option_type='call'):
    # generate random standard normal variables
    z = np.random.standard_normal(iterations)
    
    # simulate terminal stock prices
    st = s * np.exp((r - 0.5 * sigma ** 2) * t + sigma * np.sqrt(t) * z)

    # calculate payoffs
    if option_type == 'call':
        payoffs = np.maximum(st - k, 0)
    else:
        payoffs = np.maximum(k - st, 0)

    # discount payoffs to present value
    return np.exp(-r * t) * np.mean(payoffs)

# calculate greeks numerically using finite differences
def calculate_greeks(s, k, t, r, sigma, option_type='call'):
    # baseline price
    price = black_scholes(s, k, t, r, sigma, option_type)
    
    # perturbation steps
    ds = 1e-4
    dt_step = 1e-4
    dsigma = 1e-4
    dr = 1e-4

    # delta: first derivative respect to price
    price_up_s = black_scholes(s + ds, k, t, r, sigma, option_type)
    delta = (price_up_s - price) / ds

    # gamma: second derivative respect to price
    price_down_s = black_scholes(s - ds, k, t, r, sigma, option_type)
    gamma = (price_up_s - 2 * price + price_down_s) / (ds ** 2)

    # theta: derivative respect to time
    price_down_t = black_scholes(s, k, t - dt_step, r, sigma, option_type)
    theta = -(price - price_down_t) / dt_step

    # vega: derivative respect to volatility
    price_up_sigma = black_scholes(s, k, t, r, sigma + dsigma, option_type)
    vega = (price_up_sigma - price) / dsigma

    # rho: derivative respect to interest rate
    price_up_r = black_scholes(s, k, t, r + dr, sigma, option_type)
    rho = (price_up_r - price) / dr

    return {
        'Delta': delta,
        'Gamma': gamma,
        'Theta': theta,
        'Vega': vega,
        'Rho': rho
    }