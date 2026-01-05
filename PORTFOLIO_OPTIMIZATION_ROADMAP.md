# PORTFOLIO OPTIMIZATION ENHANCEMENT ROADMAP

## Current Implementation (Basic)
- [x] Top-K selection by prediction score
- [x] Equal weighting
- [x] Budget constraint (whole shares)
- [x] Transaction costs (25 bps)

## Missing Constraints & Enhancements

### TIER 1: Risk Management (Critical for Production)
- [ ] **Sector diversification** - Max % per sector (e.g., max 30% in Tech)
- [ ] **Position size limits** - Min/max weight per stock (e.g., 1%-10%)
- [ ] **Portfolio volatility constraint** - Target specific risk level
- [ ] **Beta constraint** - Control market exposure
- [ ] **Correlation limits** - Avoid highly correlated stocks

### TIER 2: Practical Constraints (Real-World Trading)
- [ ] **Liquidity filters** - Only stocks with min daily volume
- [ ] **Price filters** - Avoid penny stocks (e.g., min $5)
- [ ] **Market cap filters** - Min market cap requirement
- [ ] **Rebalancing bands** - Don't trade if weight change < threshold
- [ ] **Min position size** - Avoid tiny positions (<$100)
- [ ] **Max number of trades** - Limit turnover per rebalance

### TIER 3: Advanced Portfolio Construction
- [ ] **Risk parity weighting** - Weight by inverse volatility
- [ ] **Min-variance optimization** - Minimize portfolio variance
- [ ] **Mean-variance optimization** - Markowitz efficient frontier
- [ ] **Black-Litterman** - Combine market views with predictions
- [ ] **Risk budgeting** - Allocate risk, not dollars
- [ ] **Factor exposure constraints** - Neutralize unwanted factors

### TIER 4: Tax & Regulatory
- [ ] **Tax-loss harvesting** - Sell losers for tax benefits
- [ ] **Wash sale rules** - Don't rebuy within 30 days
- [ ] **Diversification requirements** - Meet RIA standards
- [ ] **Concentration limits** - SEC position limits

### TIER 5: Multi-Objective Optimization (BO Territory)
- [ ] **Pareto optimization** - Balance return/risk/turnover
- [ ] **Robust optimization** - Handle prediction uncertainty
- [ ] **Transaction cost optimization** - Minimize slippage
- [ ] **Regime-aware weighting** - Adjust for market conditions

---

## Implementation Priority (What to Add Now)

### Phase 1: Immediate (Prototype → MVP)
```python
# Add these to Config class:
MAX_WEIGHT_PER_STOCK = 0.10  # 10% max per position
MIN_WEIGHT_PER_STOCK = 0.01  # 1% min position
MAX_SECTOR_WEIGHT = 0.30     # 30% max per sector
MIN_STOCK_PRICE = 5.0        # No penny stocks
MIN_MARKET_CAP = 100_000_000 # $100M min
```

**Rationale:** These are basic risk controls that any real fund would have.

### Phase 2: Risk-Adjusted Weighting (3-6 months)
Instead of equal weight, use:
- **Volatility weighting** - Lower weight for volatile stocks
- **Quality score** - Weight by fundamental strength
- **Mean-variance optimization** - Efficient frontier

### Phase 3: Bayesian Optimization (6-12 months)
Use BO to find optimal:
- Position size limits
- Rebalancing frequency
- Transaction cost tolerance
- Risk/return tradeoff
- Feature selection

---

## Code Example: Enhanced Portfolio Construction

```python
def select_portfolio_v2(df, predictions, fyear, budget=1000):
    """Enhanced portfolio with risk constraints"""
    
    df_year = df.copy()
    df_year['pred_score'] = predictions
    
    # FILTER STAGE (New!)
    # 1. Remove penny stocks
    df_year = df_year[df_year['MthPrc'] >= Config.MIN_STOCK_PRICE]
    
    # 2. Remove illiquid stocks (if volume data available)
    # df_year = df_year[df_year['volume'] >= Config.MIN_VOLUME]
    
    # 3. Market cap filter
    df_year['market_cap'] = df_year['MthPrc'] * df_year['ShrOut']
    df_year = df_year[df_year['market_cap'] >= Config.MIN_MARKET_CAP]
    
    # SELECTION STAGE
    # Top K after filters
    df_year = df_year.sort_values('pred_score', ascending=False).head(Config.TOP_K)
    
    # WEIGHTING STAGE (Enhanced!)
    # Option 1: Equal weight (current)
    weights = np.ones(len(df_year)) / len(df_year)
    
    # Option 2: Inverse volatility weighting (risk parity)
    # volatility = df_year['returns_vol'].values  # If you have historical vol
    # weights = (1 / volatility) / (1 / volatility).sum()
    
    # Option 3: Mean-variance optimization (requires covariance matrix)
    # from scipy.optimize import minimize
    # weights = optimize_portfolio(df_year, pred_returns, cov_matrix)
    
    # CONSTRAINT ENFORCEMENT (New!)
    # 1. Position size limits
    weights = np.clip(weights, Config.MIN_WEIGHT_PER_STOCK, Config.MAX_WEIGHT_PER_STOCK)
    weights = weights / weights.sum()  # Renormalize
    
    # 2. Sector diversification (if sector data available)
    # weights = enforce_sector_constraints(df_year, weights, max_sector_weight=0.30)
    
    # SHARE CALCULATION (same as before)
    df_year['target_weight'] = weights
    df_year['dollar_allocation'] = budget * df_year['target_weight']
    
    if Config.ALLOW_FRACTIONAL_SHARES:
        df_year['shares'] = df_year['dollar_allocation'] / df_year['MthPrc']
        df_year['actual_cost'] = df_year['dollar_allocation']
    else:
        df_year['shares'] = np.floor(df_year['dollar_allocation'] / df_year['MthPrc'])
        df_year['actual_cost'] = df_year['shares'] * df_year['MthPrc']
        
        # IMPORTANT: After rounding, check if constraints still satisfied
        total_invested = df_year['actual_cost'].sum()
        df_year['actual_weight'] = df_year['actual_cost'] / total_invested
        
        # Remove positions that became too small after rounding
        df_year = df_year[df_year['actual_weight'] >= Config.MIN_WEIGHT_PER_STOCK * 0.5]
    
    # Calculate final metrics
    total_invested = df_year['actual_cost'].sum()
    df_year['actual_weight'] = df_year['actual_cost'] / total_invested
    cash_remaining = budget - total_invested
    
    # Store metadata
    result = df_year[['gvkey', 'tic', 'conm', 'fyear', 'MthPrc', 'pred_score',
                      'target_weight', 'shares', 'actual_cost', 'actual_weight',
                      'label_return']].copy()
    
    result.attrs['budget'] = budget
    result.attrs['total_invested'] = total_invested
    result.attrs['cash_remaining'] = cash_remaining
    result.attrs['utilization_rate'] = total_invested / budget
    
    return result
```

---

## Mean-Variance Optimization Example (Markowitz)

```python
from scipy.optimize import minimize
import numpy as np

def optimize_portfolio_weights(pred_returns, cov_matrix, max_weight=0.10, min_weight=0.01):
    """
    Maximize Sharpe ratio subject to constraints
    
    pred_returns: Expected returns (from XGBoost)
    cov_matrix: Covariance matrix of returns
    """
    n_assets = len(pred_returns)
    
    # Objective: Minimize negative Sharpe (= maximize Sharpe)
    def neg_sharpe(weights):
        port_return = np.dot(weights, pred_returns)
        port_vol = np.sqrt(np.dot(weights, np.dot(cov_matrix, weights)))
        return -port_return / port_vol if port_vol > 0 else 1e6
    
    # Constraints
    constraints = [
        {'type': 'eq', 'fun': lambda w: np.sum(w) - 1.0}  # Weights sum to 1
    ]
    
    # Bounds
    bounds = [(min_weight, max_weight) for _ in range(n_assets)]
    
    # Initial guess (equal weight)
    x0 = np.ones(n_assets) / n_assets
    
    # Optimize
    result = minimize(neg_sharpe, x0, method='SLSQP', 
                     bounds=bounds, constraints=constraints)
    
    return result.x if result.success else x0
```

---

## When to Add Each Tier

**NOW (Tier 1 only):** Add basic risk constraints
- Takes 2-3 hours to implement
- Immediately reduces risk
- Doesn't require new data

**After monthly data (Tier 2):** Add practical filters
- Need volume data for liquidity checks
- Need historical returns for volatility calc

**After 6 months live trading (Tier 3):** Advanced optimization
- Need real performance data to justify complexity
- Requires covariance estimation (need monthly returns)

**After $1M+ AUM (Tier 4+):** Tax & regulatory
- Only matters when legally required
- Adds significant complexity

---

## Recommendation for YOUR Current Prototype

**Option A: Keep it Simple (Current Approach)**
✓ Good for validating the ML signal
✓ Easy to explain to investors
✓ Low complexity risk
✗ Higher risk than optimal
✗ No sector diversification

**Option B: Add Tier 1 Constraints (Recommended)**
✓ Reduces tail risk significantly
✓ Still simple enough to explain
✓ Industry-standard best practices
✓ Takes 2-3 hours to implement
✗ Slightly more complex

**Option C: Full Mean-Variance Optimization (Overkill)**
✓ Theoretically optimal
✗ Requires covariance estimation (sparse data issue)
✗ Hard to explain
✗ Overfitting risk with only 2 test years
✗ Not worth it until you have monthly returns

---

## My Recommendation

**Add Tier 1 constraints BEFORE going live with real money:**

```python
# Add to Config class:
class Config:
    # ... existing config ...
    
    # Portfolio construction enhancements
    MIN_STOCK_PRICE = 5.0        # No penny stocks
    MAX_WEIGHT_PER_STOCK = 0.10  # Max 10% per position
    MIN_WEIGHT_PER_STOCK = 0.01  # Min 1% position (avoid tiny positions)
    MAX_SECTOR_WEIGHT = 0.30     # Max 30% per sector (if sector data available)
    MIN_MARKET_CAP = 100e6       # $100M min market cap
```

These are **essential risk controls** that any serious fund would have. They:
1. Prevent catastrophic single-stock risk
2. Avoid illiquid penny stocks
3. Ensure diversification
4. Don't require additional data
5. Don't add much complexity

**Save the fancy stuff (mean-variance, BO, risk parity) for when you have:**
- Monthly return data (12x more observations)
- 12+ months of live trading results
- Proof that current approach has maxed out
- More capital ($100K+) where optimization matters more

---

## Summary

Your current portfolio construction is **appropriate for a prototype** but **too simple for production**.

**Action Items:**
1. ✓ Keep current approach for now (it's working!)
2. ✓ Add Tier 1 constraints before live trading (2-3 hours work)
3. ✓ Get monthly return data
4. ✓ After 6 months, revisit Tier 2-3 optimizations
5. ✗ DON'T add BO yet (not enough data to justify it)

