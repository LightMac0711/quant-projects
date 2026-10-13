import numpy as np
import pandas as pd
import matplotlib.gridspec as gs
import matplotlib.pyplot as plt
import yfinance as yf

tickers = ['AAPL', 'MSFT', 'GOOGL', 'AMZN', 'SPY']

start_date = '2019-01-01'
end_date = '2024-01-01'

raw = yf.download(tickers=tickers, start=start_date, end=end_date, auto_adjust=True)

prices = raw['Close']

returns = prices.pct_change().dropna()

window = 30
rolling_vol = returns.rolling(window = 30).std() * np.sqrt(252)

ann_return = returns.mean() * 252
ann_volatility = returns.std() * np.sqrt(252)
sharpe = ann_return / ann_volatility

fig = plt.figure(figsize=(14,10))
fig.suptitle('Equity Risk Analysis: Returns and Rolling Volatility (2019-2024)', fontsize = 14, fontweight = 'bold')


grid = gs.GridSpec(3, 1, figure = fig, hspace = 0.45)
ax1 = fig.add_subplot(grid[0])
ax2 = fig.add_subplot(grid[1])
ax3 = fig.add_subplot(grid[2])

colours = ['#2196F3', '#4CAF50', '#FF5722', '#9C27B0', '#FF9800']


norm_prices = prices / prices.bfill().iloc[0] * 100

for i, ticker in enumerate(tickers):
    ax1.plot(norm_prices.index, norm_prices[ticker], label = ticker, color=colours[i], linewidth = 1.5)

ax1.set_title('Normalised Price (rebased to 100)', fontsize = 11)
ax1.set_ylabel('Index Level')
ax1.legend(loc='upper left', fontsize = 9)
ax1.grid(True, alpha = 0.3)
ax1.axhline(y = 100, color = 'black', linestyle = '--', linewidth = 0.8, alpha = 0.5)


for i, ticker in enumerate(['AAPL', 'SPY']):
    idx = tickers.index(ticker)
    ax2.plot(returns.index, returns[ticker], label = ticker, color = colours[idx], linewidth = 0.6, alpha = 0.7)

ax2.set_title('Daily Returns - AAPL vs SPY', fontsize = 11)
ax2.set_ylabel('Daily Return')
ax2.legend(loc = 'upper left', fontsize = 9)
ax2.grid(True, alpha = 0.3)
ax2.axhline(y = 0, color = 'black', linestyle = '--', linewidth = 0.8, alpha = 0.5)


for i, ticker in enumerate(tickers):
    ax3.plot(rolling_vol.index, rolling_vol[ticker], label=ticker, color = colours[i], linewidth = 1.5)

ax3.set_title('30-Day Rolling Annualised Volatility', fontsize =11)
ax3.set_ylabel('Annualised Volatility')
ax3.legend(loc = 'upper left', fontsize=9)
ax3.grid(True, alpha = 0.3)

covid_date = pd.Timestamp('2020-03-16')
ax3.axvline(x = covid_date, color = 'red', linestyle = '--', linewidth = 1, alpha = 0.7)
ax3.text(covid_date, ax3.get_ylim()[1]*0.85, ' COVID\n crash', color = 'red', fontsize=8)


plt.savefig('equity_risk_analysis.png', dpi = 150, bbox_inches = 'tight')
plt.show()

print("=====SUMMARY STATISTICS=====")
stats = pd.DataFrame({
    'Ann. Return': ann_return.map('{:.1%}'.format),
    'Ann. Volatility': ann_volatility.map('{:.1%}'.format),
    'Sharpe Ratio': sharpe.map('{:.2f}'.format)
})

print(stats.to_string())