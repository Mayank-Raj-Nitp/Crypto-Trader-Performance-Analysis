import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from scipy.stats import pearsonr # For statistical correlation
import random
from typing import Dict, List, Tuple

# --- 1. Data Simulation (Time-Series & Financial Metrics) ---
def simulate_trading_data() -> pd.DataFrame:
    dates = pd.date_range(start='2025-01-01', periods=100, freq='D')
    traders = ['Trader_A', 'Trader_B', 'Contrarian_C', 'Trend_D']
    data = []
  
    sentiment_index = np.clip(np.cumsum(np.random.normal(0, 0.5, 100)) + 50, 20, 80)
    sentiment_classes = pd.cut(sentiment_index, bins=[20, 40, 60, 80], labels=['Fear', 'Neutral', 'Greed'], include_lowest=True)
    
    for date, sentiment, sentiment_class in zip(dates, sentiment_index, sentiment_classes):
        for trader in traders:
            pnl = random.uniform(-100, 150)
            win_rate = random.uniform(0.4, 0.7)
            profit_factor = random.uniform(0.8, 1.5)
            
            data.append({
                'Date': date,
                'Trader_ID': trader,
                'PnL': pnl,
                'Win_Rate': win_rate,
                'Profit_Factor': profit_factor,
                'Sentiment_Index': sentiment,
                'Sentiment_Class': sentiment_class
            })
            
    df = pd.DataFrame(data)
    df['Sharpe_Ratio'] = df.groupby('Trader_ID')['PnL'].transform(lambda x: x.mean() / (x.std() + 1e-6))
    return df

# --- 2. Trader Performance Analysis by Sentiment Regime  ---
def analyze_by_sentiment(df: pd.DataFrame) -> pd.DataFrame:
    sentiment_analysis = df.groupby(['Trader_ID', 'Sentiment_Class']).agg(
        Avg_PnL=('PnL', 'mean'),
        Count=('PnL', 'count'),
        Avg_Profit_Factor=('Profit_Factor', 'mean')
    ).reset_index()
    return sentiment_analysis

# --- 3. Correlation Detection (Responsibility 3) ---
def detect_sentiment_correlation(df: pd.DataFrame, target_metric: str = 'PnL') -> List[Dict]:
    correlations = []
    for trader in df['Trader_ID'].unique():
        trader_data = df[df['Trader_ID'] == trader]
        corr, p_value = pearsonr(trader_data['Sentiment_Index'], trader_data[target_metric])
        
        correlations.append({
            'Trader_ID': trader,
            f'Correlation_w_Sentiment ({target_metric})': round(corr, 3),
            'P_Value': round(p_value, 4)
        })
    return correlations

# --- 4. Generate Ranked Lists ---
def rank_traders_by_metric(df: pd.DataFrame, metric: str = 'Sharpe_Ratio', top_n: int = 5) -> pd.DataFrame:
    """Ranks traders based on an overall financial metric."""
    ranking = df.groupby('Trader_ID').agg(
        Total_Avg_PnL=('PnL', 'mean'),
        Overall_Sharpe_Ratio=('Sharpe_Ratio', 'mean'),
        Trade_Count=('PnL', 'count')
    ).sort_values(by=metric, ascending=False).head(top_n)
    return ranking.reset_index()

# --- Execution and Visualization  ---
if __name__ == "__main__":
    df_trades = simulate_trading_data()
    
    # 1. Analyze performance across sentiment regimes
    sentiment_performance = analyze_by_sentiment(df_trades)
    print("--- 1. Performance by Sentiment Regime ---")
    print(sentiment_performance.to_markdown(index=False))

    # 2. Detect correlations
    sentiment_corr = detect_sentiment_correlation(df_trades)
    print("\n--- 2. Sentiment-PnL Correlation Report ---")
    print(pd.DataFrame(sentiment_corr).to_markdown(index=False))
    
    # 3. Generate ranked list
    top_traders = rank_traders_by_metric(df_trades, metric='Overall_Sharpe_Ratio')
    print("\n--- 3. Ranked Traders by Sharpe Ratio ---")
    print(top_traders.to_markdown(index=False))
    
    # 4. Visualization (Dashboard Insight)
    plt.figure(figsize=(10, 6))
    # Use Seaborn to visualize (Responsibility 5 - Visualization)
    sns.boxplot(x='Sentiment_Class', y='PnL', hue='Trader_ID', data=df_trades, palette='viridis')
    plt.title('Trader PnL Distribution by Market Sentiment Regime')
    plt.xlabel('Market Sentiment')
    plt.ylabel('Profit and Loss (PnL)')
    plt.grid(True, linestyle='--', alpha=0.6)
    plt.show()

    print("\nVisualization generated using Pandas/Seaborn to present actionable insights.")
