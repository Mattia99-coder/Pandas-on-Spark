import os
import numpy as np
from pyspark import SparkConf, SparkContext
from pyspark.sql import SparkSession
from matplotlib import pyplot as plt
import pyspark.pandas as ps
from pyspark.pandas.extensions import register_dataframe_accessor
from scipy import stats
from scipy.stats import chi2
from sklearn.covariance import MinCovDet
import warnings

# --- SETUP AMBIENTE ---
os.environ.setdefault("PYARROW_IGNORE_TIMEZONE", "1")
warnings.filterwarnings('ignore')

conf = SparkConf().setMaster("local[*]").setAppName("Spark Lab Extensions")
sc = SparkContext(conf = conf)
spark = SparkSession(sc)
spark.sparkContext.setLogLevel("ERROR")

# --- DEFINIZIONE EXTENSION API ---
@register_dataframe_accessor("analytics")
class AnalyticsAccessor:
    def __init__(self, pandas_obj):
        self._obj = pandas_obj

    def plot_comparison_hist(self, col_linear, col_log, title_suffix):
        data = self._obj.to_pandas()
        
        # Calcolo Skewness
        skew_lin = data[col_linear].skew()
        skew_log = data[col_log].skew()
        
        fig, ax1 = plt.subplots(figsize=(12, 7))
        ax1.hist(data[col_linear], bins=50, density=True, color="crimson", alpha=0.35, 
                 label=f"Lineare (Skew: {skew_lin:.2f})")
        
        ax2 = ax1.twiny()
        ax2.hist(data[col_log], bins=50, density=True, color="royalblue", alpha=0.35, 
                 label=f"Logaritmica (Skew: {skew_log:.2f})")
        
        # Unione legende
        lines1, labels1 = ax1.get_legend_handles_labels()
        lines2, labels2 = ax2.get_legend_handles_labels()
        ax1.legend(lines1 + lines2, labels1 + labels2, loc="upper right")
        
        plt.title(f"Confronto distribuzione {title_suffix}")
        plt.show()

    def plot_mahalanobis_outliers(self, cols):
        data = self._obj[cols].to_pandas()
        robust_cov = MinCovDet().fit(data)
        mahalanobis_squared = robust_cov.mahalanobis(data)
        threshold = chi2.ppf(0.99, df=len(cols))
        bool_outliers = mahalanobis_squared > threshold

        plt.figure(figsize=(11, 7))
        plt.scatter(data.loc[~bool_outliers, cols[0]], data.loc[~bool_outliers, cols[1]], 
                    label='Inlier', alpha=0.6, color='blue')
        plt.scatter(data.loc[bool_outliers, cols[0]], data.loc[bool_outliers, cols[1]], 
                    label='Outlier', marker='x', color='red', s=60)

        # --- AGGIUNTA: Linea di demarcazione (Contour) ---
        x_min, x_max = data[cols[0]].min() - 1, data[cols[0]].max() + 1
        y_min, y_max = data[cols[1]].min() - 1, data[cols[1]].max() + 1
        xx, yy = np.meshgrid(np.linspace(x_min, x_max, 200), np.linspace(y_min, y_max, 200))
        grid = np.c_[xx.ravel(), yy.ravel()]
        mahal_grid = robust_cov.mahalanobis(grid).reshape(xx.shape)
        
        plt.contour(xx, yy, mahal_grid, levels=[threshold], colors='black', linestyles='--')
        plt.title(f'Ellisse di Tolleranza Mahalanobis (Soglia: {threshold:.2f})')
        plt.legend()
        plt.show()
        
        return ps.Series(bool_outliers, index=self._obj.index.to_pandas())

    def plot_genre_grid(self, genre_col, x_col, y_col):
        df_local = self._obj.to_pandas()
        generi = df_local[genre_col].unique()
        n_cols = 4
        n_rows = int(np.ceil(len(generi) / n_cols))
        
        fig, axes = plt.subplots(n_rows, n_cols, figsize=(4.2 * n_cols, 3.5 * n_rows), sharex=True, sharey=True)
        axes = axes.flatten()
        cmap = plt.colormaps['tab20'] # Colormap per differenziare i colori
        
        for i, genere in enumerate(generi):
            subset = df_local[df_local[genre_col] == genere]
            # Uso del colore mappato sull'indice del genere
            axes[i].scatter(subset[x_col], subset[y_col], alpha=0.6, label=genere, color=cmap(i % 20))
            axes[i].set_title(f'Genre: {genere}')
            axes[i].grid(True, linestyle='--', alpha=0.5)
            
        plt.tight_layout()
        plt.show()

    def analyze_single_genre(self, genre_name, x_col, y_col):
        subset = self._obj[self._obj['genre'] == genre_name].to_pandas()
        
        plt.figure(figsize=(8, 5))
        plt.scatter(subset[x_col], subset[y_col], alpha=0.7, color='purple', label=genre_name)
        plt.title(f'Scatter Plot - Genere: {genre_name}')
        plt.xlabel(x_col)
        plt.ylabel(y_col)
        plt.legend() # Legenda aggiunta
        plt.grid(True)
        plt.show()
        
        rho, p_val = stats.spearmanr(subset[x_col], subset[y_col])
        print(f"\n--- Analisi Dettagliata: {genre_name} ---")
        print(f"Correlazione di Spearman: {rho:.4f} (p-value: {p_val:.4e})")

    def plot_scatter_comparison(self, x_lin, y_lin, x_log, y_log):
        """Nuovo metodo per visualizzare il confronto degli scatter plot."""
        data = self._obj.to_pandas()
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
        
        # Plot Originale
        ax1.scatter(data[x_lin], data[y_lin], alpha=0.5, color='crimson', edgecolors='white')
        ax1.set_title("Dati Originali (Lineari)")
        ax1.set_xlabel(x_lin)
        ax1.set_ylabel(y_lin)
        ax1.grid(True, linestyle='--', alpha=0.6)
        
        # Plot Trasformato
        ax2.scatter(data[x_log], data[y_log], alpha=0.5, color='royalblue', edgecolors='white')
        ax2.set_title("Dati Trasformati (Log)")
        ax2.set_xlabel(x_log)
        ax2.set_ylabel(y_log)
        ax2.grid(True, linestyle='--', alpha=0.6)
        
        plt.tight_layout()
        plt.show()

    def plot_comparison_hist(self, col_linear, col_log, title_suffix):
        data = self._obj.to_pandas()
        
        # Calcolo Skewness
        skew_lin = data[col_linear].skew()
        skew_log = data[col_log].skew()
        
        fig, ax1 = plt.subplots(figsize=(12, 7))
        # Aggiunta edgecolor='black'
        ax1.hist(data[col_linear], bins=50, density=True, color="crimson", alpha=0.35, 
                 edgecolor='black', label=f"Lineare (Skew: {skew_lin:.2f})")
        
        ax2 = ax1.twiny()
        # Aggiunta edgecolor='black'
        ax2.hist(data[col_log], bins=50, density=True, color="royalblue", alpha=0.35, 
                 edgecolor='black', label=f"Logaritmica (Skew: {skew_log:.2f})")
        
        # Unione legende
        lines1, labels1 = ax1.get_legend_handles_labels()
        lines2, labels2 = ax2.get_legend_handles_labels()
        ax1.legend(lines1 + lines2, labels1 + labels2, loc="upper right")
        
        plt.title(f"Confronto distribuzione {title_suffix}")
        plt.show()

# --- CARICAMENTO E PRE-PROCESSING ---
games_df = spark.read.option("header", True).option("inferSchema", True).csv("Games.csv").withColumnRenamed("title", "game_title").pandas_api()
twitch_df = spark.read.option("header", True).option("inferSchema", True).csv("Twitch_game_data.csv").withColumnRenamed("Game", "game_title").pandas_api()

games_agg = games_df.groupby("game_title").agg({"genre": "first", "critic_score": "mean", "total_sales": "sum"}).reset_index().rename(columns={"critic_score": "critic_score_avg"})
twitch_agg = twitch_df.groupby("game_title").agg({"Avg_viewers": "mean", "Avg_channels": "mean"}).reset_index().rename(columns={"Avg_viewers": "avg_viewers", "Avg_channels": "avg_channels"})
result_df = games_agg.merge(twitch_agg, on="game_title", how="inner")

result_df['log_total_sales'] = np.log1p(result_df['total_sales'])
result_df['log_avg_viewers'] = np.log1p(result_df['avg_viewers'])

# --- ANALISI ---


# 1. Scatter Plot di confronto
result_df.analytics.plot_scatter_comparison('total_sales', 'avg_viewers', 'log_total_sales', 'log_avg_viewers')

# 2. Visualizzazione distribuzioni
result_df.analytics.plot_comparison_hist('total_sales', 'log_total_sales', 'Total Sales')
result_df.analytics.plot_comparison_hist('avg_viewers', 'log_avg_viewers', 'Avg Viewers')

# 3. Outliers
result_df['is_outlier'] = result_df.analytics.plot_mahalanobis_outliers(['log_total_sales', 'log_avg_viewers'])
print(f"Numero di outlier rilevati: {result_df['is_outlier'].sum()}")

# 3. Griglia generi
result_df.analytics.plot_genre_grid('genre', 'log_total_sales', 'log_avg_viewers')

# 4. Analisi finale
genere = 'Sports' 
result_df.analytics.analyze_single_genre(genere, 'log_total_sales', 'log_avg_viewers')

spark.stop()